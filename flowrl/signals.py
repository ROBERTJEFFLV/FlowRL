"""Causal scalar reference inputs. The training loop owns per-environment clocks."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import socket
import time

import torch


def require_fresh_udp(info, timeout, phase):
    """Never swap a cached goal: the preceding transition bootstrapped it."""
    age = time.monotonic_ns() - info["sent_ns"]
    if not 0 <= age <= timeout * 1e9:
        raise TimeoutError(
            f"UDP target seq={info['seq']} expired before {phase} "
            f"(age={age / 1e9:.6f}s, timeout={timeout}s). "
            "Stopped without sending an action. Resume with a fresh episode."
        )


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name}: expected a finite scalar")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: expected a finite scalar") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name}: expected a finite scalar")
    return number


def read_targets(path):
    """Return the original samples, without resampling or interpolating."""
    times, values = [], []
    with Path(path).expanduser().open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        keys = [key for key in ("target", "target_x_m") if key in fields]
        if len(fields) != len(set(fields)) or "time_s" not in fields or len(keys) != 1:
            raise ValueError(f"{path}: expected time_s and exactly one of target, target_x_m")
        key = keys[0]
        for row in reader:
            where = f"{path}:{reader.line_num}"
            t = _finite(row["time_s"], f"{where}: time_s")
            if (not times and t != 0) or (times and t <= times[-1]):
                raise ValueError(f"{where}: time_s must start at 0 and increase strictly")
            times.append(t)
            values.append(_finite(row[key], f"{where}: {key}"))
    if not times:
        raise ValueError(f"{path}: no reference samples")
    return times, values, key


class TargetSource:
    """Use one instance per run. get() never sends commands to a physical device."""

    def __init__(self, cfg):
        self.kind = cfg.source
        self.info = {"source": self.kind, "field": "target", "unit": "unspecified"}
        self.last = {}
        self._socket = self._file = None
        self._closed = False
        self._cache = None
        if self.kind == "constant":
            self._value = _finite(cfg.target, "target")
            self.info.update(value=self._value)
        elif self.kind == "csv":
            self._ts, self._ys, key = read_targets(cfg.csv_path)
            self.info.update(field=key, unit="m" if key == "target_x_m" else "unspecified",
                             rows=len(self._ts), end_s=self._ts[-1], after_end="hold",
                             path=str(cfg.csv_path))
        elif self.kind == "udp":
            self._timeout = _finite(cfg.timeout, "timeout")
            port = cfg.udp_port
            if self._timeout <= 0 or type(port) is not int or not 1 <= port <= 65535:
                raise ValueError("UDP requires timeout > 0 and an integer port in 1..65535")
            self._seq = self._sent_ns = self._episode = -1
            self._sim_time = None
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
                self._socket.bind(("127.0.0.1", port))
            except Exception:
                self._socket.close()
                raise
            self.info.update(port=port, timeout_s=self._timeout, accepted=0, stale=0,
                             invalid=0, out_of_order=0, superseded=0)
        else:
            raise ValueError("source must be constant, csv or udp")

    def record_to(self, path):
        """Opt in to logging accepted UDP samples. Never overwrite an old run."""
        if self._closed or self.kind != "udp" or self._file or self.info["accepted"]:
            raise RuntimeError("record_to() requires an unused UDP source")
        self._file = Path(path).open("x", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["episode", "time_s", "target", "seq", "sent_ns", "received_ns"])

    def _receive(self, sim_time):
        # Await a new packet, then coalesce a bounded burst of queued state samples.
        deadline = time.monotonic() + self._timeout
        newest = None
        drained = 0
        while drained < 64:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            self._socket.settimeout(left if newest is None else 0.)
            try:
                buf, _ = self._socket.recvfrom(1025)
            except (socket.timeout, BlockingIOError):
                break
            now = time.monotonic_ns()
            if newest is not None:
                drained += 1
            try:
                if len(buf) > 1024:
                    raise ValueError
                packet = json.loads(buf.decode("utf-8"))
                seq, sent = packet["seq"], packet["sent_ns"]
                if type(seq) is not int or type(sent) is not int or min(seq, sent) < 0 or max(seq,sent) >= 2**63:
                    raise ValueError
                if type(packet["target"]) not in (float, int):
                    raise ValueError
                value = _finite(packet["target"], "udp.target")
                if abs(value) > torch.finfo(torch.float32).max:
                    raise ValueError
            except (TypeError, KeyError, ValueError, RecursionError):
                self.info["invalid"] += 1
                continue
            if not 0 <= now - sent <= self._timeout * 1e9:
                self.info["stale"] += 1
                continue
            if seq <= self._seq or sent < self._sent_ns:
                self.info["out_of_order"] += 1
                continue
            if newest is not None:
                self.info["superseded"] += 1
            self._seq, self._sent_ns = seq, sent
            newest = value, now
        if newest is None:
            raise TimeoutError(
                f"No fresh target from 127.0.0.1:{self.info['port']} within "
                f"{self._timeout}s. Check tools/send_target.py and timestamps. {self.info}"
            )
        value, received = newest
        if self._sim_time is None or sim_time <= self._sim_time:
            self._episode += 1
        self._sim_time = sim_time
        self.info.update(accepted=self.info["accepted"] + 1, seq=self._seq,
                         sent_ns=self._sent_ns, received_ns=received,
                         receive_age_s=(received - self._sent_ns) / 1e9,
                         episode=self._episode, time_s=sim_time, target=value)
        if self._file:
            self._writer.writerow([self._episode, sim_time, value, self._seq,
                                   self._sent_ns, received])
            self._file.flush()
        return value

    def get(self, t: torch.Tensor) -> torch.Tensor:
        """Sample just before action selection. Save the result for reward and replay."""
        if self._closed:
            raise RuntimeError("TargetSource is closed")
        if not isinstance(t, torch.Tensor) or t.dtype not in (torch.float32, torch.float64) or not t.numel():
            raise ValueError("Expected nonempty float32/64 simulation times in seconds")
        t = t.detach()
        # Avoid per-control-step CPU synchronization for batched GPU clocks.
        valid = torch.isfinite(t) & (t >= 0)
        if t.device.type == "cpu" and not valid.all():
            raise ValueError("Simulation time must be nonnegative and finite")
        self.last = {"time_s": t.clone(), "valid": valid}
        if self.kind == "constant":
            target = torch.full_like(t, self._value)
        elif self.kind == "udp":
            if t.numel() != 1:
                raise ValueError("UDP requires one environment; use CSV for parallel replay")
            stamp = float(t.item())
            if not math.isfinite(stamp) or stamp < 0:
                raise ValueError("Invalid UDP simulation time")
            target = torch.full_like(t, self._receive(stamp))
        else:
            if self._cache is None or self._cache[0] != (t.device, t.dtype):
                ts, ys = (torch.tensor(x, dtype=t.dtype) for x in (self._ts, self._ys))
                if not torch.isfinite(ts).all() or not torch.isfinite(ys).all() or not (ts[1:] > ts[:-1]).all():
                    raise ValueError(f"CSV samples overflow or adjacent times collapse in {t.dtype}")
                self._cache = ((t.device, t.dtype), ts.to(t.device), ys.to(t.device))
            _, ts, ys = self._cache
            idx = (torch.searchsorted(ts, t.contiguous(), right=True) - 1).clamp_min(0)
            target = ys[idx]
            self.last.update(sample_s=ts[idx], index=idx, past_end=t > ts[-1])
        # Invalid device-side times stay visible to downstream finite-value checks.
        return target.masked_fill(~valid, float("nan"))

    def close(self):
        if self._socket:
            self._socket.close()
        if self._file:
            self._file.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
