"""Signal binding, sender, recording and per-environment clock integration tests."""

import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

import torch

from flowrl.signals import TargetSource

ROOT = Path(__file__).resolve().parents[1]
SENDER = ROOT / "tools" / "send_target.py"


class TargetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.table = self.base / "table.csv"
        self.table.write_text("time_s,target\n0,2\n0.1,9\n1,-3\n", encoding="utf-8")

    def source(self, kind="csv", **overrides):
        cfg = dict(source=kind, csv_path=self.table, target=3.75, timeout=0.5)
        src = TargetSource(SimpleNamespace(**{**cfg, **overrides}))
        self.addCleanup(src.close)
        return src

    def test_constant_and_equivalent_csv(self):
        self.table.write_text("time_s,target\n0,3.75\n", encoding="utf-8")
        a = self.source("constant")
        b = self.source()
        self.table.unlink()  # must not need to re-read for each lookup
        for dtype in (torch.float32, torch.float64):
            t = torch.tensor([[0.0], [2.4]], dtype=dtype, requires_grad=True)
            self.assertTrue(torch.equal(a.get(t), b.get(t)))
            self.assertFalse(b.get(t).requires_grad)
            self.assertEqual(b.get(t).dtype, dtype)
        b.close()
        with self.assertRaises(RuntimeError):
            b.get(t)

    def test_causal_lookup_and_local_reset(self):
        src = self.source()
        first = torch.tensor([[0.099], [0.1], [1.0], [1.5]])
        y = src.get(first)
        self.assertEqual(y.tolist(), [[2.], [9.], [-3.], [-3.]])
        self.assertEqual(src.last["past_end"].flatten().tolist(), [False, False, False, True])
        first[2] = 0.
        self.assertEqual(src.last["time_s"][2].item(), 1.)
        self.assertEqual(src.get(first).tolist(), [[2.], [9.], [2.], [-3.]])
        self.assertEqual(y[2].item(), -3.)
        self.assertEqual(self.source(csv_path=ROOT / "examples/targets.csv").info["unit"], "m")

    def test_invalid_input(self):
        for bad in ["", "x,y\n0,1", "time_s,target", "time_s,target\n1,2",
                    "time_s,target\n0,2\n0,1", "time_s,target\n0,nan",
                    "time_s,target\n0,0\n3,2\n1,3", "time_s,target,target_x_m\n0,1,2"]:
            with self.subTest(csv=bad):
                self.table.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.source()
        src = self.source("constant")
        for t in [torch.tensor([0]), torch.tensor([-1.0]), torch.tensor([float("nan")])]:
            with self.assertRaises(ValueError):
                src.get(t)
        with self.assertRaises(ValueError):
            self.source("constant", target=float("inf"))

    def open_udp(self, timeout=0.5):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 0))
            addr = s.getsockname()
        src = self.source("udp", udp_port=addr[1], timeout=timeout)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(sock.close)

        def send(seq, value, offset=0):
            pkt = {"seq": seq, "sent_ns": time.monotonic_ns() + offset, "target": value}
            sock.sendto(json.dumps(pkt).encode(), addr)

        return src, send

    def test_udp_stale_duplicate_order_and_silence(self):
        src, send = self.open_udp(timeout=0.10)
        with self.assertRaisesRegex(ValueError, "one environment"):
            src.get(torch.zeros(2, 1))
        send(1, "abc")
        send(2, 1, -2_000_000_000)
        send(3, 2, 2_000_000_000)
        send(4, 3)
        send(4, 8)
        send(2, 10)
        send(5, 12)
        self.assertEqual(src.get(torch.zeros(1, 1)).item(), 12.)
        self.assertEqual(src.info["invalid"], 1)
        self.assertEqual(src.info["stale"], 2)
        self.assertEqual(src.info["out_of_order"], 2)
        self.assertEqual(src.info["superseded"], 1)
        with self.assertRaises(TimeoutError):
            src.get(torch.ones(1, 1))

    def test_udp_record_episode_replay(self):
        src, send = self.open_udp()
        log = self.base / "log.csv"
        src.record_to(log)
        for i, t in enumerate([0., 0.1, 0., 0.1]):
            send(i, i + 1.)
            self.assertEqual(src.get(torch.tensor([[t]])).item(), float(i + 1))
        src.close()
        out = self.base / "replay.csv"
        subprocess.run([sys.executable, str(SENDER), "--extract", str(log),
                        "--episode", "1", "--out", str(out)], check=True, capture_output=True)
        replay = self.source(csv_path=out)
        self.assertEqual(replay.get(torch.tensor([[0.], [0.1]])).tolist(), [[3.], [4.]])


if __name__ == "__main__":
    unittest.main()
