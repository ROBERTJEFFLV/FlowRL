#!/usr/bin/env python3
"""Loopback-only test transmitter and accepted-packet log to CSV converter."""

import argparse
from bisect import bisect_right
import csv
import json
import math
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def extract(log, episode, out):
    """Keep exactly the samples used by one episode, on its simulation clock."""
    if not out:
        raise ValueError("Pass --out NEW_FILE.csv when using --extract")
    with log.open(newline="", encoding="utf-8") as f:
        rows = [(float(r["time_s"]), float(r["target"])) for r in csv.DictReader(f)
                if int(r["episode"]) == episode]
    if not rows or rows[0][0] != 0:
        raise ValueError(f"Episode {episode} missing or does not start at t=0")
    if any(b[0] <= a[0] for a, b in zip(rows, rows[1:])) or not all(
        math.isfinite(x) for pair in rows for x in pair
    ):
        raise ValueError("Invalid values or simulation timeline")
    with out.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "target"])
        writer.writerows(rows)
    print(f"{len(rows)} samples -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=9876)
    p.add_argument("--hz", type=float, default=50)
    p.add_argument("--csv", type=Path, default=ROOT / "examples" / "targets.csv")
    p.add_argument("--count", type=int, default=0, help="Zero repeats forever")
    p.add_argument("--extract", type=Path, metavar="UDP_RECORDING.csv")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.extract:
        return extract(args.extract, args.episode, args.out)
    if not 1 <= args.port <= 65535 or not 0 < args.hz <= 1000 or args.count < 0:
        p.error("Use a port in 1..65535, 0 < hz <= 1000 and count >= 0")
    sys.path.insert(0, str(ROOT))
    from flowrl.signals import read_targets
    times, values, _ = read_targets(args.csv)
    period = 1.0 / args.hz
    cycle = times[-1] + period
    print(f"{args.csv} -> 127.0.0.1:{args.port} at {args.hz:g} Hz, Ctrl+C to stop", flush=True)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        start = due = time.monotonic()
        n = 0
        while not args.count or n < args.count:
            time.sleep(max(0.0, due - time.monotonic()))
            now = time.monotonic_ns()
            offset = max(0.0, now * 1e-9 - start) % cycle
            value = values[bisect_right(times, offset) - 1]
            # Using the local monotonic clock as sequence also permits sender restarts.
            packet = json.dumps({"seq": now, "sent_ns": now, "target": value})
            sock.sendto(packet.encode(), ("127.0.0.1", args.port))
            due = max(due + period, time.monotonic())
            n += 1


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))
