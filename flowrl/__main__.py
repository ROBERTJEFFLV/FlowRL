"""Headless interface. Defaults match the custom node pack."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import torch
from . import Config, run
from .runner import versions
from .reward_terms import parse_terms
from .hardware import check_device


def main():
    p = argparse.ArgumentParser(
        prog="python -m flowrl",
        description="Preview, train, or evaluate one TorchRL experiment.",
    )
    p.add_argument("mode", choices=["train", "eval", "preview", "doctor"])
    p.add_argument(
        "--config",
        type=Path,
        help="Saved config.json. Explicit options replace its fields.",
    )
    for key, value in vars(Config()).items():
        opts = (
            {"action": argparse.BooleanOptionalAction}
            if type(value) is bool
            else {"type": parse_terms if key == "reward_terms" else type(value)}
        )
        p.add_argument(
            "--" + key.replace("_", "-"),
            default=argparse.SUPPRESS,
            help=f"default: {value!r}",
            **opts,
        )
    a = vars(p.parse_args())
    mode = a.pop("mode")
    conf = a.pop("config")
    opts = json.loads(conf.read_text(encoding="utf8")) if conf else {}
    if os.getenv("FLOWRL_DEVICE"):
        opts["device"] = os.environ["FLOWRL_DEVICE"]
    opts.update(a)
    if mode == "doctor":
        requested = opts.get("device", Config.device)
        result = dict(
            versions=versions(),
            python=sys.executable,
            cuda=torch.cuda.is_available(),
            gpu_count=torch.cuda.device_count(),
            requested_device=requested,
            cuda_runtime=torch.version.cuda,
        )
        try:
            result["hardware"] = check_device(requested)
        except RuntimeError as exc:
            result.update(status="failed", error=str(exc))
            print(json.dumps(result, indent=2))
            raise SystemExit(1) from None
        result.update(status="passed", device=result["hardware"]["device"])
        print(json.dumps(result, indent=2))
        return
    cfg = Config(**opts)
    result = run(
        cfg, mode, progress=lambda m: print(json.dumps(m), file=sys.stderr, flush=True)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
