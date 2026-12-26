"""Isolated FCEUX adapter/throughput probe. Never drives the user's desktop.

Inputs are a private, checksum-verified local demo installation, a UI export and
its frozen weights. No training. One adapter process per Xvfb. The parent only
batches inference. The editor remains single-window.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from adapters import controls
from adapters.window import WindowOptions, windows, process, region

now = time.monotonic


def fingerprint(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


@contextmanager
def session(app):
    with tempfile.TemporaryDirectory(prefix="bench-fc-") as home:
        state = Path(home) / ".fceux/fcs/pong.fc0"
        state.parent.mkdir(parents=True)
        shutil.copyfile(app / "pong.fc0", state)
        env = dict(
            os.environ,
            PATH=str(app / "bin") + ":" + os.environ["PATH"],
            LD_LIBRARY_PATH=str(app / "lib"),
            FLOWRL_FCEUX_HOME=home,
        )
        proc = subprocess.Popen(
            ["bash", "adapters/fceux-x11.sh", app / "pong.nes"],
            env=env,
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            pid = int(proc.stdout.readline().split()[2])
            msg = proc.stdout.readline().strip()
            display, auth = re.fullmatch(
                r"export DISPLAY=(:[0-9]+) XAUTHORITY=(/tmp/flowrl-display\.[A-Za-z0-9]+/auth)",
                msg,
            ).groups()
            assert os.getpgid(pid) == proc.pid and Path(auth).is_file()
            yield dict(display=display, auth=auth, pid=pid, pgid=proc.pid)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)


def worker(chan, identity, clock, settings):
    os.environ.update(DISPLAY=identity["display"], XAUTHORITY=identity["auth"])
    (target,) = (
        k
        for k, v in windows().items()
        if v.startswith("FCEUX ") and v.endswith(f"512×470 · PID {identity['pid']}")
    )
    options = WindowOptions.model_validate_json(settings)
    assert not options.target and options.initial == 4522
    options.target = target
    owner = f"local-benchmark-{os.getpid()}"
    controls.enable(target, owner)
    lease = controls.permit(target)

    def heartbeat():
        while not lease.stopped.wait(0.1):
            if now() - clock.value > 0.5:
                continue
            try:
                controls.heartbeat(target, owner)
            except RuntimeError:
                return

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        with controls.controller(options) as ctl:
            for key in ("period", "comma", "backslash", "p", "backslash"):
                ctl.tap(key)
            ctl.calibrate()

            def frame():
                return process(ctl.image, options)

            def crop():
                return region(ctl.image, options.crop)

            def reset():
                nonlocal baseline, previous
                begin = now()
                confirmed = ctl.reset()
                baseline = region(ctl.image, options.end_region).astype(np.float32)
                previous = crop()
                return dict(
                    frame=confirmed["after"],
                    released=confirmed["released"],
                    start=fingerprint(previous),
                    pixel=frame(),
                    reset_ms=(now() - begin) * 1000,
                )

            baseline = previous = None
            chan.send(dict(ready=target, **reset()))
            while True:
                cmd = chan.recv()
                if cmd == "quit":
                    return
                try:
                    if cmd == "reset":
                        result = reset()
                    elif cmd == "focus-loss":
                        from Xlib import X

                        ctl.win.d.set_input_focus(
                            X.PointerRoot, X.RevertToParent, X.CurrentTime
                        )
                        ctl.win.d.sync()
                        result = dict(focused=ctl.win.focused())
                    elif cmd == "stop":
                        controls.stop()
                        result = dict(stopped=lease.stopped.is_set())
                    elif cmd == "profile":
                        # Record call durations without replacing any input or focus checks.
                        names = {
                            ctl.win.key.__code__: "key",
                            ctl.win.capture.__code__: "capture",
                            ctl._advance.__code__: "advance",
                            lease.stopped.wait.__code__: "wait",
                        }
                        durations = {name: [] for name in names.values()}
                        starts = {}

                        def monitor(f, event, arg):
                            code = f.f_code
                            if code in names:
                                if event == "call":
                                    starts[code] = now()
                                elif event == "return" and code in starts:
                                    durations[names[code]].append(
                                        1000 * (now() - starts.pop(code))
                                    )

                        sys.setprofile(monitor)
                        try:
                            event = ctl.step(5)
                        finally:
                            sys.setprofile(None)
                        result = dict(event=event, timing_ms=durations)
                    elif cmd == "speed":
                        result = ctl.tap("equal")
                    else:
                        t = now()
                        record = ctl.step(cmd)
                        step_ms = (now() - t) * 1e3
                        assert record["released"] and record["observed"] == list(
                            range(
                                record["before"] + 1,
                                record["before"] + 1 + options.frames_per_action,
                            )
                        )
                        pixels = frame()
                        current = crop()
                        motion = float(
                            np.abs(current.astype(np.float32) - previous).mean() / 255
                        )
                        previous = current
                        measured = float(
                            region(ctl.image, options.measure).mean() / 255
                        )
                        delta = float(
                            np.abs(
                                region(ctl.image, options.end_region) - baseline
                            ).mean()
                            / 255
                        )
                        result = dict(
                            pixel=pixels,
                            digest=fingerprint(current),
                            motion=motion,
                            measured=measured,
                            terminated=delta >= options.end_threshold,
                            step_ms=step_ms,
                            **record,
                        )
                    chan.send(result)
                except Exception as e:
                    chan.send(
                        dict(
                            error=str(e),
                            held=sorted(lease.held),
                            stopped=lease.stopped.is_set(),
                        )
                    )
                    return
    except Exception as exc:
        chan.send(dict(error=str(exc)))
    finally:
        controls.stop()
        chan.close()


class Client:
    def __init__(self, stack, identity, settings):
        ctx = mp.get_context("spawn")
        self.identity = identity
        self.clock = ctx.Value("d", now())
        self.channel, other = ctx.Pipe()
        self.proc = ctx.Process(
            target=worker, args=(other, identity, self.clock, settings)
        )
        self.proc.start()
        other.close()
        self.stop = threading.Event()

        def pulse():
            while not self.stop.wait(0.1):
                self.clock.value = now()

        threading.Thread(target=pulse, daemon=True).start()
        stack.callback(self.close)
        msg = self.recv()
        self.target = msg["ready"]
        self.current = msg

    def close(self):
        self.stop.set()
        if self.proc.is_alive():
            try:
                self.channel.send("quit")
            except (EOFError, BrokenPipeError):
                pass
        self.proc.join(3)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(3)
        self.channel.close()

    def recv(self, expected=False):
        if not self.channel.poll(10):
            raise TimeoutError("worker timeout")
        self.current = self.channel.recv()
        if ("error" in self.current) != expected:
            raise RuntimeError(str(self.current.get("error", "expected a stop")))
        return self.current


def issue(pool, commands):
    for c, m in zip(pool, commands, strict=True):
        c.channel.send(m)
    return [c.recv() for c in pool]


def record(result):
    return {k: v for k, v in result.items() if k != "pixel"}


def frozen(graph, ckpt):
    import torch
    from app.core.seeding import derive_seed, seed_rngs
    from app.nodes.utility.graph_model import build_graph_model
    from flowrl import Config
    from flowrl.models import PolicyHead

    seed = graph["settings"]["seed"]
    modules = {}
    for n in graph["nodes"]:
        if n["type"] == "SequentialModel" and n["data"]["label"] in (
            "Actor",
            "CNN Encoder",
        ):
            seed_rngs(derive_seed(seed, n["id"]))
            modules[n["data"]["label"]] = build_graph_model(
                json.loads(n["data"]["params"]["layers"])
            )
    torch.manual_seed(seed)
    model = (
        PolicyHead(
            Config(device="cuda:0", model="gru", hidden=256),
            0,
            7,
            True,
            custom=modules["Actor"],
            encoder_net=modules["CNN Encoder"],
            image_sample=torch.zeros(1, 1, 84, 84, device="cuda"),
        )
        .cuda()
        .eval()
    )
    if ckpt:
        saved = torch.load(ckpt, weights_only=True, map_location="cpu")
        model.load_state_dict(
            {k.removeprefix("module.0.module."): v for k, v in saved["actor"].items()}
        )
    return model.requires_grad_(False)


def sample(pool, model, steps, controller="model", prelude=None, seconds=None):
    import torch
    from flowrl.hardware import cuda_image_precision

    n = len(pool)
    reset = issue(pool, ["reset"] * n)
    if prelude is not None:
        issue(pool, [prelude] * n)
    start = [fingerprint(c.current["pixel"]) for c in pool]
    hidden = torch.zeros(n, 256, device="cuda")
    reset_flags = torch.ones(n, 1, dtype=torch.bool, device="cuda")
    cpu_rng = np.random.default_rng(127)
    rows = []
    begin = now()
    with torch.inference_mode(), cuda_image_precision():
        for j in range(steps):
            if seconds is not None and now() - begin >= seconds:
                break
            step_start = now()
            if controller == "model":
                x = torch.from_numpy(
                    np.stack([c.current["pixel"] for c in pool])
                ).cuda()
                logits, hidden = model(hidden[:, :0], hidden, reset_flags, x)
                reset_flags.zero_()
                acts = logits.argmax(-1).tolist()
            elif controller == "random":
                acts = cpu_rng.integers(0, 7, size=n).tolist()
            else:
                acts = [0] * n
            decision_ms = (now() - step_start) * 1e3
            results = issue(pool, acts)
            rows.append(
                dict(results=list(map(record, results)), decision_ms=decision_ms)
            )
            if any(m["terminated"] for m in results):
                break
    elapsed = now() - begin
    returns = [
        sum(
            0.5 * row["results"][i]["motion"]
            + 0.3 * row["results"][i]["measured"]
            - row["results"][i]["terminated"]
            for row in rows
        )
        for i in range(n)
    ]
    return dict(
        starts=start,
        reset=list(map(record, reset)),
        rows=rows,
        n=len(rows) * n,
        time_s=elapsed,
        throughput=len(rows) * n / elapsed,
        returns=returns,
    )


def signature(row):
    return [
        [
            (
                x["action"],
                x["digest"],
                x["motion"],
                x["measured"],
                x["terminated"],
                x["observed"],
            )
            for x in r["results"]
        ]
        for r in row["rows"]
    ]


def run(args):
    root = args.home.resolve()
    subprocess.run(["sha256sum", "--quiet", "-c", "local.sha256"], cwd=root, check=True)
    graph = json.loads(args.graph.read_text())
    opts = next(
        n["data"]["params"]["window"]
        for n in graph["nodes"]
        if n["type"] == "FlowRLEnv"
    )
    assert WindowOptions.model_validate_json(opts).frames_per_action == 30
    model = frozen(graph, args.checkpoint)
    runs = {"sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()}

    def save():
        args.out.write_text(json.dumps(runs, ensure_ascii=False, indent=1) + "\n")

    with ExitStack() as stack:
        pool = []
        for n in (1, 2, 4):
            startup = now()
            while len(pool) < n:
                identity = stack.enter_context(session(root))
                pool.append(Client(stack, identity, opts))
            boot = now() - startup
            runs["targets"] = [
                dict(target=c.target, display=c.identity["display"]) for c in pool
            ]
            print("private displays", runs["targets"], flush=True)
            warm = sample(pool, model, 2)
            if args.budgets:
                fixed = [sample(pool, model, 8 // n) for _ in range(3)]
                wall = [sample(pool, model, 10, seconds=1.8) for _ in range(3)]
                runs[str(n)] = dict(
                    new_clients_s=boot, warmup=warm, total8=fixed, wall=wall
                )
                save()
                # Equal wall budgets need not yield equal counts. Verify every
                # row against the one-window trajectory at its own time index.
                reference = signature(runs["1"]["total8"][0])
                for trial in fixed + wall:
                    for k, row in enumerate(signature(trial)):
                        assert all(item == reference[k][0] for item in row), (n, k)
                if n == 1:
                    issue(pool, ["reset"])
                    runs["profiles"] = [issue(pool, ["profile"])[0] for _ in range(4)]
                print(
                    "samples/s",
                    n,
                    [[r["throughput"] for r in reps] for reps in (fixed, wall)],
                    flush=True,
                )
                save()
                continue
            repeats = [sample(pool, model, 4) for _ in range(3)]
            assert all(signature(r) == signature(repeats[0]) for r in repeats)
            assert all(
                len(set(step)) == 1
                for step in (
                    [x["digest"] for x in row["results"]] for row in repeats[0]["rows"]
                )
            )
            runs[str(n)] = dict(warmup=warm, repeats=repeats)
            print("samples/s", n, [r["throughput"] for r in repeats], flush=True)
            save()
            if n == 2:
                issue(pool, ["reset"] * 2)
                both = issue(pool, [1, 2])
                assert both[0]["digest"] != both[1]["digest"]
                issue(pool[:1], ["reset"])
                partial = issue(pool, [2, 1])
                assert partial[0]["before"] == 4522 and partial[1]["before"] == 4552
                runs["opposite"] = list(map(record, both))
                runs["partial"] = list(map(record, partial))
                save()
        if args.budgets:
            return
        for label, prelude in [("up", 1), ("down", 2)]:
            paired = {}
            for name in ("noop", "random", "before", "after"):
                net = frozen(graph, None) if name == "before" else model
                paired[name] = sample(
                    pool[:1],
                    net,
                    15,
                    name if name in ("noop", "random") else "model",
                    prelude,
                )
                print(label, name, paired[name]["returns"], flush=True)
            assert len({r["starts"][0] for r in paired.values()}) == 1
            runs[label] = paired
            save()
        assert runs["up"]["noop"]["starts"] != runs["down"]["noop"]["starts"]
        # Exercise separate leases and leave one live for the UI speed hotkey test.
        lost, dead, stale, alive = pool
        issue(pool, ["reset"] * 4)
        assert not issue([lost], ["focus-loss"])[0]["focused"]
        assert os.getpgid(dead.identity["pid"]) == dead.identity["pgid"]
        os.kill(dead.identity["pid"], signal.SIGKILL)
        stale.stop.set()
        time.sleep(1.45)
        for name, c in zip(("focus", "exit", "timeout"), pool[:3]):
            c.channel.send(1)
            runs[name] = c.recv(expected=True)
            assert runs[name]["stopped"] and not runs[name]["held"]
        good = issue([alive], [1])[0]
        assert good["before"] == 4522 and good["after"] == 4552 and good["released"]
        runs["survivor"] = record(good)
        save()
        issue([alive], ["speed"])
        runs["speed"] = []
        for _ in range(3):
            fast = sample([alive], model, 4)
            assert signature(fast) == signature(runs["1"]["repeats"][0])
            runs["speed"].append(fast)
            print("speed", fast["throughput"], flush=True)
            save()
        assert issue([alive], ["stop"])[0]["stopped"]
        alive.channel.send(2)
        runs["stopped"] = alive.recv(expected=True)
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--home",
        type=Path,
        required=True,
        help="Checksummed, local FCEUX demo installation",
    )
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--budgets",
        action="store_true",
        help="Only fixed total and fixed wall time probes",
    )
    run(p.parse_args())
