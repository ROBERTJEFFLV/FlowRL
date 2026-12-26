"""Optional private-display benchmark of the calibrated 4522-frame fixture.

From the repo root run python tests/gui_window_trials.py --help. Set
FLOWRL_TEST_ROM to your own local file and FLOWRL_TEST_PROFILE to a disposable
copy of the configured .fceux directory. Alternatively set FLOWRL_TEST_LAUNCHER
to a trusted bash script that starts a private display, honours FLOWRL_FCEUX_HOME
and emits the same two startup lines as adapters/fceux-x11.sh. Never use a
daily desktop, personal saves or an already running client as a fixture.
"""

import argparse
import base64
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess as sp
import tempfile
import time

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from gui_external_round2 import External

ROOT = Path(__file__).resolve().parents[1]


def emulation_fixture(folder, settings):
    """Build a command and isolated writable home without launching anything."""
    home = folder / "fceux-home"
    home.mkdir(mode=0o700)
    env = dict(settings, HOME=str(home), FLOWRL_FCEUX_HOME=str(home))
    for key in ("DISPLAY", "XAUTHORITY", "WAYLAND_DISPLAY", "XDG_CONFIG_HOME",
                "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        env.pop(key, None)
    if env.get("FLOWRL_TEST_LAUNCHER"):
        launcher = Path(env["FLOWRL_TEST_LAUNCHER"]).expanduser().resolve(strict=True)
        if not launcher.is_file():
            raise ValueError("FLOWRL_TEST_LAUNCHER must name a local bash script")
        return ["bash", str(launcher)], env
    if not env.get("FLOWRL_TEST_ROM") or not env.get("FLOWRL_TEST_PROFILE"):
        raise ValueError("Set FLOWRL_TEST_ROM and FLOWRL_TEST_PROFILE or FLOWRL_TEST_LAUNCHER")
    rom = Path(env["FLOWRL_TEST_ROM"]).expanduser().resolve(strict=True)
    profile = Path(env["FLOWRL_TEST_PROFILE"]).expanduser()
    if not rom.is_file() or not profile.is_dir() or profile.name != ".fceux":
        raise ValueError("Provide a local game file and a disposable .fceux directory")
    if profile.is_symlink() or any(
        p.is_symlink() or not (p.is_file() or p.is_dir()) for p in profile.rglob("*")
    ):
        raise ValueError("The test profile must contain only local files and directories")
    shutil.copytree(profile, home / ".fceux")
    return ["bash", str(ROOT / "adapters/fceux-x11.sh"), str(rom)], env


def private_display(log, group):
    process = re.search(r"^FCEUX PID ([0-9]+)\b", log, re.M)
    display = re.search(
        r"^export DISPLAY=(:[0-9]+) XAUTHORITY=(/tmp/flowrl-display\.[A-Za-z0-9]+/auth)$",
        log, re.M,
    )
    if not process or not display:
        raise RuntimeError("Missing private display or FCEUX PID in launcher output")
    pid = int(process[1])
    auth = Path(display[2])
    if (
        os.getpgid(pid) != group or not auth.is_file() or auth.resolve() != auth
        or auth.stat().st_uid != os.getuid() or auth.parent.stat().st_mode & 0o077
    ):
        raise RuntimeError("Refusing a shared display or unrelated process")
    return pid, {"DISPLAY": display[1], "XAUTHORITY": str(auth)}


def terminate_session(proc):
    if proc and proc.poll() is None:
        # These two private sessions were created with start_new_session=True.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except sp.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        except ProcessLookupError:
            proc.wait(timeout=5)


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


class Trial(External):
    """Start the user's duplicate-save launcher, then bind by visible UI identity."""

    def __init__(self, browser, out, port):
        if not __debug__:
            raise RuntimeError("The fixture requires assertions, remove python -O")
        out.mkdir(parents=True, exist_ok=False)
        self.emu = self.studio = self.page = None
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.port = port
        self.env = dict(
            os.environ,
            FLOWRL_CODEFY_DATA=str(self.path / "data"),
            CODEFYUI_PROJECTS_ROOT=str(self.path / "projects"),
            PORT=str(port),
        )
        self.out = out
        try:
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                check.bind(("127.0.0.1", port))
            log = self.path / "emulator.log"
            command, emu_env = emulation_fixture(self.path, self.env)
            with log.open("w") as f:
                self.emu = sp.Popen(
                    command, cwd=ROOT, env=emu_env,
                    stdout=f,
                    stderr=sp.STDOUT,
                    start_new_session=True,
                )
            for _ in range(240):
                if self.emu.poll() is not None:
                    raise RuntimeError("Private launcher exited before display was ready")
                text = log.read_text()
                if "export DISPLAY=" in text:
                    break
                time.sleep(0.1)
            pid, display = private_display(text, self.emu.pid)
            self.env.update(display)
            with (self.path / "studio.log").open("w") as f:
                self.studio = sp.Popen(
                    ["bash", "start.sh"], cwd=ROOT,
                    env=self.env,
                    stdout=f,
                    stderr=sp.STDOUT,
                    start_new_session=True,
                )
            for _ in range(400):
                assert self.studio.poll() is None
                with socket.socket() as check:
                    if not check.connect_ex(("127.0.0.1", port)):
                        break
                time.sleep(0.1)
            else:
                raise TimeoutError("Private FlowRL server did not become ready")
            page = browser.new_page(
                viewport={"width": 1920, "height": 1080}, locale="zh-CN"
            )
            super().__init__(page, out, pid)
            page.goto(f"http://127.0.0.1:{port}")
            self.pause(950)
            write(
                out / "fixture.json",
                dict(
                    pid=pid,
                    port=port,
                    display=self.env["DISPLAY"],
                    server=self.studio.pid,
                    entry=page.locator("script[src]").first.get_attribute("src"),
                ),
            )
        except BaseException:
            self.close()
            raise

    def start(self):
        self.begin("Trial_" + str(self.port))
        self.configure()
        self.window()
        self.hit("动作与时间")
        self.fill("持续帧数", 30)
        self.last = 4522
        self.reset()
        self.shot("21-ready")

    def close(self):
        with ExitStack() as cleanup:
            cleanup.callback(self.tmp.cleanup)
            cleanup.callback(terminate_session, self.emu)
            cleanup.callback(terminate_session, self.studio)
            if self.page and not self.page.is_closed():
                self.page.close()

    @property
    def feedback(self):
        return self.dialog.get_by_role("status")

    def pixels(self):
        img = self.dialog.get_by_role("img", name="Window 实际画面")
        raw = base64.b64decode(img.get_attribute("src").split(",")[1])
        with Image.open(io.BytesIO(raw)) as image:
            assert image.size == (512, 470)
            return np.array(image.convert("RGB"))

    def feedback_frame(self, n):
        expect(self.feedback).to_contain_text(f"采集帧 {n}", timeout=4000)
        txt = self.feedback.inner_text()
        assert "按键已释放" in txt
        return txt

    def reset(self):
        self.hit("复位")
        self.feedback_frame(4522)
        self.last = 4522

    def check(self):
        msg = self.feedback_frame(self.last + 30)
        observed = list(
            map(int, re.search(r"(\d+(?: → \d+){30})", msg)[1].split(" → "))
        )
        assert observed == list(range(self.last, self.last + 31))
        self.last += 30
        return dict(
            pid=self.pid,
            first=observed[0],
            observed=observed[1:],
            status=msg,
            hold_ms=float(re.search(r"([0-9.]+) ms", msg)[1]),
        )

    def speed(self, key):
        field = self.role("textbox", name="窗口快捷键")
        if not field.is_visible():
            self.click("准备窗口 · 手动按键（校准前可用）")
        field.fill(key)
        self.hit("发送一次")
        expect(self.feedback).to_contain_text("已发送 " + key)
        self.pause(350)


def batch(trials, actions):
    for trial, action in zip(trials, actions, strict=True):
        trial.hit("触发 " + action)
    return [trial.check() for trial in trials]


def reset_all(trials):
    start = time.monotonic()
    for t in trials:
        t.hit("复位")
    for t in trials:
        t.feedback_frame(4522)
        t.last = 4522
    return time.monotonic() - start


def bench(trials, label, wall=1.75, reference=None):
    runs = []
    n = len(trials)
    for mode in ("warmup", "total", "per_window", "wall"):
        for i in range(1 if mode == "warmup" else 3):
            reset = reset_all(trials)
            if reference:
                trials[0].pause(210)
                first = trials[0].pixels()
                previous = [first] * n
                assert all(signature(t.pixels()) == signature(first) for t in trials)
            start = time.monotonic()
            data = []
            count = {"warmup": 1, "total": 4 // n, "per_window": 2, "wall": 0}[mode]
            while len(data) < count or (
                mode == "wall" and (time.monotonic() - start) < wall
            ):
                t = time.monotonic()
                if reference:
                    step = reference["transitions"][len(data)]
                    result = batch(trials, [step["name"]] * n)
                    current = [t.pixels() for t in trials]
                    for j, (row, image) in enumerate(zip(result, current, strict=True)):
                        row.update(
                            hash=signature(image), **score(image, previous[j], first)
                        )
                        row["delta_reward"] = abs(row["reward"] - step["reward"])
                        assert row["delta_reward"] < 1e-5
                        assert row["observed"] == step["observed"]
                    assert len({row["hash"] for row in result}) == 1
                    previous = current
                else:
                    result = batch(trials, ["UP" if len(data) % 2 == 0 else "DOWN"] * n)
                data.append(
                    dict(rows=result, begin_s=t - start, end_s=time.monotonic() - start)
                )
            elapsed = time.monotonic() - start
            valid = sum(row["end_s"] <= wall or mode != "wall" for row in data) * n
            rate = valid / (elapsed if mode != "wall" else wall)
            runs.append(
                dict(
                    mode=mode,
                    repeat=i,
                    n=n,
                    identity=reference["canvas"]["identity"] if reference else None,
                    wall_limit_s=wall,
                    reset_s=reset,
                    total_s=elapsed,
                    decisions=valid,
                    rate=rate,
                    frames_s=30 * rate,
                    steps=data,
                )
            )
            write(trials[0].out.parent / (label + ".json"), runs)
            print(label, mode, i, rate, flush=True)


def signature(a):
    return hashlib.sha256(a[30:406, 16:496].tobytes()).hexdigest()


def opposite(trials):
    reset_all(trials)
    states = batch(trials, ["UP" if i % 2 == 0 else "DOWN" for i in range(len(trials))])
    trials[0].pause(450)
    for t, row in zip(trials, states, strict=True):
        t.shot(f"opposite-{len(trials)}")
        row["hash"] = signature(t.pixels())
    trials[0].reset()
    trials[0].pause(450)
    for t, row in zip(trials, states, strict=True):
        row["after_reset_first"] = signature(t.pixels())
    write(trials[0].out.parent / f"opposite-{len(trials)}.json", states)
    assert len({r["hash"] for r in states}) == 2
    assert all(
        (r["hash"] == r["after_reset_first"]) == (i != 0) for i, r in enumerate(states)
    )


def score(current, prev, start):
    # Independent check on RGB screenshots, not the emulator or game state.
    motion = float(
        np.abs(current[30:406, 16:496].astype(np.float32) - prev[30:406, 16:496]).mean()
        / 255
    )
    signal = float(current[264:280, 24:40].mean() / 255)
    change = float(
        np.abs(
            current[38:56, 432:448].astype(np.float32) - start[38:56, 432:448]
        ).mean()
        / 255
    )
    if change > 0.5:
        raise RuntimeError(f"Ambiguous end region ({change:.6f}), check for occlusion")
    return dict(
        motion=motion,
        signal=signal,
        proxy_end=change >= 0.05,
        change=change,
        reward=0.5 * motion + 0.3 * signal - (change >= 0.05),
    )


def observe(t):
    t.pause(290)
    return t.pixels()


def speed_check(t):
    rows = []
    for phase, shortcut in (("normal", None), ("fast", "equal"), ("restore", "minus")):
        if shortcut:
            t.speed(shortcut)
        for i in range(4):
            t.reset()
            prev = start = observe(t)
            seq = []
            for key in ("UP", "DOWN"):
                row = batch([t], [key])[0]
                pixels = observe(t)
                row.update(hash=signature(pixels), **score(pixels, prev, start))
                prev = pixels
                seq.append(row)
            rows.append(dict(mode=phase, repeat=i, samples=seq))
            write(t.out.parent / "speed.json", rows)
        t.shot("speed-" + phase)


def quality(t, run, limit=8):
    import torch
    from replay_external import Frozen

    torch.set_num_threads(1)
    states = {
        key: Frozen(run, checkpoint)
        for key, checkpoint in (("before", "initial.pt"), ("after", "latest.pt"))
    }

    def digest():
        return {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in run.glob("*.pt")
        }

    original = digest()
    actions = list(
        json.loads(json.loads((run / "config.json").read_text())["window"])["actions"]
    )
    folder = t.out.parent / "quality"
    folder.mkdir(exist_ok=True)
    episodes = []
    for i, opening in enumerate(("UP", "DOWN")):
        for policy in ("NOOP", "UP", "random", "before", "after"):
            rng = np.random.default_rng(821 + i)
            t.reset()
            start = observe(t)
            prelude = batch([t], [opening])[0]
            prev = observe(t)
            if policy in states:
                states[policy].reset()
            label = opening + "-" + policy
            if policy == "NOOP":
                Image.fromarray(start).save(folder / (opening + "-reset.png"))
                Image.fromarray(prev).save(folder / (opening + "-prelude.png"))
            history = []
            begin = time.monotonic()
            for k in range(limit):
                if policy in states:
                    action, probs = states[policy].decide(prev)
                    key = actions[action]
                else:
                    key = (
                        actions[rng.integers(len(actions))]
                        if policy == "random"
                        else policy
                    )
                    probs = None
                row = batch([t], [key])[0]
                rgb = observe(t)
                row.update(
                    key=key, probs=probs, hash=signature(rgb), **score(rgb, prev, start)
                )
                Image.fromarray(rgb).save(folder / (label + f"-{k}.png"))
                prev = rgb
                history.append(row)
                if row["proxy_end"]:
                    break
            ended = history[-1]["proxy_end"]
            episodes.append(
                dict(
                    opening=opening,
                    policy=policy,
                    prelude=prelude,
                    samples=history,
                    proxy=sum(r["reward"] for r in history),
                    score=None,
                    game_over=None,
                    reason="region threshold" if ended else "horizon",
                    seconds=time.monotonic() - begin,
                    steps=len(history),
                )
            )
            write(folder / "episodes.json", episodes)
            print(label, episodes[-1]["proxy"], episodes[-1]["reason"], flush=True)
    write(
        folder / "artifacts.json", dict(before=original, after=digest(), run=run.name)
    )
    assert original == digest()


def anomaly(t, peer, case):
    """Disposable test OS fixtures. No synthetic keys, no actions outside FlowRL."""
    assert t.emu.poll() is None and os.getpgid(t.pid) == t.emu.pid
    assert t.port != peer.port and t.pid != peer.pid
    assert t.env["DISPLAY"] != peer.env["DISPLAY"]
    t.reset()
    peer.reset()
    before = signature(observe(t))
    marker = None
    fixture = t.env
    try:
        if case == "timeout":
            os.kill(t.pid, signal.SIGSTOP)
        if case == "focus":
            marker = sp.Popen(
                ["xmessage", "-title", "FocusFault", "Test only"],
                env=t.env,
                stderr=sp.DEVNULL,
            )
            focus = sp.check_output(
                [
                    "xdotool",
                    "search",
                    "--onlyvisible",
                    "--sync",
                    "--name",
                    "FocusFault",
                ],
                env=fixture,
                timeout=4,
            ).splitlines()[0]
            sp.check_call(["xdotool", "windowfocus", focus], env=fixture, timeout=2)
        t.fill("持续帧数", 120)
        t.hit("触发 UP")
        if case in ("offline", "stop", "exit"):
            t.pause(200)
            if case == "offline":
                t.page.reload()
            elif case == "stop":
                t.hit("紧急释放")
            elif case == "exit":
                t.emu.terminate()
                t.emu.wait(timeout=5)
        intact = batch([peer], ["DOWN"])[0]
        if case == "offline":
            t.pause(1100)
            t.reopen("Trial_" + str(t.port))
            t.window()
            t.target()
            t.hit("动作与时间")
        t.pause(500)
        t.shot("fault-" + case)
        txt = t.feedback.inner_text()
        disabled = t.dialog.get_by_role(
            "button", name="触发 UP", exact=True
        ).is_disabled()
        result = dict(
            case=case, first=before, feedback=txt, disabled=disabled, peer=intact
        )
        write(t.out.parent / (case + ".json"), result)
        print(case, txt, disabled, flush=True)
        assert disabled and "采集帧 4642" not in txt
    finally:
        if marker:
            marker.terminate()
            marker.wait(timeout=4)
            win = sp.check_output(
                [
                    "xdotool",
                    "search",
                    "--onlyvisible",
                    "--pid",
                    str(t.pid),
                    "--name",
                    "^FCEUX",
                ],
                env=fixture,
                timeout=2,
            ).splitlines()[0]
            sp.check_call(["xdotool", "windowfocus", win], env=fixture, timeout=2)
        if case == "timeout" and t.emu.poll() is None:
            os.kill(t.pid, signal.SIGCONT)
    if case != "exit":
        t.pause(600)
        t.fill("持续帧数", 30)
        t.arm()
        t.reset()
        t.shot("recovered-" + case)
        assert signature(observe(t)) == before


def visual_check(t):
    """Manually label the resulting paired screenshots before interpreting the signal."""
    folder = t.out.parent / "labels"
    folder.mkdir(exist_ok=True)
    t.reset()
    prev = start = observe(t)
    sequence = []
    Image.fromarray(start).save(folder / "4522.png")
    for i in range(16):
        sample = batch([t], ["UP" if i == 0 else "NOOP"])[0]
        rgb = observe(t)
        Image.fromarray(rgb).save(folder / (str(t.last) + ".png"))
        sample.update(**score(rgb, prev, start))
        sequence.append(sample)
        prev = rgb
    write(folder / "transitions.json", sequence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/window-trials")
    parser.add_argument("--windows", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--port", type=int, default=8160, help="first local port")
    parser.add_argument("--labels", action="store_true", help="save images for manual scoring")
    args = parser.parse_args()
    if not 1 <= args.port <= 65536 - args.windows:
        parser.error("invalid range of local ports")
    if not (os.getenv("FLOWRL_TEST_LAUNCHER") or
            (os.getenv("FLOWRL_TEST_ROM") and os.getenv("FLOWRL_TEST_PROFILE"))):
        parser.error("Configure a private fixture as described in --help")
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="trial-", dir=args.output))
    print(f"Trial artifacts: {root}", flush=True)
    with sync_playwright() as playwright, ExitStack() as cleanup:
        browser = playwright.chromium.launch()
        cleanup.callback(browser.close)
        trials = []
        for i in range(args.windows):
            trial = Trial(browser, root / f"client-{i}", args.port + i)
            cleanup.callback(trial.close)
            if any(t.env["DISPLAY"] == trial.env["DISPLAY"] for t in trials):
                raise RuntimeError("Clients must have separate private displays")
            trial.start()
            trials.append(trial)
        bench(trials, f"isolated-{len(trials)}")
        if args.labels:
            visual_check(trials[0])


if __name__ == "__main__":
    main()
