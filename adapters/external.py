"""Single-client external visual environment. No emulator process or policy lives here."""

from __future__ import annotations

from contextlib import ExitStack
import time

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data import Categorical, Composite, Unbounded
from torchrl.envs import EnvBase

from .controls import controller, mapping
from .window import WindowOptions, process, region


class WindowEnv(EnvBase):
    def __init__(self, cfg):
        super().__init__(device=cfg.device, batch_size=[])
        o = self.options = WindowOptions.model_validate_json(cfg.window)
        self.limit = cfg.max_steps
        self.realtime = o.timing == "realtime"
        self.dt = o.hold_ms / 1000 if self.realtime else o.frames_per_action / o.fps
        self.action_spec = Categorical(len(mapping(o)), shape=(), device=self.device)
        signals = ["mean_abs_pixel_delta", "brightness", "elapsed_s"]
        if o.measure:
            signals.append("region_brightness")
        self.observation_spec = Composite(
            signals=Unbounded(shape=(len(signals),), device=self.device),
            pixels=Unbounded(
                shape=(1 if o.gray else 3, o.height, o.width), device=self.device
            ),
            device=self.device,
        )
        self.reward_spec = Unbounded(shape=(1,), device=self.device)
        self.done_spec = Composite(
            **{
                key: Categorical(2, shape=(1,), dtype=torch.bool, device=self.device)
                for key in ("done", "terminated", "truncated")
            },
            device=self.device,
        )
        self.flowrl_physics = dict(
            backend="X11",
            device="external",
            mode="realtime" if self.realtime else "visible-counter",
            actions=list(o.actions),
            frame_rate=o.fps,
            signals=signals,
            end_threshold=o.end_threshold if o.end_region else None,
            end_max_delta=o.end_max_delta if o.end_region else None,
            end_detection=(
                "bounded_region_proxy" if o.end_max_delta < 1 else "legacy_region_proxy"
            ) if o.end_region else None,
            reward_metric="mean_abs_pixel_delta (motion proxy, not game score)",
            score=None,
            progress=None,
            death=None,
            resets=[],
        )
        self.resources = ExitStack()
        self.control = None
        self.cancelled = None
        self.is_closed = False

    def _set_seed(self, seed):
        # Reset is the configured external shortcut. No internal emulator RNG access.
        pass

    def _observation(self, motion, seconds):
        start = time.monotonic_ns()
        pixels = process(self.control.image, self.options)
        signals = [motion, float(self.raw.mean() / 255), seconds]
        if self.options.measure:
            signals.append(
                float(region(self.control.image, self.options.measure).mean() / 255)
            )
        ready = time.monotonic_ns()
        td = TensorDict(
            dict(
                pixels=torch.from_numpy(pixels),
                signals=torch.tensor(signals, dtype=torch.float32),
            ),
            [],
        )
        if self.device.type == "cuda":
            td = td.to(self.device)
            torch.cuda.synchronize(self.device)
        end = time.monotonic_ns()
        self.stamp = self.control.win.captured_ns
        self.timing = dict(
            preprocess_ms=(ready - start) / 1e6,
            capture_ms=self.control.win.capture_ms,
            h2d_bytes=pixels.nbytes + 4 * len(signals)
            if self.device.type == "cuda"
            else 0,
            transfer_ms=(end - ready) / 1e6 if self.device.type == "cuda" else 0.0,
        )
        return td

    def _reset(self, tensordict=None, **kwargs):
        if self.control is None:
            self.control = self.resources.enter_context(
                controller(self.options, self.cancelled)
            )
        feedback = self.control.reset()
        self.flowrl_physics["resets"].append(feedback)
        self.age = 0
        self.raw = region(self.control.image, self.options.crop)
        if self.options.end_region:
            self.baseline = region(self.control.image, self.options.end_region).astype(
                np.float32
            )
        return self._observation(0.0, 0.0)

    def before_decision(self):
        # Pause only at a decision boundary, never while a key is held.
        self.control.guard()
        while self.control.current.paused:
            self.control.current.stopped.wait(0.02)
            self.control.guard()

    def _step(self, tensordict):
        start = time.monotonic_ns()
        stamp = self.stamp
        event = self.control.step(int(tensordict["action"].item()))
        step_ms = (time.monotonic_ns() - start) / 1e6
        raw = region(self.control.image, self.options.crop)
        motion = float(np.abs(raw.astype(np.float32) - self.raw).mean() / 255)
        self.raw = raw
        self.age += 1
        elapsed = (event["next_capture_ns"] - stamp) / 1e9 if self.realtime else self.dt
        if elapsed <= 0:
            raise RuntimeError("观测时间未前进，停止采样")
        delta = None
        if self.options.end_region:
            current = region(self.control.image, self.options.end_region)
            delta = float(np.abs(current - self.baseline).mean() / 255)
            if delta > self.options.end_max_delta:
                # Do not invent a terminal flag, negative reward or a new
                # state after losing visual evidence. All keys are released.
                self.flowrl_physics["ambiguous_frame"] = dict(
                    step=self.age, region_delta=delta
                )
                stopped = getattr(self.control.current, "stopped", None)
                if stopped is not None:
                    stopped.set()
                raise RuntimeError(
                    f"结束区域变化 {delta:.6f} 超过上限 {self.options.end_max_delta}，"
                    "可能有遮挡、闪屏或窗口变化。已停止采样，未记作终局或得分，请检查画面后重新校准"
                )
        td = self._observation(motion, elapsed)
        terminated = delta is not None and delta >= self.options.end_threshold
        truncated = bool(not terminated and self.limit and self.age >= self.limit)
        td["reward"] = torch.tensor([motion], device=self.device)
        td["terminated"] = torch.tensor([terminated], device=self.device)
        td["truncated"] = torch.tensor([truncated], device=self.device)
        td["done"] = td["terminated"] | td["truncated"]
        self.last_transition = dict(
            event,
            capture_ns=stamp,
            step_ms=step_ms,
            region_delta=delta,
            elapsed_s=elapsed,
            **self.timing,
        )
        return td

    def close(self, *, raise_if_closed=True):
        self.resources.close()
        super().close(raise_if_closed=raise_if_closed)
