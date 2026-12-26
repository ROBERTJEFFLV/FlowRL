"""Targeted input and visible frame-counter feedback for a paused X11 application."""

from __future__ import annotations

from contextlib import contextmanager
import re
import threading
import time
from functools import wraps

import numpy as np

from .window import Window, connection, region


def keys(text: str):
    if not text:
        return []
    names = [s.strip() for s in text.split("+")]
    allowed = r"[a-z0-9]|Left|Right|Up|Down|space|Return|backslash|period|comma|equal|minus|Pause|F(?:[1-9]|1[0-2])"
    if (
        len(set(names)) != len(names)
        or len(names) > 4
        or any(not re.fullmatch(allowed, n) for n in names)
    ):
        raise ValueError(
            f"无效按键 {text!r}。用方向键、小写字母、数字、Return、space、F1–F12、equal、minus 等。组合用 +"
        )
    return names


def mapping(options):
    if not options.actions or any(not name.strip() for name in options.actions):
        raise ValueError("请为每个动作命名")
    result = [keys(spec) for spec in options.actions.values()]
    required = [options.reset_key]
    if options.timing == "sync":
        required.append(options.step_key)
    if not all(required) or len(set(required)) != len(required):
        raise ValueError("请分别设置单帧键和复位键")
    for key in required:
        if len(keys(key)) != 1 or any(key in row for row in result):
            raise ValueError("步进和复位必须是不同的单键，不能放在动作中")
    return result


class Counter:
    """Calibrate fixed-pitch light decimal digits from a known starting value."""

    def __init__(self, rect, initial):
        self.rect, self.width = rect, len(str(initial))
        if (
            not rect
            or rect[2] % self.width
            or rect[2] < self.width
            or rect[2] * rect[3] > 65536
        ):
            raise ValueError("请选择计数器区域，宽度须为起始值位数的整数倍")
        self.digits = {}

    def glyphs(self, image):
        mask = region(image, self.rect).min(axis=2) > 180
        return [np.packbits(p).tobytes() for p in np.hsplit(mask, self.width)]

    def learn(self, image, number):
        for glyph, digit in zip(self.glyphs(image), str(number), strict=True):
            if (
                self.digits.setdefault(glyph, digit) != digit
                or list(self.digits.values()).count(digit) > 1
            ):
                raise ValueError(
                    f"计数器与 {number} 不符，请检查起始值、等宽字符区域、暂停及单帧键"
                )

    def read(self, image):
        try:
            return int("".join(self.digits[g] for g in self.glyphs(image)))
        except KeyError as exc:
            raise RuntimeError(
                "计数器数字未知，请检查遮挡、位数和窗口缩放并重新校准"
            ) from exc


class Permit:
    """Only an explicit selection and a live editor may drive one local client."""

    def __init__(self, target, owner):
        self.target, self.owner = target, owner
        self.deadline = time.monotonic() + 1
        self.stopped = threading.Event()
        self.counter = None
        self.signature = None
        self.held = set()
        self.paused = False
        self.realtime = False

    def check(self, target):
        if (
            self.stopped.is_set()
            or self.target != target
            or time.monotonic() >= self.deadline
        ):
            raise RuntimeError("控制已停止或编辑器连接中断，请重新启用目标窗口")


_active = None
_busy = threading.Lock()


def enable(target, owner):
    global _active
    stop()
    if _busy.locked():
        raise RuntimeError("控制尚未释放，请等待当前操作结束")
    if target:
        _active = Permit(target, owner)


def permit(target):
    if _active is None:
        raise RuntimeError("请先在窗口面板启用控制，载入图不会自动授权")
    _active.check(target)
    return _active


def stop():
    if _active is not None:
        _active.stopped.set()


def heartbeat(target, owner, pause=None):
    current = permit(target)
    if current.owner != owner:
        raise RuntimeError("已由另一个编辑器接管")
    current.deadline = time.monotonic() + 1
    if pause is not None:
        if pause and current.realtime:
            raise RuntimeError("实时窗口请使用停止，恢复时需重新复位")
        current.paused = pause
    return dict(
        held=sorted(current.held),
        paused=current.paused,
        busy=_busy.locked(),
        calibrated=current.counter is not None,
        realtime=current.realtime,
    )


@contextmanager
def controller(options, cancelled=None, *, setup=False):
    current = permit(options.target)
    if not _busy.acquire(blocking=False):
        raise RuntimeError("目标正由另一项操作使用")
    try:
        current.realtime = options.timing == "realtime"
        current.paused = False
        with connection() as d:
            yield Control(
                Window(d, options.target), options, current, cancelled, setup=setup
            )
    except (RuntimeError, InterruptedError):
        current.stopped.set()
        raise
    finally:
        current.paused = False
        _busy.release()


def revoke_on_error(operation):
    # A long-lived EnvBase owns the controller through an ExitStack. Its
    # normal close() cannot propagate an earlier observation failure.
    @wraps(operation)
    def guarded(self, *args, **kwargs):
        try:
            return operation(self, *args, **kwargs)
        except Exception:
            self.current.stopped.set()
            raise

    return guarded


class Control:
    def __init__(self, win, opts, current, cancelled, *, setup=False):
        self.win, self.opts, self.current, self.cancelled = (
            win,
            opts,
            current,
            cancelled,
        )
        self.actions = [] if setup else mapping(opts)
        self.signature = (opts.counter, opts.initial, opts.step_key, opts.reset_key)
        self.guard()
        self.image = win.capture()

    def guard(self):
        self.current.check(self.opts.target)
        if self.cancelled and self.cancelled():
            raise InterruptedError("控制已取消")
        if not self.win.focused():
            self.current.stopped.set()
            raise RuntimeError("目标失去焦点，已停止并释放按键")

    @contextmanager
    def hold(self, names):
        pressed = []
        try:
            for key in names:
                self.guard()
                pressed.append(key)
                self.current.held.add(key)
                self.win.key(key, True)
            yield
        finally:
            failed = []
            for key in reversed(pressed):
                try:
                    self.win.key(key, False)
                    self.current.held.discard(key)
                except Exception:
                    failed.append(key)
            if failed:
                raise RuntimeError(f"窗口已断开，无法确认释放 {failed}，已停止")

    def _advance(self, counter):
        before = counter.glyphs(self.image)
        start = time.monotonic()
        with self.hold([self.opts.step_key]):
            while time.monotonic() - start < 0.3:
                self.guard()
                frame = self.win.capture()
                if counter.glyphs(frame) != before:
                    self.image = frame
                    return
                self.current.stopped.wait(0.002)
        raise RuntimeError(
            "未收到可见单帧反馈，已释放。请检查计数区域、暂停状态和步进键"
        )

    def tap(self, shortcut):
        names = keys(shortcut)
        if not names:
            raise ValueError("请输入一个窗口快捷键")
        with self.hold(names):
            self._wait_ms(45)
        self._wait_ms(55)
        return dict(keys=names, released=not self.current.held)

    def _load(self):
        # The reset shortcut may redraw now or only on the next advance.
        with self.hold([self.opts.reset_key]):
            self.current.stopped.wait(0.025)
        self.guard()
        self.current.stopped.wait(0.04)
        self.image = self.win.capture()
        # Capture the result of one explicit advance after the shortcut, even
        # when reloading the same visible state. The expected value is checked.
        with self.hold([self.opts.step_key]):
            self.current.stopped.wait(0.032)
        self.guard()
        self.current.stopped.wait(0.045)
        self.image = self.win.capture()

    def calibrate(self):
        if self.opts.timing != "sync":
            raise ValueError("只在暂停的同步模式校准")
        self.current.counter = None
        initial = self.opts.initial
        counter = Counter(self.opts.counter, initial)
        self._load()
        counter.learn(self.image, initial)
        for n in range(initial + 1, initial + 11):
            self._advance(counter)
            counter.learn(self.image, n)
        if len(counter.digits) != 10:
            raise ValueError("计数器未识别出 10 个不同数字，请重新校准")
        self.current.counter, self.current.signature = counter, self.signature
        return self.reset()

    @property
    def counter(self):
        if self.current.counter is None or self.current.signature != self.signature:
            raise ValueError("请先校准计数器，改变时序设置后也需重新校准")
        return self.current.counter

    @revoke_on_error
    def reset(self):
        if self.opts.timing == "realtime":
            with self.hold([self.opts.reset_key]):
                self._wait_ms(25)
            self._wait_ms(self.opts.reset_delay_ms)
            self.image = self.win.capture()
            return dict(
                after=self._visible_number(),
                released=not self.current.held,
                captured_ns=self.win.captured_ns,
                verified=False,
            )
        counter = self.counter
        self._load()
        measured = counter.read(self.image)
        if measured != self.opts.initial:
            raise RuntimeError(
                f"复位后实测 {measured}，预期 {self.opts.initial}，检查快捷键和存档"
            )
        self.number = measured
        return dict(after=measured, released=not self.current.held)

    @revoke_on_error
    def step(self, index):
        if not 0 <= index < len(self.actions):
            raise ValueError("动作索引越界")
        if self.opts.timing == "realtime":
            return self._realtime(index)
        counter = self.counter
        self.guard()
        self.image = self.win.capture()
        before = counter.read(self.image)
        if before != getattr(self, "number", before):
            raise RuntimeError("等待期间画面帧数发生变化，请确认暂停状态")
        start = time.monotonic_ns()
        observed = []
        with self.hold(self.actions[index]):
            for n in range(before + 1, before + 1 + self.opts.frames_per_action):
                self._advance(counter)
                measured = counter.read(self.image)
                if measured != n:
                    raise RuntimeError(f"帧序不连续，预期 {n}，实测 {measured}，已停止")
                observed.append(measured)
        self.number = measured
        end = time.monotonic_ns()
        return dict(
            action=index,
            name=list(self.opts.actions)[index],
            keys=self.actions[index],
            released=not self.current.held,
            before=before,
            after=measured,
            observed=observed,
            sent_ns=start,
            release_ns=end,
            duration_ms=(end - start) / 1e6,
            next_capture_ns=self.win.captured_ns,
        )

    def _wait_ms(self, duration):
        # A wall-clock hold has no claim to emulator frame accuracy.
        deadline = time.monotonic() + duration / 1000
        while True:
            self.guard()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.current.stopped.wait(min(0.008, remaining))

    def _visible_number(self):
        if (
            self.current.counter is not None
            and self.current.signature == self.signature
        ):
            return self.counter.read(self.image)
        return None

    def _realtime(self, index):
        self.guard()
        previous = region(self.image, self.opts.crop)
        before = self._visible_number()
        stamp = self.win.captured_ns
        start = time.monotonic_ns()
        with self.hold(self.actions[index]):
            self._wait_ms(self.opts.hold_ms)
        end = time.monotonic_ns()
        self.guard()
        self.image = self.win.capture()
        after = self._visible_number()
        gap = after - before if before is not None else None
        if gap is not None and gap < 0:
            raise RuntimeError("计数器回退，实时采样已停止")
        elapsed = (self.win.captured_ns - stamp) / 1e9
        return dict(
            action=index,
            name=list(self.opts.actions)[index],
            keys=self.actions[index],
            released=not self.current.held,
            before=before,
            after=after,
            sent_ns=start,
            release_ns=end,
            duration_ms=(end - start) / 1e6,
            next_capture_ns=self.win.captured_ns,
            frames_advanced=gap,
            unsampled_frames=max(0, gap - 1) if gap is not None else None,
            duplicate_frame=(gap == 0) if gap is not None else None,
            estimated_unsampled=max(0, round(elapsed * self.opts.fps) - 1),
            identical_pixels=bool(
                np.array_equal(previous, region(self.image, self.opts.crop))
            ),
        )
