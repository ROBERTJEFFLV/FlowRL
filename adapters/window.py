"""An external X11 client window. Never captures the root desktop or uses global input."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator
from Xlib import X, display, error

Rect = tuple[int, int, int, int]


class WindowOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    target: str = ""
    crop: Rect | None = None
    measure: Rect | None = None
    end_region: Rect | None = None
    end_threshold: float = Field(default=0.05, gt=0, le=1)
    end_max_delta: float = Field(default=0.5, gt=0, le=1)
    width: int = Field(default=84, ge=8, le=1024)
    height: int = Field(default=84, ge=8, le=1024)
    gray: bool = True
    divisor: float = Field(default=255, gt=0, le=65535)
    actions: dict[str, str] = Field(default_factory=lambda: {"NOOP": ""}, max_length=64)
    frames_per_action: int = Field(default=1, ge=1, le=120)
    timing: Literal["sync", "realtime"] = "sync"
    hold_ms: float = Field(default=50, ge=1, le=2000)
    reset_delay_ms: float = Field(default=150, ge=1, le=5000)
    fps: float = Field(default=60, gt=0, le=1000)
    step_key: str = ""
    reset_key: str = ""
    counter: Rect | None = None
    initial: int = Field(default=0, ge=0, le=999999999)

    @model_validator(mode="after")
    def check_end_bounds(self, info: ValidationInfo):
        # Older saved graphs recorded only the lower threshold. Preserve their
        # exact replay contract, including when loading from an old checkpoint.
        if (
            info.mode == "json"
            and self.end_region is not None
            and "end_max_delta" not in self.model_fields_set
        ):
            self.end_max_delta = 1.0
        if self.end_region and self.end_threshold > self.end_max_delta:
            raise ValueError("结束阈值不能高于变化上限，请重新校准结束区域")
        return self


def region(image: np.ndarray, rect: Rect | None):
    if rect is None:
        return image
    x, y, w, h = rect
    if (
        min(x, y) < 0
        or min(w, h) < 1
        or x + w > image.shape[1]
        or y + h > image.shape[0]
    ):
        raise ValueError(
            f"区域 {rect} 越界，请按窗口尺寸 {image.shape[1]}×{image.shape[0]} 重选"
        )
    return image[y : y + h, x : x + w]


def frames(rgb, options):
    """Yield the actual stages. Training consumes only the last one."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("需要 HWC RGB uint8 窗口画面")
    yield "Window", rgb
    pixels = region(rgb, options.crop)
    yield "Crop", pixels
    resized = Image.fromarray(pixels).resize(
        (options.width, options.height), Image.Resampling.BILINEAR
    )
    pixels = np.asarray(resized)
    yield "Resize", pixels
    if options.gray:
        pixels = np.asarray(resized.convert("L"))[:, :, None]
    yield "Grayscale", pixels
    values = pixels.astype(np.float32) / options.divisor
    if not np.isfinite(values).all():
        raise ValueError("归一化结果非有限，请检查除数")
    yield "Normalize", values
    yield "Tensor", values.transpose(2, 0, 1).copy()


def process(image, options):
    for _, tensor in frames(image, options):
        pass
    return tensor


@contextmanager
def connection():
    # Local displays only. DISPLAY is selected at process startup, never supplied by a graph.
    if not os.environ.get("DISPLAY", "").startswith((":", "unix:")):
        raise RuntimeError(
            "没有本机 X11 显示器，请在 Xorg 或独立 Xvfb 启动，Wayland 原生窗口不可见"
        )
    try:
        d = display.Display()
        try:
            yield d
        finally:
            d.close()
    except (
        error.XError,
        error.DisplayError,
        OSError,
        error.ConnectionClosedError,
    ) as exc:
        raise RuntimeError(
            "窗口或 X11 连接已断开，请检查显示器与权限，重新选择窗口"
        ) from exc


def identity(win):
    pid_prop = win.get_full_property(
        win.display.get_atom("_NET_WM_PID"), X.AnyPropertyType
    )
    if pid_prop is None or not len(pid_prop.value):
        return ""
    pid = int(pid_prop.value[0])
    proc = Path("/proc") / str(pid)
    if not proc.is_dir() or proc.stat().st_uid != os.getuid():
        return ""
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] == "Z":
        return ""
    return f"{win.id:x}/{pid}/{fields[19]}"


def clients(d):
    root = d.screen().root
    ids = root.get_full_property(d.intern_atom("_NET_CLIENT_LIST"), X.AnyPropertyType)
    windows = (
        [d.create_resource_object("window", int(i)) for i in ids.value]
        if ids
        else root.query_tree().children
    )
    for win in windows:
        try:
            if win.get_attributes().map_state != X.IsViewable:
                continue
            key = identity(win)
            geo = win.get_geometry()
            if key and min(geo.width, geo.height) >= 16:
                name = win.get_full_property(
                    d.intern_atom("_NET_WM_NAME"), X.AnyPropertyType
                )
                title = (
                    name.value.decode("utf-8", "replace") if name else win.get_wm_name()
                )
                yield (
                    key,
                    win,
                    f"{title or win.id} · {geo.width}×{geo.height} · PID {key.split('/')[1]}",
                )
        except (error.XError, OSError, UnicodeError):
            continue


def windows():
    with connection() as d:
        return {key: title for key, _, title in clients(d)}


class Window:
    def __init__(self, d, target):
        self.d, self.target = d, target
        self.win = next((w for key, w, _ in clients(d) if key == target), None)
        if self.win is None:
            raise RuntimeError("目标窗口已关闭、隐藏或更换，请刷新并重新选择")
        self.geo = self.win.get_geometry()
        if self.geo.width * self.geo.height > 4096 * 2160:
            raise ValueError("窗口过大，请缩小至 4K 以内")

    def focused(self):
        focused = self.d.get_input_focus().focus
        while getattr(focused, "id", None):
            if focused.id == self.win.id:
                return True
            focused = focused.query_tree().parent
        return False

    def capture(self):
        g = self.win.get_geometry()
        if (
            identity(self.win) != self.target
            or (g.width, g.height) != (self.geo.width, self.geo.height)
            or self.win.get_attributes().map_state != X.IsViewable
        ):
            raise RuntimeError("目标窗口已关闭、隐藏或尺寸改变，请重新选择捕获区域")
        start = time.monotonic_ns()
        raw = self.win.get_image(0, 0, g.width, g.height, X.ZPixmap, 0xFFFFFFFF)
        self.captured_ns = time.monotonic_ns()
        self.capture_ms = (self.captured_ns - start) / 1e6
        if raw.depth not in (24, 32) or len(raw.data) != g.width * g.height * 4:
            raise ValueError("需要本机 24/32 位 TrueColor X11 窗口")
        bgrx = np.frombuffer(raw.data, np.uint8).reshape(g.height, g.width, 4)
        return bgrx[..., 2::-1].copy()

    def key(self, symbol: str, down: bool):
        from Xlib import XK, protocol

        code = self.d.keysym_to_keycode(XK.string_to_keysym(symbol))
        if not code:
            raise ValueError(f"当前键盘不支持 {symbol}")
        # Never redirect an event to the desktop, even if focus changes between
        # checking it and sending. A release may still go to the original client.
        if identity(self.win) != self.target or (down and not self.focused()):
            raise RuntimeError("窗口已更换或失去焦点，停止发送")
        event = protocol.event.KeyPress if down else protocol.event.KeyRelease
        self.win.send_event(
            event(
                time=X.CurrentTime,
                root=self.d.screen().root,
                window=self.win,
                child=X.NONE,
                root_x=0,
                root_y=0,
                event_x=0,
                event_y=0,
                state=0,
                same_screen=1,
                detail=code,
            ),
            propagate=False,
            event_mask=X.NoEventMask,
        )
        self.d.sync()
