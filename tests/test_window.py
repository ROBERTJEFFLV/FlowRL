"""Pixel contracts, visual feedback and focus-safe window controls."""

import numpy as np
import pytest

from adapters.window import WindowOptions, frames, process


def image():
    a = np.zeros((20, 32, 3), np.uint8)
    a[3:11, 4:20, 0] = 255
    return a


def test_image_pipeline_and_preview_are_identical():
    options = WindowOptions(crop=(4, 3, 16, 8), width=12, height=10)
    stages = dict(frames(image(), options))
    assert list(stages) == [
        "Window",
        "Crop",
        "Resize",
        "Grayscale",
        "Normalize",
        "Tensor",
    ]
    assert stages["Crop"].shape == (8, 16, 3)
    assert stages["Resize"].shape == (10, 12, 3)
    assert stages["Grayscale"].shape == (10, 12, 1)
    assert stages["Tensor"].shape == (1, 10, 12)
    assert stages["Tensor"].dtype == np.float32
    np.testing.assert_allclose(stages["Tensor"], 76 / 255)
    np.testing.assert_array_equal(process(image(), options), stages["Tensor"])
    rgb = process(image(), options.model_copy(update={"gray": False, "divisor": 1.0}))
    assert rgb.shape == (3, 10, 12)
    assert (rgb[0] == 255).all() and (rgb[1:] == 0).all()


def test_image_contract_and_outside_crop():
    with pytest.raises(ValueError, match="uint8"):
        process(image().astype(float), WindowOptions())
    with pytest.raises(ValueError, match="区域"):
        process(image(), WindowOptions(crop=(30, 0, 15, 11)))
    for kw in ({"width": 0}, {"divisor": 0}, {"height": 999999}, {"width": "84"}):
        with pytest.raises(ValueError):
            WindowOptions(**kw)


def test_inspector_reports_real_values():
    from codefy.editor_api import inspect_frame

    result = inspect_frame(image(), WindowOptions(crop=(4, 3, 16, 8)), "Tensor", 50, 41)
    assert result["pixel"][0] == pytest.approx(76 / 255)
    assert result["shapes"]["Tensor"]["shape"] == [1, 84, 84]
    assert result["shapes"]["Window"]["shape"] == [20, 32, 3]


def test_actions_and_shortcuts():
    from adapters.controls import keys

    assert keys("") == []
    assert keys("Up+f") == ["Up", "f"]
    assert keys("equal") == ["equal"]
    assert keys("minus") == ["minus"]
    for bad in (
        "Up+Up",
        "Alt+Tab",
        "f++x",
        "BadKey",
        "a+b+c+d+e",
        "Alt+equal",
        "minus+minus",
    ):
        with pytest.raises(ValueError):
            keys(bad)


def test_counter_measures_skips_not_wall_time():
    from adapters.controls import Counter

    def render(n):
        return np.hstack(
            [
                np.repeat(
                    (np.array(list(f"{int(i):04b}"), np.uint8) * 255).reshape(2, 2, 1),
                    3,
                    -1,
                )
                for i in str(n)
            ]
        )

    counter = Counter((0, 0, 6, 2), 128)
    for n in range(128, 139):
        counter.learn(render(n), n)
    assert counter.read(render(142)) == 142
    with pytest.raises(ValueError):
        counter.learn(render(124), 123)


def test_lease_loss_cancels_before_next_press(monkeypatch):
    from adapters.controls import Permit

    t = [4.0]
    monkeypatch.setattr("time.monotonic", lambda: t[0])
    permit = Permit("abc", "owner")
    permit.check("abc")
    with pytest.raises(RuntimeError):
        permit.check("different")
    t[0] += 4
    with pytest.raises(RuntimeError):
        permit.check("abc")


def test_browser_lost_during_pulse(monkeypatch):
    import asyncio
    from adapters import controls
    from codefy.editor_api import supervise
    from fastapi import WebSocketDisconnect

    class Offline:
        async def receive_text(self):
            raise WebSocketDisconnect(1001)

    permit = controls.Permit("x", "editor")
    monkeypatch.setattr(controls, "_active", permit)
    with pytest.raises(WebSocketDisconnect):
        asyncio.run(supervise(Offline(), permit))
    assert permit.stopped.is_set()


def test_on_step_failure_permission_is_revoked(monkeypatch):
    from adapters.controls import Control, Permit
    from types import SimpleNamespace

    permit = Permit("win", "editor")
    c = Control(
        SimpleNamespace(capture=lambda: image(), focused=lambda: True),
        WindowOptions(target="win", step_key="period", reset_key="p"),
        permit,
        None,
    )
    permit.counter, permit.signature = object(), c.signature

    def unavailable():
        raise RuntimeError("no feedback")

    monkeypatch.setattr(c.win, "capture", unavailable)
    with pytest.raises(RuntimeError, match="feedback"):
        c.step(0)
    assert permit.stopped.is_set()


def test_realtime_uses_capture_time_and_marks_unknown_frames():
    import time
    from adapters.controls import Control, Permit

    class Display:
        capture_ms = 0.1

        def capture(self):
            self.captured_ns = time.monotonic_ns()
            return image()

        def focused(self):
            return True

        def key(self, name, down):
            pass

    permit = Permit("test", "editor")
    opts = WindowOptions(
        target="test", timing="realtime", reset_key="p", hold_ms=8, reset_delay_ms=5
    )
    controller = Control(Display(), opts, permit, None)
    controller.reset()
    t0 = controller.win.captured_ns
    time.sleep(0.007)
    result = controller.step(0)
    assert result["duration_ms"] >= 8
    assert result["next_capture_ns"] - t0 > 14_000_000
    assert result["unsampled_frames"] is None
    assert result["identical_pixels"] and result["released"]


def test_manual_setup_before_calibration_cannot_leak_keys():
    from adapters.controls import Control, Permit

    seen = []

    class Target:
        def capture(self):
            return image()

        def focused(self):
            return True

        def key(self, k, pressed):
            seen.append((k, pressed))

    permit = Permit("win", "page")
    c = Control(Target(), WindowOptions(target="win"), permit, None, setup=True)
    c.tap("Return+backslash")
    assert seen == [
        ("Return", True),
        ("backslash", True),
        ("backslash", False),
        ("Return", False),
    ]
    assert not permit.held
    with pytest.raises(ValueError):
        c.tap("Alt+Tab")
    assert len(seen) == 4
