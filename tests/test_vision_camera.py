"""A current OpenGL context belongs to one renderer, even for two Gym tasks."""

import os

import numpy as np
import pytest

from flowrl.vision import make_camera


def test_camera_rejects_an_empty_render(monkeypatch):
    env = make_camera()
    try:
        monkeypatch.setattr(env.env, "render", lambda: np.zeros((64, 64, 3), np.uint8))
        with pytest.raises(RuntimeError, match="CameraPendulum"):
            env.reset(seed=7)
    finally:
        env.close()


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") != "egl", reason="requires EGL")
def test_camera_recovers_its_context_after_another_environment_closes():
    a = make_camera()
    try:
        before = a.reset(seed=7)[0]["camera"]
        assert before.max() > 0
        with make_camera() as b:
            assert b.reset(seed=19)[0]["camera"].max() > 0
        after = a.reset(seed=7)[0]["camera"]
        np.testing.assert_array_equal(after, before)
    finally:
        a.close()


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") != "egl", reason="requires EGL")
def test_disposing_stale_camera_does_not_destroy_live_framebuffer():
    import gc

    with make_camera() as old:
        old.reset(seed=4)
    with make_camera() as live:
        before = live.reset(seed=7)[0]["camera"]
        del old
        gc.collect()
        after = live.reset(seed=7)[0]["camera"]
        np.testing.assert_array_equal(after, before)
