"""The run report distinguishes MuJoCo dynamics, active rendering and learning."""

import os
from pathlib import Path

import pytest

from flowrl import Config, run


@pytest.mark.parametrize("task", ["CartPole-v1", "InvertedPendulum-v5"])
def test_physics_identity_without_rendering(tmp_path, task):
    report = run(Config(env_id=task, output=str(tmp_path)), mode="preview")
    physics = report["physics"]
    assert physics["device"] == "cpu"
    assert physics.get("render") is None
    if task == "CartPole-v1":
        assert "mujoco" not in physics
    else:
        info = physics["mujoco"]
        assert (info["nq"], info["nv"], info["nu"]) == (2, 2, 1)
        assert info["ctrlrange"] == [[-3, 3]]
        assert info["timestep"] * info["frame_skip"] == report["control_dt"] == 0.04


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") != "egl", reason="requires EGL")
@pytest.mark.parametrize("count", [1, 2])
def test_egl_identity_after_real_frame(tmp_path, count):
    report = run(
        Config(
            env_id="FlowRL-CameraPendulum-v0",
            obs_key="cart",
            image_key="camera",
            critic_key="full_state",
            num_envs=count,
            output=str(tmp_path),
        ),
        mode="preview",
    )
    assert report["physics"]["device"] == "cpu"
    renderer = report["physics"]["render"]
    assert renderer["backend"] == "egl"
    assert all(renderer[k] for k in ("vendor", "renderer", "version"))
    assert (Path(report["run_dir"]) / report["first_frame"]).is_file()
