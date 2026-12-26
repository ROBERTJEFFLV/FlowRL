"""Gymnasium RGB support through the same TorchRL entry as vector tasks."""

import pytest

from flowrl import Config, run


def test_rgb_game_preview(tmp_path):
    cfg = Config(env_id="ALE/Breakout-v5", output=str(tmp_path))
    result = run(cfg, mode="preview")
    assert result["raw_actor_outputs"] == 4
    assert result["physics"]["actions"] == ["NOOP", "FIRE", "RIGHT", "LEFT"]
    assert result["bindings"]["image"]["shape"] == [1, 3, 210, 160]
    assert result["control_dt"] == pytest.approx(4 / 60)
    assert result["physics"]["repeat_action_probability"] == 0.25
    assert (tmp_path / result["run_dir"] / "first_frame.png").is_file()


def test_visual_features_and_raw_scores(tmp_path):
    import numpy as np
    from torch import nn
    import torch

    def features(frame, previous):
        return np.array([frame.mean() / 255, np.any(frame != previous)], np.float32)

    cfg = Config(
        env_id="ALE/Breakout-v5",
        output=str(tmp_path),
        eval_steps=25,
        include_target=False,
        max_steps=8,
        ale_frameskip=1,
        ale_sticky=0.0,
    )
    head = nn.Linear(2, 4)
    with torch.no_grad():
        head.weight.zero_()
        head.bias[:] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    report = run(
        cfg,
        mode="eval",
        actor_net=head,
        observation_fn=features,
        reward_fn=lambda ctx: ctx["reward"] + 2,
    )
    ev = report["evaluation"]
    assert ev["episodes"] == 3 and ev["frames"] == 25
    assert ev["mean_return"] == 16 and ev["best_score"] == 0
    assert ev["action_counts"] == [0, 25, 0, 0]
    assert ev["partial_score"] == 0
    assert report["sample"]["observation"][1] == 0.0
    assert report["sample"]["next_observation"][1] == 1.0
    assert report["physics"]["frameskip"] == 1
    assert report["actor_inputs"] == 2
    path = tmp_path / report["run_dir"]
    assert (path / "first_frame.png").is_file()
    assert len((path / "evaluation.csv").read_text().splitlines()) == 26


def test_invalid_transform(tmp_path):
    with pytest.raises(ValueError, match="observation_fn"):
        run(
            Config(env_id="ALE/Breakout-v5", output=str(tmp_path)),
            mode="preview",
            observation_fn=lambda frame, prev: float("nan"),
        )


def test_goal_uses_raw_reward_without_fabricating_done(tmp_path):
    from torch import nn
    import torch
    from flowrl.config import Config

    # CartPole earns 1 per step, independent of the custom learning objective.
    cfg = Config(
        env_id="CartPole-v1",
        output=str(tmp_path),
        dt=0.02,
        include_target=False,
        eval_steps=300,
        eval_one_episode=True,
        eval_score_goal=2.0,
    )
    head = nn.Linear(4, 2)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    report = run(
        cfg, mode="eval", actor_net=head, reward_fn=lambda ctx: -10 * ctx["env_reward"]
    )
    result = report["evaluation"]
    assert result["goal_step"] == 2
    assert result["frames"] < 300
    assert result["reward"] == -10
    assert result["goal_reached"]
    assert result["mean_score"] == result["frames"]
    assert result["terminated"] == 1 and result["truncated"] == 0
    assert result["partial_score"] is None
