"""Same-shape input changes, time-local reward replay and UDP expiry."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from flowrl import Config, run, signals
from flowrl.canvas import Graph
from flowrl.checkpoint import observation_signature, offline_inputs
from flowrl.rewards import WeightedReward
from flowrl.rollout import Sampler, make_env
from test_canvas import simple


class Camera(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 4, 3), np.uint8)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.frame = np.zeros(self.observation_space.shape, np.uint8)
        self.frame[0, 0] = [3, 1, 0]
        return self.frame, {}

    def step(self, action):
        return self.frame, float(action), False, False, {}


def test_strict_observation_and_offline_replay(tmp_path, monkeypatch):
    cfg = Config(env_id="Camera-v0", steps=4, updates=1, dt=0.1,
                 eval_steps=2, output=str(tmp_path))
    g, *_ = simple()
    monkeypatch.setattr(gym, "make", lambda *a, **kw: Camera())

    def original(now, previous):
        return now[0, 0, :2]

    def swapped(now, previous):
        return now[0, 0, :2][::-1]

    result = run(cfg, graph=g, observation_fn=original)
    assert result["sample"]["observation"] == [3.0, 1.0]
    resume = replace(cfg, checkpoint=result["checkpoint"])
    for mode in ("train", "eval"):
        with pytest.raises(ValueError, match="observation_fn"):
            run(resume, mode=mode, graph=g, observation_fn=swapped)
    assert run(resume, mode="eval", graph=g, observation_fn=original)["restored_update"] == 1

    fixed = str(Path(result["run_dir"]) / "batch.pt")
    replay = Graph(g.root, g.end, fixed, forward=True)
    monkeypatch.setattr(gym, "make", lambda *a, **kw: pytest.fail("opened environment"))
    for change in (swapped, None):
        with pytest.raises(ValueError, match="observation_fn"):
            run(cfg, graph=replay, observation_fn=change)
    replayed = run(cfg, graph=replay, observation_fn=original)
    assert replayed["history"][0]["loss"] == result["history"][0]["loss"]


def test_signature_binds_captured_constants_and_declared_version():
    order = np.array([0, 1])

    def transform(now, previous):
        return now[0, 0, order]

    before = observation_signature(transform)
    order[:] = [1, 0]
    assert observation_signature(transform) != before
    order[:] = [0, 1]
    assert observation_signature(transform) == before
    transform.flowrl_version = "sensor-calibration-v2"
    assert observation_signature(transform) != before


@pytest.mark.parametrize("weighted", [False, True])
def test_offline_rewards_preserve_environment_reductions(tmp_path, weighted):
    cfg = Config(env_id="CartPole-v1", num_envs=2, steps=2, updates=1,
                 eval_steps=0, output=str(tmp_path))
    g, *_ = simple()
    result = run(cfg, graph=g)
    original = Path(result["run_dir"]) / "batch.pt"
    fixed = torch.load(original, weights_only=True)
    fixed["data"]["env_reward"] = torch.tensor([[[1.0], [3.0]], [[5.0], [11.0]]])
    file = tmp_path / "batch.pt"
    torch.save(fixed, file)
    calls = []

    def centered(ctx):
        assert not torch.is_grad_enabled()
        r = ctx["env_reward"]
        calls.append(r.flatten().tolist())
        return r - r.mean(dim=0, keepdim=True)

    reward = WeightedReward(base_weight=0, formula=centered) if weighted else centered
    _, td = offline_inputs(cfg, Graph(g.root, g.end, str(file)), reward)
    assert calls == [[1.0, 5.0], [3.0, 11.0]]
    expected = torch.tensor([[[-2.0], [-4.0]], [[2.0], [4.0]]])
    torch.testing.assert_close(td["next", "reward"], expected)
    torch.testing.assert_close(td["return_so_far"], expected.cumsum(1))
    if weighted:
        torch.testing.assert_close(td["reward_terms", "formula"][..., 2:], expected)
    assert td["env_id"].squeeze(-1).tolist() == [[0, 0], [1, 1]]
    assert td["behavior_version"].eq(0).all()
    _, other = offline_inputs(replace(cfg, index=1), Graph(g.root, g.end, str(file)), None)
    torch.testing.assert_close(other["actual"], td["next", "observation"][..., 1:2])


@pytest.mark.parametrize("during", ["pause", "inference"])
def test_stale_udp_cannot_drive_a_step(monkeypatch, during):
    clock = [1_000_000_000]
    monkeypatch.setattr(signals, "time", SimpleNamespace(monotonic_ns=lambda: clock[0]))
    calls = []

    class Source:
        seq = 0

        def get(self, t):
            self.seq += 1
            self.info = dict(seq=self.seq, sent_ns=clock[0], received_ns=clock[0])
            return torch.full_like(t, self.seq)

    class Policy:
        graph = SimpleNamespace(width=1)
        prediction = None
        real_steps = 0

        def decide(self, td, evaluation):
            calls.append(td["goal"].item())
            if during == "inference" and len(calls) == 3:
                clock[0] += 5_000_000_000
            td["action"] = torch.zeros(1, dtype=torch.long)
            td["memory_out"] = td["memory"]

        def bootstrap(self, td, obs, critic, image, goal):
            return goal

    cfg = Config(env_id="CartPole-v1", source="udp", timeout=2.0)
    env, src, policy = make_env(cfg), Source(), Policy()
    try:
        sampler = Sampler(env, cfg, src)
        rows = sampler.collect(policy, 2)
        assert rows["next", "goal"][0, 0].item() == rows["goal"][0, 1].item() == 2
        assert rows["next", "state_value"][0, 1].item() == sampler.goal.item() == 3
        if during == "pause":
            clock[0] += 5_000_000_000
        with pytest.raises(TimeoutError, match="policy" if during == "pause" else "action"):
            sampler.collect(policy, 1)
        assert calls == ([1, 2] if during == "pause" else [1, 2, 3])
        assert src.seq == 3 and policy.real_steps == 2 and sampler.age.item() == 2
    finally:
        env.close()
