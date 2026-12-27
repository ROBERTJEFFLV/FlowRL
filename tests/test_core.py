"""End-to-end tests exercise the real simulators and the installed TorchRL."""

import copy
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn
from torchrl.envs import GymEnv, SerialEnv
from torchrl.modules import TanhNormal

from flowrl import Config, run
from flowrl.models import Learner, PolicyHead, unique_trainable
from flowrl.rollout import Sampler, make_env, scores
from flowrl.signals import TargetSource


@contextmanager
def experiment(cfg, env=None, **kwargs):
    torch.manual_seed(37)
    cfg.validate()
    if env is None:
        env = make_env(cfg)
    try:
        with TargetSource(cfg) as source:
            s = Sampler(env, cfg, source)
            model = Learner(cfg, s.actor_dim, s.critic_dim, env.action_spec, **kwargs)
            yield s, model
    finally:
        env.close()


def test_reward_timing_and_constant():
    cfg = Config(weight=0.5)
    zero = torch.zeros((1, 1))

    def score(c, callback=None):
        return scores(c, zero, zero, zero + 5, zero + 2, zero + 1, callback)

    assert score(cfg)[1].item() == -4.5
    assert score(cfg)[2].item() == -3.5
    assert score(replace(cfg, weight=0))[2].item() == 1
    assert score(replace(cfg, reward_mode="metric"))[2].item() == 1
    assert score(replace(cfg, reward_mode="replace"))[2].item() == -4.5
    with pytest.raises(ValueError, match="reward_fn"):
        score(cfg, lambda c: torch.tensor(1.0))
    x = torch.tensor(2.0, requires_grad=True)
    for const in (0.0, score(cfg)[1].mean()):
        assert torch.autograd.grad(x**2 + const, x)[0].item() == 4


@pytest.mark.parametrize("op, expected", [
    ("next", 2), ("delta", -3), ("abs_delta", 3), ("square_error", 4)
])
def test_weighted_feature_only_reads_the_selected_inputs(op, expected):
    from flowrl.rewards import WeightedReward

    ctx = dict(observation=torch.tensor([[5.]]), next_observation=torch.tensor([[2.]]),
               reward=torch.ones(1, 1), terminated=torch.zeros(1, 1, dtype=torch.bool))
    if op == "square_error":
        ctx["target"] = torch.tensor([[4.]])
    terms = {}
    result = WeightedReward(operation=op, feature_weight=2)(ctx, terms=terms)
    assert terms[f"{op}[0]"].tolist() == [[expected, 2, 2 * expected]]
    assert result.item() == 1 + 2 * expected


def test_real_partial_reset_and_bootstrap(tmp_path):
    file = tmp_path / "step.csv"
    file.write_text("time_s,target\n0,0\n0.05,2\n0.10,4\n0.15,8\n")
    cfg = Config(
        num_envs=2,
        env_id="Pendulum-v1",
        model="gru",
        steps=4,
        epochs=1,
        csv_path=str(file),
        source="csv",
        weight=0.5,
    )
    env = SerialEnv(
        2, [lambda n=n: GymEnv("Pendulum-v1", max_episode_steps=n) for n in (2, 6)]
    )
    with experiment(cfg, env) as (s, m):
        batch = s.collect(m, 4)
        assert batch["is_init"].squeeze(-1).tolist() == [
            [True, False, True, False],
            [True, False, False, False],
        ]
        assert batch["goal"].squeeze(-1).tolist() == [[0, 2, 0, 2], [0, 2, 4, 8]]
        torch.testing.assert_close(batch["time_s"], batch["step_id"].double() * s.dt)
        more = s.collect(m, 2)
        torch.testing.assert_close(more["time_s"], more["step_id"].double() * s.dt)
        assert more["step_id"][:, 0, 0].tolist() == [0, 4]
        assert batch["next", "goal"][0, 1].item() == 4
        assert batch["next", "truncated"][0, 1]
        assert not batch["next", "terminated"].any()
        assert not batch["memory"][0, 2].any()
        assert batch["memory"][1, 2].abs().sum() > 0
        terminal = batch["next", "observation"][0, 1]
        assert not torch.allclose(terminal, batch["observation"][0, 2])
        torch.testing.assert_close(
            batch["next", "observation"][1, 1], batch["observation"][1, 2]
        )
        torch.testing.assert_close(
            batch["tracking"],
            -0.5 * (batch["next", "observation"][..., :1] - batch["goal"]) ** 2,
        )
        tail = m.value.module(torch.cat([terminal, torch.tensor([4.0])]))
        torch.testing.assert_close(
            batch["value_target"][0, 1],
            batch["next", "reward"][0, 1] + cfg.gamma * tail,
        )
        assert m.update(batch)["ratio_error"] < 1e-4


def test_gru_replay_image_and_reset():
    torch.manual_seed(3)
    cfg = Config(model="gru", hidden=8)
    head = PolicyHead(cfg, 3, 2, False, channels=3)
    feat = torch.ones(2, 5, 3)
    feat[1, 0] *= -1
    img = torch.full((2, 5, 3, 12, 12), 120, dtype=torch.uint8)
    reset = torch.zeros(2, 5, 1, dtype=torch.bool)
    reset[:, 3] = True
    memory = torch.zeros(2, 5, 8)
    loc, _, h = head(feat, memory, reset, img)
    assert not torch.allclose(h[0, 2], h[1, 2])
    torch.testing.assert_close(h[0, 3:], h[1, 3:])
    carry = memory[:, 0]
    for i in range(5):
        mu, _, carry = head(feat[:, i], carry, reset[:, i], img[:, i])
        torch.testing.assert_close(carry, h[:, i])
        torch.testing.assert_close(mu, loc[:, i])
    loc.square().mean().backward()
    assert head.encoder[0].weight.grad.abs().sum() > 0
    assert head.cell.weight_hh.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "name,dist,dim",
    [("CartPole-v1", "Categorical", 2), ("HalfCheetah-v5", "TanhNormal", 12)],
)
def test_spaces(tmp_path, name, dist, dim):
    cfg = Config(
        env_id=name,
        steps=12,
        epochs=2,
        updates=1,
        eval_steps=3,
        output=str(tmp_path),
        aux_weight=0.1,
    )
    result = run(cfg)
    assert result["distribution"] == dist and result["raw_actor_outputs"] == dim
    assert result["history"][0]["ratio_error"] < 2e-4
    assert result["history"][0]["aux_loss"] > 0


def test_mujoco_control_changes_physics_only_if_action_changes():
    import gymnasium as gym

    env = gym.make("InvertedPendulum-v5")
    try:

        def trial(target, act):
            x, _ = env.reset(seed=7)
            obs = torch.cat([torch.as_tensor(x), torch.tensor([target])])
            return obs, torch.as_tensor(env.step([act])[0])

        original, y = trial(0.0, 0.0)
        changed, z = trial(2.0, 0.0)
        assert not torch.equal(original, changed)
        torch.testing.assert_close(y, z)
        assert not torch.allclose(y, trial(0.0, 1.0)[1])
    finally:
        env.close()


def test_ppo_vs_direct_objective():
    # Compare with the elementary clipped surrogate and smooth-L1 baseline.
    cfg = Config(hidden=16, steps=48, epochs=1, grad_clip=1.0)
    with experiment(cfg) as (s, m):
        batch = s.collect(m, cfg.steps)
        assert batch["next", "terminated"].any()
        assert (batch["next", "state_value"][batch["next", "terminated"]] == 0).all()
        a = copy.deepcopy(m.head.net)
        v = copy.deepcopy(m.value.module.net)
        params = list(a.parameters()) + list(v.parameters())
        opt = torch.optim.Adam(params, lr=cfg.lr)
        x = batch["features"]
        mu, raw = a(x).chunk(2, -1)
        pi = TanhNormal(
            mu, nn.functional.softplus(raw) + 1e-4, low=-3.0, high=3.0, event_dims=1
        )
        lp = pi.log_prob(batch["action"])
        adv = batch["advantage"]
        adv = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-6)
        ratio = (lp - batch["action_log_prob"]).exp().unsqueeze(-1)
        objective = -torch.minimum(
            adv * ratio, adv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
        ).mean()
        pred = v(batch["critic_features"])
        critic = cfg.value_coef * nn.functional.smooth_l1_loss(
            pred, batch["value_target"]
        )
        (objective + critic).backward()
        nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        stats = m.update(batch)
        errors = dict(
            logp=(lp - batch["action_log_prob"]).abs().max().item(),
            value=(pred - batch["state_value"]).abs().max().item(),
            objective=abs(objective.item() - stats["loss_objective"]),
            critic=abs(critic.item() - stats["loss_critic"]),
            grad=max(
                (p.grad - q.grad).abs().max().item()
                for p, q in zip(params, m.params, strict=True)
            ),
            updated=max(
                (p - q).abs().max().item()
                for p, q in zip(params, m.params, strict=True)
            ),
        )
        print("PPO float32 absolute differences", errors)
        assert max(errors.values()) < 1e-5


def test_freezing_sharing_and_custom_loss():
    cfg = Config(freeze_actor=True, aux_weight=0.1, epochs=2)
    with experiment(cfg) as (s, m):
        batch = s.collect(m, 12)
        orig = [p.clone() for p in m.actor.parameters()]
        before = m.aux[0].weight.clone()
        stats = m.update(
            batch, lambda c: c["critic"](c["batch"]["critic_features"]).square().mean()
        )
        assert stats["custom_loss"] > 0
        assert all(torch.equal(x, y) for x, y in zip(orig, m.actor.parameters()))
        assert not torch.equal(before, m.aux[0].weight)
        assert len(unique_trainable(m.value, m.value)) == len(
            list(m.value.parameters())
        )
        x = batch["features"].detach().requires_grad_()
        assert torch.autograd.grad(m.head.net(x).sum(), x)[0].abs().sum() > 0
    with experiment(Config()) as (s, m):
        batch = s.collect(m, 8)
        with pytest.raises(ValueError, match="differentiable"):
            m.update(batch, lambda c: c["batch"]["actual"].mean())
        with pytest.raises(ValueError, match="no path"):
            m.update(batch, lambda c: torch.tensor(1.0, requires_grad=True))


def test_no_critic_leakage():
    with experiment(Config()) as (s, m):
        data = s.collect(m, 6)
        m1 = m.actor.get_dist(data.clone()).loc
        data["critic_features"].add_(100)
        data["actual"].mul_(0)
        m2 = m.actor.get_dist(data.select(*m.inputs)).loc
        torch.testing.assert_close(m1, m2)


def test_checkpoint_cancellation_and_diagnostics(tmp_path):
    cfg = Config(steps=12, updates=1, epochs=1, eval_steps=4, output=str(tmp_path))
    with pytest.raises(InterruptedError):
        run(cfg, cancelled=lambda: True)
    assert (
        json.loads(next(tmp_path.glob("*/report.json")).read_text())["status"]
        == "cancelled"
    )
    seen = []
    first = run(cfg, progress=seen.append)
    second = run(cfg)
    assert len(seen) == 1 and seen[0]["update"] == 1

    def state(item):
        return torch.load(item["checkpoint"], weights_only=True)["actor"]

    for k, p in state(first).items():
        assert torch.equal(p, state(second)[k])
    assert Path(first["checkpoint"]).is_file()
    new = replace(cfg, checkpoint=first["checkpoint"])
    assert run(new, "eval")["evaluation"] == first["evaluation"]
    assert run(new)["history"][0]["update"] == 2
    with pytest.raises(ValueError, match="mismatch"):
        run(replace(new, model="gru"), "eval")


def test_classic_resume_checks_state_before_writes_and_allows_new_lr(tmp_path, monkeypatch):
    cfg = Config(steps=8, updates=1, epochs=1, eval_steps=0, output=str(tmp_path))
    source = run(cfg)["checkpoint"]
    result = run(replace(cfg, checkpoint=source, lr=cfg.lr / 2))
    current = torch.load(result["checkpoint"], weights_only=True)
    assert current["optimizer"]["param_groups"][0]["lr"] == cfg.lr / 2

    def no_load(*args):
        pytest.fail("writing model before checkpoint validation")

    monkeypatch.setattr(torch.nn.Module, "load_state_dict", no_load)
    path = tmp_path / "incompatible.pt"
    for field, reason in [("actor", "非有限"), ("optimizer", "顺序"), ("torch_rng", "RNG")]:
        damaged = torch.load(source, weights_only=True)
        if field == "actor":
            next(iter(damaged[field].values())).fill_(float("nan"))
        elif field == "optimizer":
            damaged[field]["param_groups"][0]["params"].reverse()
        else:
            damaged[field] = torch.zeros(3, dtype=torch.uint8)
        torch.save(damaged, path)
        with pytest.raises(ValueError, match=reason):
            run(replace(cfg, checkpoint=str(path)))
