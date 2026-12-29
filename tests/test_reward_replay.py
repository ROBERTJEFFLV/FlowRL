"""CPU-only fixed batches from a deterministic, two-lane TensorDict fixture."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from test_env_data_sampler import _Policy, _VectorEnv
from torchrl.modules import TanhNormal

from flowrl import Config
from flowrl.canvas import CanvasLearner, gae
from flowrl.checkpoint import offline_inputs
from flowrl.models import normal_params
from flowrl.rewards import WeightedReward
from flowrl.rollout import Sampler
from flowrl.signals import TargetSource

BEFORE = "state/sensor/clearance"
AFTER = "next/sensor/clearance"
TERMS = [
    {"name": "clearance", "source": AFTER, "op": "tanh", "offset": 2, "scale": 2, "weight": -0.5},
    {"name": "rise", "source": AFTER, "subtract": BEFORE, "weight": 2},
]


def collect(reward_fn=None, *, audit="full", **settings):
    cfg = Config(device="cpu", num_envs=2, dt=0.1, steps=3, **settings)
    with TargetSource(cfg) as source:
        sampler = Sampler(_VectorEnv(), cfg, source, reward_fn, audit=audit)
        batch = sampler.collect(_Policy(), cfg.steps, evaluation=True)
    # Identical container to the runner's audit=full batch, without a model or optimizer.
    fixed = {
        "shape": list(batch.batch_size),
        "spec": {
            "settings": {},
            "fields": {},
            "discrete": False,
            "low": [-64.0],
            "high": [64.0],
            "control_seconds": cfg.dt,
        },
        "data": batch.clone().to_dict(),
        "reward_context_fields": sampler.reward_context_fields,
    }
    return sampler, batch, fixed


def replay(tmp_path, fixed, cfg, reward_fn=None):
    path = tmp_path / "batch.pt"
    torch.save(fixed, path)
    return offline_inputs(cfg, SimpleNamespace(fixed=path), reward_fn)[1]


def first_ppo(batch):
    """Use the canvas PPO loss on one synthetic scalar mean, without updating it."""
    adv, target = gae(batch, {})
    adv = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-6)
    action = batch["action"]
    mean = torch.tensor(0.0, requires_grad=True)
    raw = torch.cat((mean.expand_as(action), torch.zeros_like(action)), -1)
    kwargs = {"low": -64.0, "high": 64.0, "event_dims": 1}
    loc, std = normal_params(raw.detach())
    old = TanhNormal(loc, std, **kwargs).log_prob(action)
    data = TensorDict(
        {
            "raw": raw,
            "v": batch["state_value"],
            "action": action,
            "action_log_prob": old,
            "advantage": adv,
            "value_target": target,
        },
        batch_size=batch.batch_size,
    )
    policy = SimpleNamespace(
        clips={}, discrete=False, dist_cls=TanhNormal, kwargs=kwargs, cfg=Config()
    )
    with torch.random.fork_rng(devices=[]):
        losses = CanvasLearner.clip(policy, SimpleNamespace(id="clip", params={}))(data)
    loss = losses["loss_objective"] + 0.5 * losses["loss_critic"]
    (grad,) = torch.autograd.grad(loss, mean)
    # At the behavior mean the ratio is one. The affine-tanh Jacobian is
    # independent of the mean, so d(log p)/d(mean) = atanh(action / 64) / variance.
    expected_grad = -(adv * torch.atanh(action / 64) / std.square()).mean()
    assert expected_grad.abs() > 1e-3
    torch.testing.assert_close(grad, expected_grad)
    torch.testing.assert_close(
        loss, -adv.mean() + 0.5 * torch.nn.functional.smooth_l1_loss(data["v"], target)
    )
    return torch.stack([loss.detach(), grad])


@pytest.mark.parametrize("layout", ["flat", "nested", "path"])
def test_fixed_batch_matches_all_steps_terms_loss_and_analytic_gradient(tmp_path, layout):
    sim, live, fixed = collect(reward_terms=TERMS)
    assert sim.cfg.capture_env_data and sim.environment_snapshot is not None
    assert sim.reward_context_fields is None
    assert set(live["reward_sources"].keys()) == {AFTER, BEFORE}
    clearance = torch.tensor([[1.75, 9.25, 9.5], [4.5, 8.25, 8.5]]).unsqueeze(-1)
    torch.testing.assert_close(live["reward_sources", AFTER], clearance)
    expected = live["env_reward"] - 0.5 * torch.tanh((clearance - 2) / 2) + 2 * 0.25
    torch.testing.assert_close(live["next", "reward"], expected)
    data = fixed["data"]
    # Recorded results are not an acceptable substitute for recomputation.
    data["next"]["reward"].zero_()
    del data["reward_terms"]
    if layout == "nested":
        sources = data["reward_sources"]
        sources["next"] = {"sensor": {"clearance": sources.pop(AFTER)}}
    if layout == "path":
        for name, tensor in data.pop("reward_sources").items():
            data[f"reward_sources/{name}"] = tensor
    offline = replay(tmp_path, fixed, sim.cfg)
    for key in ("actual", "tracking", "return_so_far", ("next", "reward")):
        torch.testing.assert_close(offline[key], live[key])
    for key in live["reward_terms"].keys():  # noqa: SIM118 - TensorDict iteration returns rows.
        torch.testing.assert_close(offline["reward_terms", key], live["reward_terms", key])
    torch.testing.assert_close(first_ppo(live), first_ppo(offline))
    doubled = [dict(TERMS[0], weight=-1.0), TERMS[1]]
    changed = replay(tmp_path, fixed, replace(sim.cfg, reward_terms=doubled))
    torch.testing.assert_close(
        changed["next", "reward"], expected + live["reward_terms", "clearance"][..., 2:]
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_formula_respects_context_permission_and_reduces_across_lanes(tmp_path, enabled):
    calls = []

    def center(ctx):
        assert not torch.is_grad_enabled()
        assert (AFTER in ctx) is enabled
        assert not any("token" in key or "_internal" in key for key in ctx)
        value = ctx[AFTER if enabled else "env_reward"]
        assert value.shape == (2, 1)
        calls.append(value.clone())
        return value.sub_(value.mean(0))

    fn = WeightedReward(
        formula=center, reward_context=enabled, custom_weight=0.75, reward_terms=TERMS
    )
    sim, live, fixed = collect(fn)
    assert (sim.reward_context_fields is not None) is enabled
    offline = replay(tmp_path, fixed, sim.cfg, fn)
    assert len(calls) == 6
    original = live["reward_sources", AFTER] if enabled else live["env_reward"]
    torch.testing.assert_close(torch.stack(calls[:3], 1), original)
    torch.testing.assert_close(torch.stack(calls[3:], 1), original)
    expected = (original - original.mean(0)) * 0.75
    torch.testing.assert_close(offline["reward_terms", "formula"][..., 2:], expected)
    torch.testing.assert_close(offline["next", "reward"], live["next", "reward"])
    if enabled:
        fixed.pop("reward_context_fields")
        with pytest.raises(ValueError, match="reward_context_fields"):
            replay(tmp_path, fixed, sim.cfg, fn)


def test_script_context_without_declared_terms_replays_only_with_full_audit(tmp_path):
    def formula(ctx):
        return ctx[AFTER] - ctx[AFTER].mean(0)

    sim, live, fixed = collect(formula, reward_context=True)
    assert not sim.cfg.reward_terms and AFTER in sim.reward_context_fields
    offline = replay(tmp_path, fixed, sim.cfg, formula)
    torch.testing.assert_close(offline["next", "reward"], live["next", "reward"])
    _, summary, _ = collect(formula, reward_context=True, audit="summary")
    assert "reward_sources" not in summary
    torch.testing.assert_close(summary["next", "reward"], live["next", "reward"])


def test_legacy_empty_batch_needs_no_context_but_cannot_invent_missing_sources(tmp_path):
    sim, live, fixed = collect()
    old = vars(sim.cfg).copy()
    old.pop("reward_terms")
    old.pop("reward_context")
    fixed.pop("reward_context_fields")
    assert sim.environment_snapshot is None and "reward_sources" not in live
    offline = replay(tmp_path, fixed, Config(**old))
    torch.testing.assert_close(live["next", "reward"], offline["next", "reward"])
    assert "reward_terms" not in offline
    with pytest.raises(ValueError, match=r"next/sensor/clearance.*重新采集"):
        replay(tmp_path, fixed, Config(**old, reward_terms=TERMS))


@pytest.mark.parametrize("case", ["missing", "shape", "nonfinite", "lanes"])
def test_invalid_fixed_sources_fail_without_falling_back_to_first_frame(tmp_path, case):
    sim, _, fixed = collect(reward_terms=TERMS)
    sources = fixed["data"]["reward_sources"]
    if case == "lanes":
        fixed["shape"] = [1, 6]
        reason = "环境数"
    elif case == "missing":
        del sources[BEFORE]
        reason = r"state/sensor/clearance.*重新采集"
    elif case == "shape":
        sources[AFTER] = sources[AFTER][:1]
        reason = "批量"
    else:
        sources[AFTER][1, 2, 0] = float("nan")
        reason = "非有限"
    with pytest.raises(ValueError, match=reason):
        replay(tmp_path, fixed, sim.cfg)
