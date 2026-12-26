"""Small counterexamples for module selection, feature axes and rollout boundaries."""

from contextlib import contextmanager

import pytest
import torch
from tensordict import TensorDict
from torch import nn

from flowrl import Config
from flowrl.canvas import CanvasLearner, Frame, Graph, Op, model_ref
from flowrl.rollout import Sampler, make_env
from flowrl.signals import TargetSource


def op(name, kind, params=None, **inputs):
    return Op(name, kind, inputs, params or {})


def policy(kind="RLGRU", freeze=False, select=None, share=False, carry=True):
    obs = op("input", "RLInput")
    trunk = op("encoder", "RLLayer", {"width": 6}, x=obs["vector"])
    opts = dict(hidden=5, layers=2, sequence=5, bptt=3, initial=0.0, freeze=freeze)
    mem = op("memory", kind, opts, x=trunk["out"])
    mem.inputs["h_in"] = op("h", "RLState", dict(initial=-0.3, carry=carry))["state"]
    if kind == "RLLSTM":
        mem.inputs["c_in"] = op("c", "RLState", dict(initial=0.125, carry=carry))[
            "state"
        ]
    z = mem["y"]
    if share:
        twin = op("twin", kind, opts, x=trunk["out"], share=mem["model"])
        z = op("combined", "RLJoin", a=z, b=twin["y"])["out"]
    actor = op("actor", "RLLayer", dict(kind="actor"), x=z)
    critic = op("critic", "RLLayer", dict(kind="critic"), x=z)
    batch = op("sample", "RLSample", actor=actor["out"], critic=critic["out"])["batch"]
    clip = op("clip", "RLClip", batch=batch)
    loss = op("loss", "RLSum", a=clip["policy"], b=clip["value"])
    step = op("opt", "RLOptimize", dict(lr=0.003), loss=loss["out"])
    if select == "single":
        step.inputs["parameters"] = mem["model"]
    if select == "groups":
        groups = op(
            "rates",
            "RLParameters",
            dict(lr_first=0.001, lr_second=0.002, lr_third=-1.0),
            first=trunk["model"],
            second=mem["model"],
            third=actor["model"],
        )
        step.inputs["parameters"] = groups["group"]
    return Graph(batch, step["step"])


@contextmanager
def session(tmp_path, graph, **params):
    torch.manual_seed(37)
    cfg = Config(env_id="CartPole-v1", num_envs=2, **params)
    env = make_env(cfg)
    try:
        with TargetSource(cfg) as source:
            sim = Sampler(env, cfg, source)
            model = CanvasLearner(graph, cfg, sim, tmp_path)
            yield sim, model
    finally:
        env.close()


@pytest.mark.parametrize("kind", ["RLGRU", "RLLSTM"])
def test_select_tied_cell_and_reject_stateless_call(tmp_path, kind):
    graph = policy(kind, select="single", share=True)
    with session(tmp_path, graph) as (sim, learner):
        opt = learner.optimizers["opt"]
        assert list(map(id, opt.param_groups[0]["params"])) == list(
            map(id, learner.nets["memory"].parameters())
        )
        assert "twin" not in learner.nets
        batch = sim.collect(learner, 8)
        a, b = batch["memory_out"].chunk(2, -1)
        assert not torch.allclose(a, b)
        with pytest.raises(ValueError, match="RLCall"):
            model_ref(graph.nodes["memory"]["model"])


def test_groups_order_and_frozen_propagation(tmp_path):
    with session(tmp_path, policy(select="groups")) as (sim, learner):
        groups = learner.optimizers["opt"].param_groups
        assert [g["lr"] for g in groups] == [0.001, 0.002, 0.003]
        for group, name in zip(groups, ("encoder", "memory", "actor"), strict=True):
            assert list(map(id, group["params"])) == list(
                map(id, learner.nets[name].parameters())
            )
    with session(tmp_path, policy(freeze=True)) as (sim, learner):
        batch = sim.collect(learner, 8)
        loss = Frame(learner, batch, "learn").value().sum()
        loss.backward()
        assert all(
            not p.requires_grad and p.grad is None
            for p in learner.nets["memory"].parameters()
        )
        assert all(p.grad.norm() > 0 for p in learner.nets["encoder"].parameters())


def test_feature_maps_and_script_shapes(tmp_path):
    with session(tmp_path, policy()) as (_, learner):
        x = torch.randn(2, 5, 3, 8, 4, requires_grad=True)
        data = TensorDict(
            dict(
                observation=x,
                goal=x[..., 0, 0, :],
                is_init=torch.zeros(2, 5, 1, dtype=torch.bool),
                critic_features=x,
            ),
            [2, 5],
            device="cpu",
        )
        inp = op("src", "RLInput")["vector"]
        model = op(
            "conv",
            "RLNetwork",
            network=nn.Sequential(
                nn.Conv2d(3, 5, 1), nn.BatchNorm2d(5), nn.Dropout(0.5)
            ),
        )
        left = op("A", "RLCall", x=inp, model=model["model"])
        right = op("B", "RLCall", x=inp, model=model["model"])
        both = op("both", "RLJoin", dict(axis="channel"), a=left["out"], b=right["out"])
        run = Frame(learner, data, "learn")
        out = run.get(both["out"])
        assert out.shape == (2, 5, 10, 8, 4)
        assert not learner.nets["conv"].training
        for phase in ("collect", "learn", "eval"):
            torch.testing.assert_close(
                Frame(learner, data, phase).get(both["out"]), out, rtol=0, atol=0
            )
        for name, item in learner.nets["conv"].state_dict().items():
            assert torch.equal(item, model.inputs["network"].state_dict()[name])
        out.sum().backward()
        assert x.grad.norm() > 0
        tokens = op(
            "tokens",
            "RLFunction",
            fn=lambda a: a.flatten(-2).transpose(-1, -2),
            a=left["out"],
        )
        assert run.get(tokens["out"]).shape == (2, 5, 32, 5)
        bad = op("bad", "RLFunction", fn=lambda a: a.flatten(0, 1), a=left["out"])
        with pytest.raises(ValueError, match="批次"):
            run.get(bad["out"])


def test_internal_chunking_and_logical_bootstrap(tmp_path):
    def collect(chunks, evaluation):
        with session(tmp_path, policy("RLLSTM", carry=False)) as (sim, learner):
            return torch.cat([sim.collect(learner, k, evaluation) for k in chunks], 1)

    whole = collect([300], True)
    for chunks in ([256, 44], [60] * 5):
        other = collect(chunks, True)
        for field in ("action", "memory_out", "state_value", "return_so_far"):
            torch.testing.assert_close(other[field], whole[field], atol=0, rtol=0)
    data = collect([3, 4], False)
    assert not data["next", "done"][:, 2].any()
    torch.testing.assert_close(
        data["next", "state_value"][:, 2], data["state_value"][:, 3]
    )


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_fixed_truncation_derivatives(kind):
    from flowrl.memory import Memory

    torch.manual_seed(41)
    cell = Memory(kind, 2, 3).double()
    x = torch.randn(2, 5, 2, dtype=torch.double, requires_grad=True)
    y, h, c = cell(x, bptt=3)
    params = list(cell.parameters())
    dx, *grads = torch.autograd.grad(y[:, -1].square().sum(), [x, *params])
    assert dx[:, :3].count_nonzero() == 0
    assert dx[:, 3].norm() > 0
    carry = h[:, 2].detach()
    state = c[:, 2].detach() if c is not None else None

    def final():
        return cell(x[:, 3:].detach(), carry, state)[0][:, -1].square().sum()

    eps = 1e-6
    peak = 0
    with torch.no_grad():
        for p, grad in zip(params, grads, strict=True):
            original = p.detach().clone()
            for j in range(p.numel()):
                p.view(-1)[j] = original.view(-1)[j] + eps
                plus = final()
                p.view(-1)[j] = original.view(-1)[j] - eps
                minus = final()
                p.copy_(original)
                peak = max(
                    peak, abs(float(grad.flatten()[j] - (plus - minus) / (2 * eps)))
                )
    print(kind, "per-parameter center difference max", peak)
    assert peak < 1e-8


@pytest.mark.parametrize("key", ["mask", "valid", ("collector", "mask")])
def test_padded_rollout_fails_before_optimizer(tmp_path, key):
    with session(tmp_path, policy()) as (sim, learner):
        data = sim.collect(learner, 8)
        mask = torch.ones(2, 8, dtype=torch.bool)
        mask[0, -1] = False
        data[key] = mask
        data["observation"][0, -1].fill_(1e32)
        with pytest.raises(ValueError, match="padding"):
            learner.update(data, None)
        assert not learner.optimizers["opt"].state
        assert learner.version == 0


def test_duplicate_select_and_rate_conflict(tmp_path):
    graph = policy(select="groups", share=True)
    group = graph.nodes["rates"]
    group.inputs["fourth"] = graph.nodes["memory"]["model"]
    with pytest.raises(ValueError, match="重复"):
        with session(tmp_path, graph):
            pass
    group.inputs["fourth"] = graph.nodes["twin"]["model"]
    with pytest.raises(ValueError, match="学习率"):
        with session(tmp_path, graph):
            pass
    group.params["lr_fourth"] = group.params["lr_second"]
    with session(tmp_path, graph) as (_, learner):
        assert len(learner.optimizers["opt"].param_groups) == 3


def test_same_environment_trajectory_across_boundaries(tmp_path):
    with session(tmp_path, policy("RLLSTM", carry=False)) as (sim, learner):
        data = sim.collect(learner, 10)
        actual = Frame(learner, data, "check")
        value = actual.value()
        assert value.shape == (2, 10, 1)
        delta = data.clone()
        delta["observation"][1, 4:] += 100
        later = Frame(learner, delta, "check")
        perturbed = later.value()
        assert torch.equal(perturbed[0], value[0])
        assert torch.equal(perturbed[1, :4], value[1, :4])
        assert not torch.equal(perturbed[1, 4:], value[1, 4:])
        for state, original in actual.state.items():
            torch.testing.assert_close(
                later.state[state][0], original[0], rtol=0, atol=0
            )


@pytest.mark.parametrize("kind", ["RLGRU", "RLLSTM"])
def test_frozen_memory_excluded_even_with_adam_decay(tmp_path, kind):
    graph = policy(kind, freeze=True)
    graph.optimizer_factory = lambda params, kind, lr: torch.optim.Adam(
        params, lr=lr, weight_decay=0.15
    )
    with session(tmp_path, graph) as (sim, learner):
        opt = learner.optimizers["opt"]
        module = learner.nets["memory"]
        snapshot = {name: v.detach().clone() for name, v in module.state_dict().items()}
        for _ in range(2):
            learner.update(sim.collect(learner, 8), None)
            assert opt.state and all(p not in opt.state for p in module.parameters())
            for name, t in module.state_dict().items():
                assert torch.equal(t, snapshot[name])
