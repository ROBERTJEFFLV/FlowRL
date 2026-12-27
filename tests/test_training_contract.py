"""Counterexamples in actual rollout, objective and optimizer contexts."""

from pathlib import Path
from dataclasses import replace

import torch
from torch import nn
import pytest
from tensordict import TensorDict

from flowrl import Config, run
from flowrl.canvas import Frame, Graph, gae
from test_canvas import simple, op


def config(tmp_path, **kwargs):
    return replace(
        Config(
            env_id="CartPole-v1", steps=8, updates=1, eval_steps=0, output=str(tmp_path)
        ),
        **kwargs,
    )


def test_both_policies_reject_unsupported_actions_before_build(tmp_path):
    from types import SimpleNamespace
    from torchrl.data import Binary, Bounded, MultiCategorical, OneHot, Unbounded
    from flowrl.canvas import CanvasLearner
    from flowrl.models import Learner

    cfg = config(tmp_path)
    for spec, reason in (
        (MultiCategorical([2, 3]), "Discrete"),
        (OneHot(3), "Discrete"),
        (Binary(2), "Discrete"),
        (Unbounded((1,)), "Box"),
        (Bounded(-1, 1, ()), "Box"),
        (Bounded(-1, 1, (2, 3, 4)), "Box"),
        (Bounded(torch.tensor([[-1.0], [-2.0]]), torch.ones(2, 1)), "Box"),
    ):
        with pytest.raises(ValueError, match=reason):
            Learner(cfg, 4, 4, spec)
        sim = SimpleNamespace(env=SimpleNamespace(action_spec=spec), actor_dim=4)
        with pytest.raises(ValueError, match=reason):
            CanvasLearner(simple()[0], cfg, sim, tmp_path)


def test_parameter_alias_respects_shared_network_freeze(tmp_path):
    g, shared, *_ = simple()
    net = nn.Linear(16, 2)
    owner = op("RLNetwork", "owner", network=net)
    alias = op("RLNetwork", "alias", network=net)
    g.sample.inputs["actor"] = op(
        "RLCall", "call", x=shared["out"], model=owner["model"]
    )["out"]
    g.end.node.inputs["parameters"] = alias["model"]
    result = run(config(tmp_path), graph=Graph(g.root, g.end))
    delta = result["history"][0]["steps"][0]["delta"]
    assert delta["owner"] > 0 and "alias" not in delta
    for setting, message in (("freeze", "冻结"), ("train_on_update", "train_on_update")):
        alias.params[setting] = True
        with pytest.raises(ValueError, match=message):
            run(config(tmp_path), graph=Graph(g.root, g.end))
        alias.params[setting] = False


def test_custom_call_cannot_mutate_siblings_and_restores_eval_on_error():
    from types import SimpleNamespace

    net = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(4, 1)).eval()
    source = op("RLInput", "source")
    owner = op("RLNetwork", "owner", network=net)
    owner.params["train_on_update"] = True
    call = op("RLCall", "call", x=source["vector"], model=owner["model"])
    graph = SimpleNamespace(online=set(), forward=False, backward=False)
    learner = SimpleNamespace(graph=graph, model=lambda *_: net, widths={}, record=lambda *_: None)
    x = -torch.ones(2, 3, 4)
    frame = Frame(learner, TensorDict({}, [2, 3]), "learn")
    frame.cache[source] = {"vector": x}
    assert frame.compute(call)["out"].shape == (2, 3, 1)
    assert (x == -1).all() and not net.training
    frame.cache[source]["vector"] = x[..., :2]
    with pytest.raises(ValueError, match="owner"):
        frame.compute(call)
    assert not net.training


def test_loss_view_reports_the_value_used_by_backward(tmp_path):
    # A user-defined scalar objective may expose a view of a trainable coefficient.
    scalars = {}

    class Coefficient(nn.Linear):
        def forward(self, x):
            scalars["cost"] = self.bias.view(())
            return super().forward(x)

    g, shared, *_ = simple()
    net = Coefficient(16, 1)
    nn.init.ones_(net.bias)
    coefficient = op("RLNetwork", "coefficient", network=net)
    call = op("RLCall", "call", x=shared["out"], model=coefficient["model"])
    loss = op("RLFunction", "scalar", a=call["out"], fn=lambda _: scalars["cost"])
    g.end.node.inputs.update(loss=loss["out"], parameters=coefficient["model"])
    result = run(config(tmp_path), graph=Graph(g.root, g.end))
    step = result["history"][0]["steps"][0]
    assert step["delta"]["coefficient"] > 0
    assert step["loss"] == 1.0 and list(step["terms"].values()) == [1.0]
    update = next(t for t in result["canvas"]["trace"] if t["phase"] == "update")
    assert update["mean"] == 1.0 and update["grad"]


def test_ppo_training_distribution_is_not_a_second_policy(tmp_path):
    g, shared, *_ = simple()
    actor = op(
        "RLNetwork",
        "stochastic",
        network=nn.Sequential(nn.Dropout(0.7), nn.Linear(16, 2)),
    )
    actor.params["train_on_update"] = True
    g.sample.inputs["actor"] = op(
        "RLCall", "call", model=actor["model"], x=shared["out"]
    )["out"]
    with pytest.raises(ValueError, match="train_on_update"):
        run(config(tmp_path), graph=Graph(g.root, g.end))
    assert not list(tmp_path.rglob("latest.pt"))


def test_ppo_actual_ratio_checked_before_first_write(tmp_path, monkeypatch):
    # Simulate a custom policy whose gradient-enabled forward differs from
    # its no_grad path even with eval() set. The preflight alone cannot see it.
    class Drift(nn.Module):
        def forward(self, x):
            if torch.is_grad_enabled():
                return x + x.new_tensor([3.0, -3.0])
            return x

    g, shared, *_ = simple()
    actor = op(
        "RLNetwork", "different", network=nn.Sequential(nn.Linear(16, 2), Drift())
    )
    g.sample.inputs["actor"] = op(
        "RLCall", "call", model=actor["model"], x=shared["out"]
    )["out"]
    monkeypatch.setattr(
        torch.optim.Adam, "step", lambda *_: pytest.fail("wrote parameters")
    )
    with pytest.raises(ValueError, match="概率比"):
        run(config(tmp_path), graph=Graph(g.root, g.end))


def test_batch_stats_critic_uses_only_current_time(tmp_path):
    g, shared, critic, _ = simple()
    owner = op(
        "RLNetwork", "stats", network=nn.BatchNorm1d(4, track_running_stats=False)
    )
    critic.inputs["x"] = op(
        "RLCall", "norm", model=owner["model"], x=shared.inputs["x"]
    )["out"]
    r = run(config(tmp_path, num_envs=2), graph=Graph(g.root, g.end))
    rows = [t for t in r["canvas"]["trace"] if t["node"] == "norm"]
    first = next(t for t in rows if t["phase"] == "collect")
    learned = next(t for t in rows if t["phase"] == "learn")
    assert first["samples"][0]["values"] == pytest.approx(
        learned["samples"][0]["values"]
    )
    row = r["history"][0]
    assert row["steps"][0]["ratio_error"] == pytest.approx(row["ratio_error"], abs=1e-6)


def test_callback_loss_reports_the_last_value_before_adam_updates_its_view(tmp_path):
    seen = []

    def callback(context):
        loss = next(context["actor"].parameters()).flatten()[0]
        seen.append(loss.item())
        return loss

    result = run(config(tmp_path, epochs=2), loss_fn=callback)
    assert len(seen) == 2 and seen[0] != seen[1]
    row = result["history"][0]
    assert row["custom_loss"] == seen[-1]
    assert row["loss"] == pytest.approx(
        sum(value for key, value in row.items() if key.startswith("loss_")) + seen[-1], abs=1e-6
    )


def test_nested_terms_are_subtotals_not_more_losses(tmp_path):
    g, *_, inner = simple()
    outer = op("RLSum", "outer", a=inner["out"])
    outer.params["a"] = 0.25
    g.end.node.inputs["loss"] = outer["out"]
    row = run(config(tmp_path), graph=Graph(g.root, g.end))["history"][0]["steps"][0]
    assert {c["group"] for c in row["components"]} == {"outer", "sum"}
    assert sum(
        c["contribution"] for c in row["components"] if c["final"]
    ) == pytest.approx(row["loss"])
    assert row["conflicts"] and all(-1 <= c["cosine"] <= 1 for c in row["conflicts"])


def test_gradient_directions_share_the_same_parameter_axes():
    from flowrl.canvas import gradient_conflicts

    net = nn.Linear(2, 1)
    a = torch.tensor([[1.0, -2.0]])
    result = gradient_conflicts(
        {"trunk": net},
        {
            "a": {net.weight: a},
            "opposite": {net.weight: -a},
            "other": {net.bias: torch.ones(1)},
            "zero": {net.weight: torch.zeros_like(a)},
            "nonfinite": {net.weight: torch.full_like(a, float("inf"))},
        },
    )
    assert len(result) == 3
    assert {r["cosine"] for r in result} == {-1.0, 0.0}


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_gradient_conflicts_match_double_precision_with_strides_and_missing_bias(device):
    from flowrl.canvas import gradient_conflicts

    net = nn.Linear(33, 21, device=device)
    x = torch.arange(33 * 21, device=device).float().view(33, 21).t()
    y = x.cos() + x / 1000
    b = torch.arange(21, device=device).float()
    terms = {"x": {net.weight: x}, "y": {net.weight: y, net.bias: b}}
    report, = gradient_conflicts({"layer": net}, terms)
    left = torch.cat([x.flatten(), torch.zeros_like(b)]).double()
    right = torch.cat([y.flatten(), b]).double()
    cosine = torch.nn.functional.cosine_similarity(left, right, dim=0)
    assert report["cosine"] == pytest.approx(cosine.item(), abs=1e-6)


def test_td_and_gae_use_same_elapsed_time():
    from types import SimpleNamespace

    ratio = torch.tensor([1.0, 2.0]).reshape(1, 2, 1)
    zero = torch.zeros_like(ratio)
    td = TensorDict(
        dict(
            state_value=zero,
            elapsed_ratio=ratio,
            next=dict(
                done=zero.bool(),
                terminated=zero.bool(),
                state_value=zero + 10,
                reward=zero,
            ),
        ),
        [1, 2],
    )
    inputs = op("RLInput", "x")
    target = op(
        "RLReturn",
        "target",
        reward=inputs["reward"],
        next=inputs["next"],
        terminated=inputs["terminated"],
    )
    target.params["gamma"] = 0.9
    f = Frame(SimpleNamespace(record=lambda *args: None), td, "learn")
    f.cache[inputs] = dict(reward=zero, next=zero + 10, terminated=zero.bool())
    _, expected = gae(td, dict(gamma=0.9, lam=0.0))
    torch.testing.assert_close(f.get(target["out"]), expected)
    assert expected.flatten().tolist() == pytest.approx([9, 8.1])


def test_target_sync_covers_buffers_and_readonly(tmp_path):
    g, shared, *_ = simple()
    online = op(
        "RLNetwork", "live", network=nn.Sequential(nn.BatchNorm1d(16), nn.Linear(16, 1))
    )
    online.params["train_on_update"] = True
    target = op("RLTarget", "copy", model=online["model"])
    a = op("RLCall", "a", model=online["model"], x=shared["out"])
    b = op("RLCall", "b", model=target["model"], x=shared["out"])
    g.end.node.inputs["loss"] = op(
        "RLFunction",
        "mse",
        a=a["out"],
        b=b["out"],
        fn=lambda x, y: (x - y).square().mean(),
    )["out"]
    soft = op("RLSoftUpdate", "sync", target=target["model"], previous=g.end)
    soft.params.update(tau=1.0)
    r = run(config(tmp_path), graph=Graph(g.root, soft["step"]))
    ck = torch.load(r["checkpoint"], weights_only=True)["modules"]
    torch.testing.assert_close(ck["live"], ck["copy"], rtol=0, atol=0)
    assert ck["live"]["0.num_batches_tracked"].item() == 1
    batch = Path(r["run_dir"]) / "batch.pt"
    compare = run(
        config(tmp_path), graph=Graph(g.root, soft["step"], str(batch), forward=True)
    )
    assert (
        compare["canvas"]["version"] == 0
        and compare["history"][0]["steps"][-1]["delta"] == 0
    )


@pytest.mark.parametrize("offset", [-12.0, 0.0, 12.0])
@pytest.mark.parametrize("node_type", ["RLProbability", "RLAction"])
def test_entropy_uses_the_sampled_normal_before_tanh(tmp_path, node_type, offset):
    # Tanh rounds to the same bounded FP32 action for many distinct draws.
    # A score reconstructed from that action is not the sampled score.
    def shift(x):
        return .01 * x + x.new_tensor([offset, 0.])

    g, *_, total = simple()
    sample, update = g.sample, g.end.node
    raw = op("RLFunction", "shift", fn=shift, a=sample.inputs["actor"])
    sample.inputs["actor"] = raw["out"]
    total.inputs["c"] = total.inputs["a"].node["entropy"]
    total.params.update(a=0., b=0., c=1.)
    sample.params.update(steps=8, updates=1)
    cfg = config(tmp_path, env_id="TorchRL-Pendulum-v0", num_envs=3)
    original = run(cfg, graph=Graph(g.root, g.end))
    run_dir = Path(original["run_dir"])
    if node_type == "RLProbability":
        p = op(node_type, "entropy", batch=sample["batch"])
        score = op("RLMath", "negative", a=p["entropy"])
        score.params["op"] = "negative"
        value = score["out"]
    else:
        p = op(node_type, "draw", x=raw["out"])
        p.params["deterministic"] = False
        value = p["logp"]
    mean = op("RLMath", "mean", a=value)
    mean.params["op"] = "mean"
    update.inputs["loss"] = mean["out"]
    compared = run(cfg, graph=Graph(g.root, g.end, str(run_dir / "batch.pt")))
    torch.testing.assert_close(compared["history"][0]["loss"],
                               original["history"][0]["loss"], atol=1e-6, rtol=1e-5)
    grad = [torch.load(next(Path(r["run_dir"]).glob("grad-*.pt")), weights_only=True)
            for r in (original, compared)]
    for param in ("actor.weight", "actor.bias", "shared.0.weight", "shared.0.bias"):
        torch.testing.assert_close(grad[0][param]["raw"], grad[1][param]["raw"],
                                   atol=1e-6, rtol=1e-5)
