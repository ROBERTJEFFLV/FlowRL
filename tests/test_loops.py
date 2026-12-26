"""Finite-difference and end-to-end checks of editable tensor rollouts."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from check_execution import detailed
from tensordict import TensorDict
from test_canvas import op, simple
from test_trace_contract import exported

from flowrl import Config, run
from flowrl.canvas import Frame, Graph, Op


def math_node(name, operation, a, b=None):
    inputs = {"a": a}
    if b is not None:
        inputs["b"] = b
    return Op(name, "RLMath", inputs, {"op": operation})["out"]


def integrator():
    inputs = op("RLInput", "source")
    f = op("RLLoopFields", "local")
    add = math_node("add", "add", f["state"], f["control"])
    loop = op(
        "RLLoop",
        "loop",
        initial=inputs["goal"],
        controls=inputs["vector"],
        next_state=add,
        action=f["control"],
        cost=math_node("cost", "square", add),
    )
    loop.params.update(horizon=2)
    return loop, inputs, f


def evaluate(loop, controls):
    # Use one observed seed per sample and one control per *inner* step.
    g, *_ = simple()
    g.end.node.inputs["loss"] = loop["loss"]
    learner = SimpleNamespace(graph=Graph(g.root, g.end), record=lambda *a, **kw: None)
    batch = controls.shape[:-2]
    z = controls.new_zeros((*batch, 1))
    td = TensorDict(
        {"observation": controls, "critic_features": z, "goal": z, "is_init": z.bool()},
        batch,
    )
    return Frame(learner, td, "learn").get


def test_integrator_causality_bptt_and_finite_difference():
    loop, *_ = integrator()
    x = torch.tensor([[[[1.0], [2.0]]]], dtype=torch.double, requires_grad=True)

    def loss(u):
        return evaluate(loop, u)(loop["final"]).square().sum()

    y = loss(x)
    assert y == 9
    grad = torch.autograd.grad(y, x)[0]
    expected = torch.full_like(x, 6)
    torch.testing.assert_close(grad, expected)
    assert torch.autograd.grad(evaluate(loop, x)(loop["states"])[..., 0, :].sum(), x)[
        0
    ].flatten().tolist() == [1, 0]
    for idx in range(x.numel()):
        delta = torch.zeros_like(x)
        delta.view(-1)[idx] = 1e-6
        numeric = (loss(x + delta) - loss(x - delta)) / (2e-6)
        torch.testing.assert_close(numeric, grad.flatten()[idx], rtol=0, atol=1e-8)
    loop.params["bptt"] = 1
    assert loss(x) == y
    assert torch.autograd.grad(loss(x), x)[0].flatten().tolist() == [0, 6]


def test_mask_reset_carry_and_branch_memo():
    loop, inputs, f = integrator()
    x = torch.tensor(
        [[[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]]], requires_grad=True
    )
    seen = []

    def masks(u, t):
        seen.append(t[0, 0].item())
        return u != 2, u == 5

    mask = op("RLFunction", "masks", a=f["control"], b=f["index"], fn=masks)
    loop.params["horizon"] = 3
    loop.inputs.update(
        initial_memory=inputs["goal"],
        next_memory=math_node("accumulate", "add", f["memory"], f["control"]),
        valid=mask["out"],
        reset=mask["second"],
    )
    fetch = evaluate(loop, x)
    assert fetch(loop["states"]).flatten().tolist() == [1, 1, 4, 4, 9, 6]
    assert fetch(loop["actions"]).flatten().tolist() == [1, 0, 3, 4, 5, 6]
    assert fetch(loop["costs"]).flatten().tolist() == [1, 0, 16, 16, 81, 36]
    assert fetch(loop["loss"]) == 30
    assert fetch(loop["memory"]).flatten().tolist() == [4, 6]
    assert seen == [0, 1, 2]
    assert torch.autograd.grad(fetch(loop["final"]).sum(), x)[0].flatten().tolist() == [
        1,
        0,
        1,
        0,
        0,
        1,
    ]
    mask.inputs["fn"] = lambda u, t: (u < 0, u < 0)
    with pytest.raises(ValueError, match="没有有效"):
        evaluate(loop, x)(loop["loss"])


def test_loop_validation():
    loop, inputs, f = integrator()
    x = torch.ones(1, 2, 2, 1)
    loop.params["horizon"] = 0
    with pytest.raises(ValueError, match="horizon"):
        evaluate(loop, x)
    loop.params["horizon"] = 3
    with pytest.raises(ValueError, match="controls"):
        evaluate(loop, x)(loop["final"])
    loop.inputs["initial_memory"] = inputs["goal"]
    with pytest.raises(ValueError, match="成对"):
        evaluate(loop, x)
    del loop.inputs["initial_memory"]
    loop.inputs["next_state"] = inputs["next"]
    with pytest.raises(ValueError, match="循环体"):
        evaluate(loop, x)
    loop.inputs["next_state"] = f["memory"]
    with pytest.raises(ValueError, match="initial_memory"):
        evaluate(loop, x)
    graph, shared, *_ = simple()
    shared.inputs["x"] = f["state"]
    with pytest.raises(ValueError, match="未来"):
        Graph(graph.root, graph.end)


def controller():
    g, trunk, *_ = simple()
    g.sample.params.update(steps=4, updates=1)
    f = op("RLLoopFields", "local")
    policy = op("RLLayer", "policy", x=f["state"])
    policy.params.update(kind="linear", width=4)
    action = policy["out"]
    post = math_node("physics", "add", f["state"], action)
    loop = op(
        "RLLoop",
        "loop",
        initial=trunk.inputs["x"],
        action=action,
        next_state=post,
        cost=math_node("penalty", "square", post),
    )
    loop.params.update(horizon=3)
    g.end.node.inputs.update(loss=loop["loss"], parameters=policy["model"])
    return Graph(g.root, g.end)


def test_train_repeat_and_trace(tmp_path):
    graph = controller()
    cfg = Config(env_id="CartPole-v1", eval_steps=0, num_envs=2, output=str(tmp_path))
    first = run(cfg, graph=graph)
    step = first["history"][0]["steps"][0]
    assert step["action_grad"] > 0
    assert step["delta"]["policy"] > 0 and step["delta"]["actor"] == 0
    doc = exported(graph)
    trace = first["canvas"]
    detailed(doc, trace)
    bad_time = deepcopy(trace)
    local = [
        t for t in bad_time["trace"] if t["node"] == "local" and t["port"] == "state"
    ]
    assert [t["time"] for t in local] == [0, 1, 2]
    local[1]["time"] = 0
    with pytest.raises(AssertionError, match="步或层"):
        detailed(doc, bad_time)
    wrong = deepcopy(trace)
    reads = [
        r
        for r in wrong["reads"]
        if r["target"] == "loop" and r["input"] == "next_state"
    ]
    assert [x["source_call"] for x in reads] == [1, 2, 3]
    reads[1]["source_call"] = 1
    with pytest.raises(AssertionError):
        detailed(doc, wrong)
    batch = str(Path(first["run_dir"]) / "batch.pt")
    repeated = run(cfg, graph=Graph(graph.root, graph.end, fixed=batch))
    assert repeated["canvas"]["environment_steps"] == 0
    assert repeated["history"][0]["loss"] == step["loss"]
    a, b = [torch.load(x["checkpoint"], weights_only=True) for x in (first, repeated)]
    for key in ("modules", "optim"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_frozen_shared_dynamics_remain_differentiable(tmp_path):
    g = controller()
    policy = g.nodes["policy"]
    # A frozen linear transition still propagates derivatives to its inputs.
    plant = op("RLLayer", "plant", x=policy["out"])
    plant.params.update(kind="linear", width=4, freeze=True)
    call = op("RLCall", "simulate", model=plant["model"], x=policy["out"])
    g.nodes["physics"].inputs["b"] = call["out"]
    cfg = Config(env_id="CartPole-v1", eval_steps=0, output=str(tmp_path))
    result = run(cfg, graph=Graph(g.root, g.end))
    step = result["history"][0]["steps"][0]
    assert step["action_grad"] > 0
    assert step["delta"]["plant"] == 0 and step["delta"]["policy"] > 0


def test_minibatches_retain_horizon_and_tail(tmp_path):
    graph = controller()
    graph.end.node.params.update(minibatch_envs=2, repeats=2)
    cfg = Config(env_id="CartPole-v1", eval_steps=0, num_envs=5, output=str(tmp_path))
    result = run(cfg, graph=graph)
    steps = result["history"][0]["steps"]
    assert [(s["epoch"], s["minibatch"], s["environments"]) for s in steps] == [
        (i, j, size) for i in [1, 2] for j, size in enumerate([2, 2, 1], 1)
    ]
    detailed(exported(graph), result["canvas"])
    states = [
        x["shape"]
        for x in result["canvas"]["trace"]
        if x["node"] == "loop" and x["port"] == "states"
    ]
    assert states == [[b, 4, 3, 4] for b in (2, 2, 1)] * 2
