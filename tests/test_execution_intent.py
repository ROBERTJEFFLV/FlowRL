"""Real CPU training and fixed-batch probes of user-visible execution contracts."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from tensordict import TensorDict

from flowrl import Config, run
from flowrl.canvas import CanvasLearner, Frame, Graph
from test_canvas import op, simple


def setting(tmp_path):
    return Config(
        env_id="CartPole-v1", steps=8, updates=1, eval_steps=0, output=str(tmp_path)
    )


@pytest.mark.parametrize("mode", ["preview", "eval"])
def test_execution_artifact_identifies_read_only_run(tmp_path, mode):
    cfg = setting(tmp_path)
    graph, *_ = simple()
    if mode == "eval":
        trained = run(cfg, graph=graph)
        cfg = replace(cfg, checkpoint=trained["checkpoint"], eval_steps=4)
    report = run(cfg, mode=mode, graph=graph)
    dest = Path(report["run_dir"])
    trace = json.loads((dest / "execution.json").read_text())
    assert trace["intent"] == report["canvas"]["intent"] == report["mode"] == mode
    assert not report["history"]
    assert not list(dest.glob("*.pt"))


@pytest.mark.parametrize("mode", ["compare", "forward"])
def test_read_only_never_differentiates_or_steps(tmp_path, monkeypatch, mode):
    cfg = setting(tmp_path)
    graph, shared, _, _ = simple()
    graph.end.node.params["repeats"] = 2
    trained = run(cfg, graph=graph)
    folder = Path(trained["run_dir"])
    original = {p: p.read_bytes() for p in folder.glob("*.pt")}

    def forbidden(*args, **kwargs):
        pytest.fail("a read-only request called backward, autograd.grad or Adam.step")

    monkeypatch.setattr(torch.autograd, "grad", forbidden)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    update = CanvasLearner.update

    def snapshot(learner, data, i):
        def state():
            return dict(
                model={k: v.state_dict() for k, v in learner.nets.items()},
                optimizer={k: v.state_dict() for k, v in learner.optimizers.items()},
                version=learner.version,
            )

        initial = deepcopy(state())
        result = update(learner, data, i)
        torch.testing.assert_close(state(), initial, atol=0, rtol=0)
        return result

    monkeypatch.setattr(CanvasLearner, "update", snapshot)
    if mode == "compare":
        actor = graph.sample.inputs["actor"].node
        actor.inputs["x"] = op(
            "RLFunction", "swap", a=shared["out"], fn=lambda x: x.flip(-1)
        )["out"]
    readonly = Graph(
        graph.root,
        graph.end,
        str(folder / "batch.pt"),
        compare_policy=mode == "compare",
        forward=mode == "forward",
    )
    report = run(cfg, graph=readonly)
    a, b = report["history"][0]["steps"]
    assert a["loss"] == b["loss"] and a["version"] == b["version"] == 0
    assert a["order"] == b["order"] == ["forward"]
    assert report["canvas"]["intent"] == mode and not report["checkpoint"]
    assert not report["canvas"]["environment_steps"]
    assert original == {p: p.read_bytes() for p in folder.glob("*.pt")}


def test_policy_conflict_and_goal_visibility():
    g, shared, critic, _ = simple()
    with pytest.raises(ValueError, match="compare_policy"):
        Graph(g.root, g.end, "old.pt", backward=True, compare_policy=True)
    x = shared.inputs["x"].node
    actor = g.sample.inputs["actor"].node
    shared.inputs["x"] = x["critic"]
    actor.inputs["x"] = op("RLCall", "reuse", x=x["vector"], model=shared["model"])[
        "out"
    ]
    critic.inputs["x"] = op("RLJoin", "with_goal", a=shared["out"], b=x["goal"])["out"]
    graph = Graph(g.root, g.end)
    assert graph.critic_goal and not graph.actor_goal
    actor.inputs["x"] = shared["out"]
    with pytest.raises(ValueError, match="critic"):
        Graph(g.root, g.end)


def test_online_script_cannot_read_future():
    g, shared, *_ = simple()
    fn = op(
        "RLFunction", "center", a=shared.inputs["x"], fn=lambda x: (x - x.mean(), x + 1)
    )
    shared.inputs["x"] = fn["out"]

    class Learner:
        graph = Graph(g.root, g.end)

        def record(self, *args):
            pass

    for last in [2.0, 102.0]:
        x = torch.tensor([[[1.0, 3.0], [last, last + 2]]], requires_grad=True)
        td = TensorDict(
            dict(observation=x, critic_features=x, is_init=x.bool(), goal=x), [1, 2]
        )
        frame = Frame(Learner(), td, "learn")
        first = frame.get(fn["out"])[0, 0]
        torch.testing.assert_close(first, torch.tensor([-1.0, 1.0]))
        torch.testing.assert_close(frame.get(fn["second"]), x + 1)
        first[0].backward()
        assert x.grad[0, 1].count_nonzero() == 0


def test_intermediate_hook_refused_before_writes(tmp_path):
    g, shared, *_ = simple()
    calls = []

    def f(x):
        z = x + 1
        if z.requires_grad:
            z.register_hook(lambda grad: calls.append(1) or grad)
        return z.square().mean()

    g.end.node.inputs["loss"] = op("RLFunction", "bad", a=shared["out"], fn=f)["out"]
    with pytest.raises(ValueError, match="hook"):
        run(setting(tmp_path), graph=Graph(g.root, g.end))
    assert not calls and not list(tmp_path.rglob("latest.pt"))


def test_fanout_gradient_cut_scale_and_reconnect(tmp_path):
    cfg = setting(tmp_path)
    g, shared, critic, _ = simple()
    first = run(cfg, graph=g)
    batch = str(Path(first["run_dir"]) / "batch.pt")

    def stats(report):
        step = report["history"][0]["steps"][0]
        assert not step["edge_gradients_partial"]
        return {r["target"]: r for r in step["edge_gradients"]}

    ref = stats(first)
    assert ref["actor.x"]["norm"] and ref["critic.x"]["norm"]
    for mode, scale, state in [
        ("detach", 0, "无路径"),
        ("scale", 0, "零梯度"),
        ("scale", 0.5, "已求导"),
        ("scale", 1.0, "已求导"),
    ]:
        cut = op("RLDetach", "cut", x=shared["out"])
        cut.params.update(mode=mode, factor=scale)
        critic.inputs["x"] = cut["out"]
        row = stats(run(cfg, graph=Graph(g.root, g.end, batch)))
        assert row["actor.x"] == ref["actor.x"]
        assert row["cut.x"]["state"] == state
        assert row["cut.x"]["norm"] == (
            None if mode == "detach" else scale * ref["critic.x"]["norm"]
        )
    critic.inputs["x"] = shared["out"]
    assert stats(run(cfg, graph=Graph(g.root, g.end, batch))) == ref


def test_learning_mode_is_explicit_and_isolated(tmp_path):
    g, shared, *_ = simple()
    cfg = setting(tmp_path)
    owner = op(
        "RLNetwork",
        "auxnet",
        network=nn.Sequential(nn.BatchNorm1d(16), nn.Dropout(0.2)),
    )
    call = op("RLCall", "call", model=owner["model"], x=shared["out"])
    loss = op("RLFunction", "auxloss", a=call["out"], fn=lambda x: x.square().mean())
    g.end.node.inputs["loss"] = loss["out"]
    for train in (False, True):
        owner.params["train_on_update"] = train
        res = run(cfg, graph=Graph(g.root, g.end))
        saved = torch.load(res["checkpoint"], map_location="cpu", weights_only=True)
        assert int(saved["modules"]["auxnet"]["0.num_batches_tracked"]) == int(train)
        assert not int(owner.inputs["network"][0].num_batches_tracked)
