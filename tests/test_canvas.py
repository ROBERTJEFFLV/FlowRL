import pytest
import torch

from flowrl.canvas import Op, Graph
from flowrl import Config, run


def op(kind, name, **inputs):
    return Op(name, kind, inputs, {})


def simple():
    x = op("RLInput", "input")
    shared = op("RLLayer", "shared", x=x["vector"])
    actor = op("RLLayer", "actor", x=shared["out"])
    critic = op("RLLayer", "critic", x=shared["out"])
    actor.params["kind"] = "actor"
    critic.params["kind"] = "critic"
    sample = op("RLSample", "rollout", actor=actor["out"], critic=critic["out"])
    clip = op("RLClip", "ppo", batch=sample["batch"])
    total = op("RLSum", "sum", a=clip["policy"], b=clip["value"])
    step = op("RLOptimize", "opt", loss=total["out"])
    return Graph(sample["batch"], step["step"]), shared, critic, total


def test_missing():
    with pytest.raises(ValueError, match="optimize"):
        Graph(op("RLSample", "sample")["batch"], None)


def test_detach(tmp_path):
    graph, shared, critic, total = simple()
    cfg = Config(env_id="CartPole-v1", steps=8, updates=1, output=str(tmp_path))
    a = run(cfg, graph=graph)
    critic.inputs["x"] = op("RLDetach", "cut", x=shared["out"])["out"]
    b = run(cfg, graph=Graph(graph.root, graph.end))
    first, second = [r["history"][0]["steps"][0] for r in (a, b)]
    assert first["loss"] == second["loss"]
    assert first["paths"]["ppo.value"]["shared"] > 0
    assert second["paths"]["ppo.value"]["shared"] is None
    assert first["paths"]["ppo.policy"] == second["paths"]["ppo.policy"]
    assert second["delta"]["critic"] > 0


def test_explicit_weights_and_replay(tmp_path):
    graph, shared, critic, total = simple()
    cfg = Config(
        env_id="CartPole-v1", steps=8, updates=1, output=str(tmp_path), eval_steps=0
    )
    from pathlib import Path

    rows = []
    initial = None
    for factor in [1.0, 0.5, 0.0]:
        scale = op("RLDetach", "scale", x=shared["out"])
        scale.params.update(mode="scale", factor=factor)
        critic.inputs["x"] = scale["out"]
        result = run(
            cfg, graph=Graph(graph.root, graph.end, fixed=str(initial) if rows else "")
        )
        if not rows:
            initial = Path(result["run_dir"]) / "batch.pt"
        else:
            assert result["canvas"]["environment_steps"] == 0
        rows.append(result["history"][0]["steps"][0])
    assert rows[0]["loss"] == rows[1]["loss"] == rows[2]["loss"]
    assert (
        rows[1]["paths"]["ppo.value"]["shared"]
        == rows[0]["paths"]["ppo.value"]["shared"] * 0.5
    )
    assert rows[2]["paths"]["ppo.value"]["shared"] == 0
    critic.params.update(freeze=True)
    critic.inputs["x"] = shared["out"]
    result = run(cfg, graph=Graph(graph.root, graph.end, fixed=str(initial)))
    frozen = result["history"][0]["steps"][0]
    assert frozen["delta"]["critic"] == 0 and frozen["paths"]["ppo.value"]["shared"] > 0


def test_future_input():
    g, s, *_ = simple()
    s.inputs["x"] = op("RLInput", "d")["next"]
    with pytest.raises(ValueError, match="未来"):
        Graph(g.root, g.end)


def test_explicit_binding_is_from_call_site(tmp_path):
    graph, *_ = simple()
    cfg = Config(env_id="CartPole-v1", output=str(tmp_path))
    result = run(cfg, mode="preview", graph=graph)
    assert result["actor_inputs"] == result["critic_inputs"] == 16
    assert result["canvas"]["environment_steps"] == 1
    assert not result["canvas"]["version"]
    assert result["bindings"]["observation"]["consumer"] == "RLInput.vector"


def test_zero_weight_momentum_and_custom_only(tmp_path):
    cfg = Config(env_id="CartPole-v1", output=str(tmp_path), steps=12, updates=1)
    g, shared, critic, total = simple()
    total.params["b"] = 0.0
    r1 = run(cfg, graph=g)
    del total.inputs["b"]
    r2 = run(cfg, graph=Graph(g.root, g.end))
    a, b = [r["history"][0]["steps"][0] for r in (r1, r2)]
    assert a["loss"] == b["loss"]
    assert "ppo.value" in a["paths"] and "ppo.value" not in b["paths"]
    x = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.Adam([x])
    for factor in (1.0, 0.0):
        opt.zero_grad(set_to_none=True)
        prev = x.detach().clone()
        (x * factor).sum().backward()
        opt.step()
        assert not torch.equal(x, prev)
    custom = op("RLFunction", "custom", fn=lambda z: z.square().mean(), a=shared["out"])
    g.end.node.inputs["loss"] = custom["out"]
    result = run(cfg, graph=Graph(g.root, g.end))
    row = result["history"][0]["steps"][0]
    assert row["loss"] == row["terms"]["custom.out"]
    assert all(c["node"] != "ppo" for c in result["canvas"]["counts"])
    g.end.node.inputs["loss"] = op("RLDetach", "stop", x=custom["out"])["out"]
    with pytest.raises(ValueError, match="loss"):
        run(cfg, graph=Graph(g.root, g.end))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replay round-trip")
def test_replay_restores_storage_on_sampling_device(tmp_path):
    from dataclasses import replace
    from pathlib import Path

    g, shared, *_ = simple()
    replay = op("RLReplay", "replay", batch=g.root)
    replay.params.update(capacity=50, size=5)
    cost = op("RLFunction", "custom", fn=lambda a: a.square().mean(), a=shared["out"])
    step = op("RLOptimize", "train", loss=cost["out"])
    graph = Graph(replay["batch"], step["step"])
    cfg = Config(
        device="cuda:0",
        env_id="CartPole-v1",
        steps=6,
        updates=1,
        output=str(tmp_path),
        eval_steps=0,
    )
    first = run(cfg, graph=graph)
    second = run(replace(cfg, checkpoint=first["checkpoint"]), graph=graph)
    assert second["restored_update"] == 1
    state = torch.load(
        Path(second["checkpoint"]), weights_only=True, map_location="cpu"
    )
    assert state["replay"]["size"] == 12
    assert state["replay"]["slots"]["observation"].shape[0] == 12


def test_negative_edges_and_identity(tmp_path):
    g, s, critic, total = simple()
    s.inputs["x"] = critic["out"]
    with pytest.raises(ValueError, match="瞬时环"):
        Graph(g.root, g.end)
    g, s, critic, total = simple()
    group = op("RLParameters", "owners", first=s["model"], second=s["model"])
    g.end.node.inputs["parameters"] = group["group"]
    cfg = Config(env_id="CartPole-v1", steps=8, updates=1, output=str(tmp_path))
    with pytest.raises(ValueError, match="参数重复"):
        run(cfg, graph=Graph(g.root, g.end))
    g.end.node.inputs["parameters"] = critic["model"]
    g.end.node.inputs["loss"] = op(
        "RLFunction", "custom", fn=lambda a: a.square().mean(), a=s["out"]
    )["out"]
    with pytest.raises(ValueError, match="opt.loss"):
        run(cfg, mode="preview", graph=Graph(g.root, g.end))


def test_inspection_is_observational(tmp_path):
    import numpy as np
    import random
    from pathlib import Path

    g, *_ = simple()
    cfg = Config(
        env_id="CartPole-v1", steps=8, updates=1, output=str(tmp_path), eval_steps=0
    )
    a = run(cfg, graph=g)
    b = run(cfg, graph=Graph(g.root, g.end, inspect=False))
    assert b["canvas"]["trace"] == []
    assert a["history"][0]["loss"] == b["history"][0]["loss"]

    def params(report):
        return torch.load(report["checkpoint"], weights_only=True)["modules"]

    torch.testing.assert_close(params(a), params(b), rtol=0, atol=0)
    batch = str(Path(a["run_dir"]) / "batch.pt")
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    previous = (random.getstate(), np.random.get_state()[1], torch.get_rng_state())
    res = run(cfg, graph=Graph(g.root, g.end, batch, backward=True))
    assert not res["checkpoint"] and not res["canvas"]["environment_steps"]
    assert previous[0] == random.getstate()
    assert np.array_equal(previous[1], np.random.get_state()[1])
    assert torch.equal(previous[2], torch.get_rng_state())
