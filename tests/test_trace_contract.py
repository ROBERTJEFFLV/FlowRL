"""Trace links, replay provenance, and read-only replay against actual CPU runs."""

from copy import deepcopy

import pytest
import torch
from check_execution import detailed
from test_canvas import op, simple

from flowrl import Config, run
from flowrl.canvas import CanvasLearner, Graph, Ref


def test_masked_trace_preserves_sample_coordinates_and_port_values():
    from collections import Counter
    from types import SimpleNamespace
    import torch
    from tensordict import TensorDict

    graph = SimpleNamespace(inspect=True, audit="full", limit=1, replay=True)
    learner = SimpleNamespace(calls=Counter(), graph=graph, version=0, invocation=1, trace=[], seen=set())
    x = torch.tensor([[1., float("nan")], [2., 3.]])
    td = TensorDict(
        {"_flowrl_valid": x.isfinite(), "env_id": torch.tensor([[8,8],[9,9]]),
         "replay_index": torch.tensor([[4,5],[6,7]]), "step_id": torch.tensor([[2,3],[4,5]])},
        [2,2],
    )
    inputs = op("RLInput", "inputs")
    CanvasLearner.record(learner, inputs, {"vector": x, "critic": -x}, "learn", td)
    for row, sign in zip(learner.trace, (1, -1), strict=True):
        assert row["valid_steps"] == 3 and row["step_id"] == [2,4,5]
        assert [s["values"] for s in row["samples"]] == [[sign], [2*sign], [3*sign]]
        assert [(s["sample_index"], s["time"], s["env"], s["replay_index"]) for s in row["samples"]] == [
            (0,0,8,4), (1,0,9,6), (1,1,9,7)
        ]
    for invalid in (float("inf"), float("-inf"), float("nan")):
        x[0, 0] = invalid
        with pytest.raises(FloatingPointError, match="inputs.vector"):
            CanvasLearner.record(learner, inputs, {"vector": x}, "learn", td)


def exported(graph):
    """Minimal shape of an editor export for these programmatically wired tests."""
    nodes, edges = [], []

    def add(kind, name, inputs, params):
        nodes.append(dict(type=kind, id=name, data=dict(params=params)))
        for key, ref in inputs.items():
            if isinstance(ref, Ref):
                edges.append(
                    dict(
                        source=ref.node.id,
                        sourceHandle=ref.port,
                        target=name,
                        targetHandle=key,
                    )
                )

    for node in graph.nodes.values():
        add(node.kind, node.id, node.inputs, node.params)
    add("FlowRLRun", "run", dict(rollout=graph.root, optimize=graph.end), {})
    return dict(nodes=nodes, edges=edges)


def test_exact_cross_phase_links(tmp_path):
    cfg = Config(
        env_id="CartPole-v1", steps=4, updates=1, eval_steps=0, output=str(tmp_path)
    )
    graph, *_ = simple()
    graph.sample.params.update(steps=cfg.steps, updates=1)
    graph.end.node.params["repeats"] = 2
    doc = exported(graph)
    actual = run(cfg, graph=graph)["canvas"]
    assert detailed(doc, actual)["trace_schema"] == 2
    reads = actual["reads"]
    assert [
        r["call"]
        for r in reads
        if r["phase"] == "bootstrap" and r["target"] == graph.sample.id
    ] == [1, 2, 3, 4]
    assert [
        (r["target_phase"], r["call"], r["version"])
        for r in reads
        if r["target"] == "opt"
    ] == [("update", 1, 0), ("update", 2, 1)]
    for attr, val in (("call", -999), ("source_call", 2), ("target_phase", "learn")):
        changed = deepcopy(actual)
        changed["reads"][0][attr] = val
        with pytest.raises(AssertionError):
            detailed(doc, changed)
    changed = deepcopy(actual)
    changed["trace"] = [t for t in changed["trace"] if t["port"] != "vector"]
    with pytest.raises(AssertionError):
        detailed(doc, changed)
    changed = deepcopy(actual)
    changed["reads"].append(dict(reads[0], version=666))
    with pytest.raises(AssertionError):
        detailed(doc, changed)
    with pytest.raises(AssertionError):
        detailed(doc, dict(actual, dropped=1))


def test_replay_addresses_and_legacy_restore(tmp_path, monkeypatch):
    cfg = Config(
        env_id="CartPole-v1",
        steps=4,
        num_envs=2,
        max_steps=2,
        updates=1,
        eval_steps=0,
        output=str(tmp_path),
    )
    basic, shared, *_ = simple()
    basic.sample.params.update(steps=cfg.steps, updates=1)
    replay = op("RLReplay", "replay", batch=basic.root)
    replay.params.update(capacity=12, size=8)
    loss = op("RLMath", "cost", a=shared["out"])
    loss.params.update(op="mean")
    step = op("RLOptimize", "train", loss=loss["out"])
    graph = Graph(replay["batch"], step["step"])
    learners = []
    update = CanvasLearner.update

    def capture(learner, data, index):
        learners.append((learner, data.clone()))
        return update(learner, data, index)

    monkeypatch.setattr(CanvasLearner, "update", capture)
    actual = run(cfg, graph=graph)["canvas"]
    detailed(exported(graph), actual)
    learner, data = learners[0]
    state = learner.replay_state()
    slots = state["slots"]
    assert slots["env_id"].flatten().tolist() == [0] * 4 + [1] * 4
    assert slots["step_id"].flatten().tolist() == [0, 1, 0, 1] * 2
    rows = [
        t
        for t in actual["trace"]
        if t["phase"] == "learn" and (t["op"] == "RLReplay" or t["port"] == "vector")
    ]
    assert len(rows) == 2 and rows[0]["samples"] == rows[1]["samples"]
    for count in (0, 2):
        trace = [t for t in actual["trace"] if t is not rows[0]] + [rows[0]] * count
        with pytest.raises(AssertionError, match="RLReplay.sample"):
            detailed(exported(graph), dict(actual, trace=trace))
    corrupt = deepcopy(actual)
    next(t for t in corrupt["trace"] if t["op"] == "RLReplay")["samples"][0]["env"] = 99
    with pytest.raises(AssertionError):
        detailed(exported(graph), corrupt)
    for index, sample in enumerate(rows[0]["samples"]):
        slot = sample["replay_index"]
        assert sample["sample_index"] == index
        assert sample["env"] == slot // cfg.steps
        assert sample["step"] == slots["step_id"][slot].item()
        assert sample["episode"] == slots["episode_id"][slot].item()
        assert sample["behavior_version"] == 0
        assert sample["values"] == slots["observation"][slot].tolist()

    for key in ("env_id", "behavior_version"):
        del slots[key]
    learner.buffer = learner._new_replay()
    learner.load_replay(state)
    before = learner.replay_state()
    assert (before["slots"]["env_id"] == -1).all()
    learner.graph.forward = True
    learner.update(data, 0)
    after = learner.replay_state()
    assert before["size"] == after["size"] and before["writer"] == after["writer"]
    torch.testing.assert_close(before["slots"], after["slots"])

    # A single indexed write must not hit a slot twice on GPU.
    graph.replay.params["capacity"] = 3
    ring = learner._new_replay()
    extend = ring.extend

    def store(rows):
        assert len(rows) <= 3
        return extend(rows)

    monkeypatch.setattr(ring, "extend", store)
    learner._sample_replay(ring, data)
    assert ring[:3]["step_id"].flatten().tolist() == [0, 1, 1]
    assert ring.writer.state_dict()["_cursor"] == 2


@pytest.mark.parametrize("size", [0, 3, 7, 8])
def test_detailed_reconstructs_minibatched_policy_checks(tmp_path, size):
    cfg = Config(env_id="TorchRL-Pendulum-v0", num_envs=7, steps=6, updates=1,
                 eval_steps=0, output=str(tmp_path))
    graph, *_ = simple()
    graph.sample.params.update(steps=cfg.steps, updates=1)
    graph.end.node.params.update(minibatch_envs=size, repeats=2)
    graph = Graph(graph.root, graph.end)
    doc = exported(graph)
    actual = run(cfg, graph=graph)["canvas"]
    assert detailed(doc, actual)["reads"] == len(actual["reads"])
    corrupt = deepcopy(actual)
    next(c for c in corrupt["counts"] if c["phase"] == "check")["calls"] += 1
    with pytest.raises(AssertionError, match="调用数"):
        detailed(doc, corrupt)
