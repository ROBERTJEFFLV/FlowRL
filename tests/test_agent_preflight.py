"""Graph structure review must never call training or user code."""

import json
from pathlib import Path

import pytest

from flowrl.preflight import findings, unavailable


def p0():
    return json.loads(
        (Path(__file__).resolve().parents[1] / "examples/round2/P0.json").read_text()
    )


def check(doc):
    return findings(doc["nodes"], doc["edges"])


@pytest.mark.parametrize("field", ["next", "reward", "action", "critic"])
def test_illegal_input_and_proposed_fix(field):
    doc = p0()
    original = next(e for e in doc["edges"] if e["sourceHandle"] == "vector")
    original["sourceHandle"] = field
    (problem,) = check(doc)
    assert problem["code"] == (
        "flowrl_privileged" if field == "critic" else "flowrl_future"
    )
    assert problem["head"] == "actor"
    fix = problem["repair"]
    assert original["sourceHandle"] == field == fix["previous"]
    assert original["source"] == fix["source"] and original["target"] == fix["target"]
    original["sourceHandle"] = fix["sourceHandle"]
    assert not check(doc)


def test_missing_shape_and_unknown_dynamic():
    doc = p0()
    doc["edges"] = [e for e in doc["edges"] if e["targetHandle"] != "optimize"]
    (issue,) = check(doc)
    assert issue["code"] == "flowrl_missing"
    assert issue["repair"]["sourceHandle"] == "step"
    doc["edges"].append(issue["repair"])
    enc = next(n for n in doc["nodes"] if n["data"]["params"].get("kind") == "dense")
    enc["data"]["params"]["kind"] = "cnn"
    assert check(doc)[0]["code"] == "flowrl_shape"
    assert unavailable("RLLoopFields", "state") == "future"
    assert unavailable("RLLSTMFields", "prev_c") is None


def test_shared_weights_are_not_privileged_values():
    nodes = [
        dict(id=k, type=t)
        for k, t in [
            ("in", "RLInput"),
            ("critic", "RLLayer"),
            ("call", "RLCall"),
            ("s", "RLSample"),
        ]
    ]
    edges = [
        dict(source=a, sourceHandle=b, target=c, targetHandle=d)
        for a, b, c, d in [
            ("in", "critic", "critic", "x"),
            ("critic", "model", "call", "model"),
            ("in", "vector", "call", "x"),
            ("call", "out", "s", "actor"),
            ("critic", "out", "s", "critic"),
        ]
    ]
    assert not findings(nodes, edges)
    edges[3].update(source="critic")
    assert findings(nodes, edges)[0]["code"] == "flowrl_privileged"


def test_loop_fields_and_known_pendulum_width():
    nodes = [
        dict(id=k, type=t)
        for k, t in (
            ("seed", "RLInput"),
            ("body", "RLLoopFields"),
            ("loop", "RLLoop"),
            ("opt", "RLOptimize"),
            ("control", "RLLayer"),
            ("physics", "RLPendulum"),
        )
    ]
    edges = [
        dict(source=a, sourceHandle=b, target=c, targetHandle=d)
        for a, b, c, d in [
            ("seed", "vector", "loop", "initial"),
            ("body", "state", "loop", "next_state"),
            ("loop", "loss", "opt", "loss"),
            ("control", "out", "physics", "action"),
        ]
    ]
    assert {i["code"] for i in findings(nodes, edges)} == {
        "flowrl_loop_output",
        "flowrl_shape",
    }
    nodes[4]["data"] = {"params": {"kind": "linear", "width": 1}}
    edges.append(
        dict(source="body", sourceHandle="state", target="loop", targetHandle="cost")
    )
    assert not findings(nodes, edges)
    edges[1].update(source="seed", sourceHandle="next")
    assert findings(nodes, edges)[0]["code"] == "flowrl_loop"


def test_executable_run_keeps_policy_ancestors_but_not_detached_drafts():
    doc = p0()
    doc["nodes"].append(dict(id="draft", type="RLMath", data=dict(params=dict(op="add"))))
    edge = next(e for e in doc["edges"] if e["sourceHandle"] == "vector")
    edge["sourceHandle"] = "next"
    active = {n["id"] for n in doc["nodes"] if n["type"] == "FlowRLRun"}
    issues = findings(doc["nodes"], doc["edges"], executable=active)
    assert [i["code"] for i in issues] == ["flowrl_future"]
    assert {i["code"] for i in check(doc)} == {"flowrl_future", "flowrl_operands"}


def test_model_alias_never_evaluates_owner_input_in_policy(tmp_path):
    from flowrl import Config, run
    from flowrl.canvas import Graph
    from test_canvas import op, simple

    graph, shared, critic, total = simple()
    src = shared.inputs["x"].node
    future = op("RLDetach", "future", x=src["next"])
    future.params["mode"] = "detach"
    shared.inputs["x"] = future["out"]
    call = op("RLCall", "current", model=shared["model"], x=src["vector"])
    graph.sample.inputs["actor"].node.inputs["x"] = call["out"]
    critic.inputs["x"] = call["out"]
    plan = Graph(graph.root, graph.end)
    assert shared in plan.online_weights_only and "future" not in plan.nodes
    assert next(n for n in plan.plan if n["id"] == "shared")["inputs"] == {}

    # The same weights can later run on a post-transition observation in loss.
    auxiliary = op("RLMath", "cost", a=shared["out"])
    auxiliary.params["op"] = "mean"
    total.inputs["c"] = auxiliary["out"]
    plan = Graph(graph.root, graph.end)
    assert future in plan.nodes.values() and future not in plan.online
    result = run(
        Config(env_id="CartPole-v1", steps=8, updates=1, eval_steps=0, output=str(tmp_path)),
        graph=plan,
    )
    assert result["history"][0]["steps"][0]["paths"]["cost.out"]["shared"] > 0
    import torch
    signature = torch.load(result["checkpoint"], weights_only=True)["semantics"]
    assert not signature["policy"]["shared"]["inputs"]
    assert signature["training"]["shared"]["inputs"]["x"] == "future.out"

    # Reading an online value must not inherit the exemption of its model.
    critic.inputs["x"] = shared["out"]
    with pytest.raises(ValueError, match="未来"):
        Graph(graph.root, graph.end)
