"""Static fixtures only. No sampler, environment, script, or model is instantiated."""

import json
from copy import deepcopy

import pytest

from flowrl.preflight import findings

TERM = {"name": "clearance", "source": "next/sensor/clearance", "weight": -0.25, "op": "tanh"}


def node(key, kind, **params):
    return {"id": key, "type": kind, "data": {"params": params}}


def edge(src, out, dest, port):
    return {"source": src, "sourceHandle": out, "target": dest, "targetHandle": port}


def check(*, signal=None, links=(), **reward):
    # Deliberately put the consumers before their providers.
    nodes = [
        node("run", "FlowRLRun"),
        node("reward", "FlowRLReward", **reward),
        node("script", "PythonScript", code="raise AssertionError('never evaluate')"),
        node("data", "FlowRLEnvData", **(signal or {})),
        node("env", "FlowRLEnv"),
        node("draft", "FlowRLReward", reward_terms="malformed draft"),
    ]
    edges = [
        edge("reward", "reward_fn", "run", "reward_fn"),
        edge("script", "out1", "reward", "formula"),
        edge("env", "env", "data", "env"),
        edge("data", "env", "run", "env"),
        *links,
    ]
    if signal is not None:
        edges.append(edge("data", "signal", "reward", "signal"))
    before = deepcopy((nodes, edges))
    issues = findings(nodes, edges, executable={"run"})
    assert (nodes, edges) == before
    return issues


def test_legacy_formula_and_dynamic_declarations_need_no_live_values():
    assert not check()
    assert not check(signal={})
    assert not check(signal=dict(TERM, index=-1, subtract="0.2"), reward_terms="[]")
    assert not check(reward_terms=json.dumps([TERM]))
    assert not check(reward_terms=[dict(TERM, index=3, subtract="state/sensor/clearance")])


@pytest.mark.parametrize(
    "value",
    [
        "[",
        "{}",
        [TERM, TERM],
        [dict(TERM, name=f"t{i}") for i in range(33)],
        [dict(TERM, source="next/sensor/clearance * 2")],
        [dict(TERM, source="reset_info/clearance")],
        [dict(TERM, weight=float("nan"))],
        [dict(TERM, index=-1)],
        [dict(TERM, op="eval")],
    ],
)
def test_invalid_array_points_to_reward_field(value):
    (issue,) = check(reward_terms=value)
    assert issue["code"] == "flowrl_reward_terms"
    assert issue["node_id"] == "reward" and issue["port"] == "reward_terms"
    assert issue["detail"] and issue["suggestion"]


@pytest.mark.parametrize("params", [{"scale": 0}, {"index": -2}, {"subtract": "a + b"}])
def test_invalid_signal_reported_once_at_its_source(params):
    (issue,) = check(signal=params)
    assert issue["code"] == "flowrl_reward_signal"
    assert issue["node_id"] == "data" and issue["port"] == "signal"


def test_connected_signal_requires_empty_terms_and_both_exact_handles():
    (conflict,) = check(signal={}, reward_terms=json.dumps([TERM]))
    assert conflict["code"] == "flowrl_reward_signal"
    assert conflict["node_id"] == "reward" and conflict["port"] == "signal"
    assert conflict["source"] == "data.signal"
    assert "[]" in conflict["suggestion"]
    for link in (
        edge("data", "env", "reward", "signal"),
        edge("script", "out1", "reward", "signal"),
        edge("data", "signal", "run", "reference"),
    ):
        (issue,) = check(links=[link])
        assert issue["code"] == "flowrl_reward_signal"
        assert issue["node_id"] == link["target"] and issue["port"] == link["targetHandle"]
        assert issue["source"] == f"{link['source']}.{link['sourceHandle']}"


def test_script_context_permission_is_explicit_and_boolean():
    assert not check(reward_context=True)
    assert not check(reward_context=False)
    for value in ("false", 1, None):
        (issue,) = check(reward_context=value)
        assert issue["code"] == "flowrl_reward_context"
        assert issue["node_id"] == "reward" and issue["port"] == "reward_context"
