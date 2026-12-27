"""Measure shared gate calls and both recurrent outputs, including nested fields."""

from copy import deepcopy

import pytest

from check_execution import detailed
from flowrl import Config, run
from flowrl.canvas import Graph, Op
from test_canvas import simple
from test_custom_memory import gate_pair
from test_trace_contract import exported


def nested_fields(doc):
    """Wrap one field node in a named editor instance with aliased ports."""
    nodes = doc["nodes"]
    fields = next(n for n in nodes if n["id"] == "gate/f")
    nodes.remove(fields)
    nodes.append({"type": "subgraph:body", "id": "gate"})
    outputs = {}
    for edge in doc["edges"]:
        if edge["source"] == "gate/f":
            port = edge["sourceHandle"]
            alias = "field_" + port
            edge.update(source="gate", sourceHandle=alias)
            outputs[port] = dict(port=alias, innerNode="f", innerPort=port)
    doc["subgraphs"] = [
        dict(
            id="body",
            nodes=[dict(fields, id="f")],
            edges=[],
            interface=dict(inputs=[], outputs=list(outputs.values())),
        )
    ]


@pytest.mark.parametrize("kind", ["RLDelay", "RLLSTM", "RLGRU"])
def test_recurrent_port_coverage(tmp_path, kind):
    base, trunk, *_ = simple()
    # More than 16 gate calls, still below the global 2048-port trace budget for LSTM.
    steps = 9
    base.sample.params.update(steps=steps, updates=1)
    p = dict(initial=0.0, hidden=4, bptt=2, sequence=0)
    inputs = {"x": trunk.inputs["x"]}
    if kind == "RLLSTM":
        p["layers"] = 2
        inputs["cell"], inputs["cell_c"] = gate_pair()
    elif kind == "RLGRU":
        p["layers"] = 2
        fields = Op("fields", "RLGRUFields", {}, {})
        inputs["cell"] = Op(
            "sum_gates",
            "RLMath",
            dict(a=fields["prev"], b=fields["inn"]),
            dict(op="add"),
        )["out"]
    rec = Op("rec", kind, inputs, p)
    trunk.inputs["x"] = rec["y"]
    g = Graph(base.root, base.end)
    if kind != "RLDelay":
        g.nodes["fields"].id = "gate/f"
        g = Graph(base.root, base.end)
    doc = exported(g)
    if kind != "RLDelay":
        nested_fields(doc)
    cfg = Config(
        env_id="CartPole-v1", steps=steps, updates=1, output=str(tmp_path), eval_steps=0
    )
    result = run(cfg, graph=g)["canvas"]
    assert result["dropped"] == 0
    assert detailed(doc, result)["reads"] == len(result["reads"])
    missing = deepcopy(result)
    missing["trace"].remove(next(t for t in missing["trace"] if t["port"] == "h_out"))
    with pytest.raises(AssertionError):
        detailed(doc, missing)
    if kind != "RLDelay":
        key = "cell_c" if kind == "RLLSTM" else "cell"
        reads = [
            r for r in result["reads"] if r["input"] == key and r["phase"] == "learn"
        ]
        assert [r["source_call"] for r in reads] == list(range(1, 2 * steps + 1))
        for phase in ("collect", "bootstrap"):
            axes = {(r["time"], r["layer"]) for r in result["trace"]
                    if r["node"] == "gate/f" and r["phase"] == phase}
            assert axes == {(t, layer) for t in range(steps) for layer in (0, 1)}
        swapped = deepcopy(result)
        next(t for t in swapped["trace"] if t["node"] == "gate/f")["layer"] ^= 1
        with pytest.raises(AssertionError, match="循环步或层号"):
            detailed(doc, swapped)
        assert all(r["call"] == 1 for r in reads)
        missing = deepcopy(result)
        missing["reads"].remove(reads[-1])
        with pytest.raises(AssertionError):
            detailed(doc, missing)
        reads[-1]["source_call"] = 1
        with pytest.raises(AssertionError):
            detailed(doc, result)


def test_all_gate_frames_share_one_gradient_budget(tmp_path, monkeypatch):
    from flowrl.canvas import _EdgeViews
    import torch

    base, trunk, *_ = simple()
    h, c = gate_pair()
    rec = Op(
        "rec",
        "RLLSTM",
        dict(x=trunk.inputs["x"], cell=h, cell_c=c),
        dict(initial=0.0, hidden=4, layers=2, bptt=2, sequence=0),
    )
    trunk.inputs["x"] = rec["y"]
    graph = Graph(base.root, base.end)
    cfg = Config(
        env_id="CartPole-v1", steps=4, updates=1, eval_steps=0, output=str(tmp_path)
    )
    full = run(cfg, graph=graph)
    reference = full["history"][0]["steps"][0]
    assert not reference["edge_gradients_partial"]
    assert _EdgeViews.max_count == 512 and _EdgeViews.max_bytes == 64 * 1024 * 1024
    expected = torch.load(full["checkpoint"], weights_only=True)
    for attr, limit in (("max_count", 13), ("max_bytes", 64)):
        with monkeypatch.context() as patch:
            patch.setattr(_EdgeViews, attr, limit)
            limited = run(cfg, graph=graph)
        step = limited["history"][0]["steps"][0]
        assert step["edge_gradients_partial"] and step["edge_gradients_dropped"] > 0
        assert len(step["edge_gradients"]) + step["edge_gradients_dropped"] == len(
            reference["edge_gradients"]
        )
        if attr == "max_count":
            assert len(step["edge_gradients"]) == limit
        else:
            assert step["edge_gradients_bytes"] <= limit
        changed = torch.load(limited["checkpoint"], weights_only=True)
        torch.testing.assert_close(expected["modules"], changed["modules"])
