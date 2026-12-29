"""Named reward operations compile into the existing atomic human review."""

import json
from copy import deepcopy

import pytest
from test_canvas_plan import snapshot

from flowrl_mcp.canvas_plan import PlanError, plan
from flowrl_mcp.canvas_schema import CanvasSnapshot

TERM = {"name": "净空.margin", "weight": -0.25, "source": "next/lidar/clearance"}
META = {
    TERM["source"]: {
        "shape": [3, 1],
        "unit": "m",
        "available": True,
        "reward_allowed": True,
        "missing_count": 0,
        "nonfinite_count": 0,
    }
}


def fixture(terms=(TERM,)):
    raw = snapshot().model_dump(exclude_unset=True)
    node = raw["nodes"][-1]
    node.update(
        type="FlowRLReward",
        inputs=[{"name": "signal", "data_type": "ANY"}],
        outputs=[{"name": "reward_fn", "data_type": "ANY"}],
        fields={"base_weight": 1},
    )
    if terms is not None:
        node["reward_terms"] = list(terms)
    return raw


def edit(*items, **kwargs):
    return dict(op="reward_edit", node_id="plugin", edits=list(items), **kwargs)


def times_two(**kwargs):
    return dict(
        op="multiply_field",
        node_id="plugin",
        field="reward_terms.净空.margin.weight",
        factor=2,
        **kwargs,
    )


def decoded(operation):
    assert operation["op"] == "set_params"
    assert operation.keys() == {"node_id", "op", "params"}
    assert operation["params"].keys() == {"reward_terms"}
    return json.loads(operation["params"]["reward_terms"])


def test_dotted_name_and_mixed_transform_edits_are_private_and_ordered():
    snap = CanvasSnapshot.model_validate(fixture())
    ops = [
        times_two(metadata=META),
        edit({"action": "set", "name": TERM["name"], "op": "tanh"}, metadata=META),
        edit({"action": "add", "name": "bonus", "source": "env_reward", "weight": 0.3}),
        edit({"action": "remove", "name": "bonus"}),
        {**times_two(), "field": "base_weight"},
    ]
    before = deepcopy((snap, ops))
    result = plan(snap, ops)
    assert (snap, ops) == before
    a, b, c, d, e = result["operations"]
    assert decoded(a) == [{**TERM, "weight": -0.5}]
    assert decoded(b) == [{**TERM, "weight": -0.5, "op": "tanh"}]
    assert decoded(c)[1] == {"name": "bonus", "source": "env_reward", "weight": 0.3}
    assert decoded(d) == decoded(b)
    assert e["params"] == {"base_weight": 2}
    assert "-0.25" in result["diff"][0] and "-0.5" in result["diff"][0]
    assert "metadata" not in json.dumps(result) and "shape" not in json.dumps(result)
    assert len(result["warnings"]) == 1 and "未经快照验证" in result["warnings"][0]


def test_reward_with_prior_ref_and_known_snapshot_or_explicit_unit():
    add = {"op": "add_node", "node_type": "FlowRLReward", "ref": "reward"}
    item = dict(action="add", **TERM)
    with pytest.raises(PlanError, match="unit"):
        plan(snapshot(), [add, {**edit(item), "node_id": "reward"}])
    checked = plan(
        snapshot(), [add, {**edit(item, metadata=META), "node_id": "reward"}]
    )
    assert not checked["warnings"]
    assert decoded(checked["operations"][1]) == [TERM]
    result = plan(
        snapshot(),
        [
            add,
            {**edit(dict(item, unit="m")), "node_id": "reward"},
            {
                **edit({"action": "multiply", "name": TERM["name"], "factor": 2}),
                "node_id": "reward",
            },
        ],
    )
    assert result["warnings"] and decoded(result["operations"][-1]) == [
        {**TERM, "weight": -0.5}
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {"reward_allowed": False},
        {"unit": "s"},
        {"missing_count": 1},
        {"shape": [3, 2]},
        {"available": False},
        {"nonfinite_count": 1},
    ],
)
def test_metadata_is_checked_before_any_native_operation(bad):
    meta = {TERM["source"]: {**META[TERM["source"]], **bad}}
    snap = CanvasSnapshot.model_validate(fixture())
    before = deepcopy(snap)
    with pytest.raises(PlanError):
        plan(
            snap,
            [
                times_two(),
                edit(
                    {"action": "set", "name": TERM["name"], "op": "tanh", "unit": "m"},
                    metadata=meta,
                ),
            ],
        )
    assert snap == before


def test_unreadable_reward_is_never_overwritten_and_signal_conflicts_are_atomic():
    invalid = CanvasSnapshot.model_validate(fixture(None))
    for op in (
        times_two(),
        edit(dict(action="add", **TERM, unit="m")),
        {"op": "set_params", "node_id": "plugin", "params": {"reward_terms": "[]"}},
    ):
        with pytest.raises(PlanError, match="reward_terms"):
            plan(invalid, [op])
    snap = CanvasSnapshot.model_validate(fixture([]))
    feed = {"op": "add_node", "ref": "feed", "node_type": "FlowRLEnvData"}
    wire = {
        "op": "connect",
        "source": "feed",
        "source_handle": "signal",
        "target": "plugin",
        "target_handle": "signal",
    }
    add = edit(dict(action="add", **TERM, unit="m"))
    with pytest.raises(PlanError, match="signal"):
        plan(snap, [feed, wire, add])
    assert (
        len(plan(snap, [feed, wire, {**wire, "op": "remove_edge"}, add])["operations"])
        == 4
    )


def test_only_registered_public_declarations_reach_the_canvas():
    for bad in (
        dict(TERM, source="next/../../credentials"),
        dict(TERM, subtract="info/private"),
        dict(TERM, name="ghp_abcdefghijk"),
        dict(TERM, code="hidden"),
    ):
        with pytest.raises(ValueError):
            CanvasSnapshot.model_validate(fixture([bad]))
    raw = fixture()
    with pytest.raises(ValueError):
        CanvasSnapshot.model_validate(raw, context={"registered": {"RLLayer"}})
    raw["nodes"][-1]["type"] = "PythonScript"
    with pytest.raises(ValueError):
        CanvasSnapshot.model_validate(raw)


def replacement(terms):
    return {
        "op": "set_params",
        "node_id": "plugin",
        "params": {"reward_terms": json.dumps(terms, ensure_ascii=False)},
    }


@pytest.mark.parametrize("unit", [None, "m/s"])
def test_raw_replacement_cannot_bypass_units_in_mixed_review(monkeypatch, unit):
    from types import SimpleNamespace

    from flowrl_mcp import environment

    raw = fixture()
    snap = CanvasSnapshot.model_validate(raw)
    client = SimpleNamespace(inspect=lambda: {"canvas_id": "x", **raw})
    key = "provider/speed"
    metadata = {**META, key: {**META[TERM["source"]], "unit": unit}}
    monkeypatch.setattr(environment, "metadata", lambda *_: metadata)
    new = {"name": "bonus", "source": key, "subtract": TERM["source"], "weight": 1}
    for op in [edit({"action": "add", **new}), replacement([new])]:
        with pytest.raises(ValueError, match="单位"):
            checked = environment.for_canvas(
                object(), client, "x", snap.revision, [times_two(), op], "tiny"
            )
            plan(snap, checked)
    assert raw == fixture()


def test_raw_unverified_dynamic_field_is_visible_before_review():
    item = {"name": "margin", "source": "provider/clearance", "weight": -2}
    result = plan(CanvasSnapshot.model_validate(fixture()), [replacement([item])])
    assert any(item["source"] in s and "未经快照验证" in s for s in result["warnings"])


@pytest.mark.parametrize("weight", [2**53, -1e20])
def test_raw_weight_must_fit_published_canvas_numbers(weight):
    invalid = [{**TERM, "weight": weight}]
    snap = CanvasSnapshot.model_validate(fixture())
    for op in [
        replacement(invalid),
        {
            "op": "add_node",
            "ref": "new",
            "node_type": "FlowRLReward",
            "params": replacement(invalid)["params"],
        },
    ]:
        with pytest.raises(PlanError):
            plan(snap, [op])
    with pytest.raises(ValueError):
        CanvasSnapshot.model_validate(fixture(invalid))


def test_raw_mapping_without_a_unit_must_use_a_named_review_edit():
    snap = CanvasSnapshot.model_validate(fixture())
    for source in ("observation", "provider/distance"):
        raw = {**TERM, "source": source, "op": "tanh", "index": 1}
        with pytest.raises(PlanError, match="unit"):
            plan(snap, [replacement([raw])])
