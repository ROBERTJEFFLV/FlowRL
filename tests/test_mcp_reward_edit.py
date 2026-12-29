"""Synthetic reward declarations and isolated JSON exports, without script execution."""

import json
from copy import deepcopy

import pytest

from flowrl_mcp import graphs, runtime
from flowrl_mcp.reward_edit import edit_terms
from flowrl_mcp.workspace import Workspace
from tools.graph_patch import digest

SOURCE = "provider/sensor/clearance"
TERM = {"name": "净空", "source": SOURCE, "weight": -0.08}
DOUBLE = {"action": "multiply", "name": "净空", "factor": 2}
TANH = {"action": "set", "name": "净空", "op": "tanh", "scale": 2}
ADD = {"action": "add", "name": "升高", "source": SOURCE, "weight": 0.1}
ROW = {"shape": [2, 1], "unit": "m", "reward_allowed": True, "available": True}
META = {SOURCE: ROW}


def test_named_edits_preserve_other_fields_and_leave_inputs_untouched():
    old = [{**TERM, "offset": 1, "scale": 0.5}]
    original = deepcopy(old)
    terms, warnings = edit_terms(json.dumps(old), [DOUBLE], META)
    assert terms == [{**old[0], "weight": -0.16}] and not warnings
    terms, warnings = edit_terms(terms, [TANH, ADD], META)
    assert terms == [
        {**old[0], "weight": -0.16, "op": "tanh", "scale": 2},
        {"name": "升高", "source": SOURCE, "weight": 0.1},
    ]
    assert not warnings
    left, _ = edit_terms(terms, [{"name": "净空", "action": "remove"}], META)
    assert left == terms[1:]
    assert old == original


def test_no_snapshot_explains_uncertainty_unit_is_never_persisted():
    for edit in (ADD, TANH):
        with pytest.raises(ValueError, match="单位"):
            edit_terms([TERM], [edit])
        with pytest.raises(ValueError, match="单位"):
            edit_terms([TERM], [edit], {SOURCE: {**ROW, "unit": None}})
        terms, warnings = edit_terms([TERM], [{**edit, "unit": "m"}])
        assert all("unit" not in t for t in terms)
        assert len(warnings) == 1 and SOURCE in warnings[0] and "未" in warnings[0]
    terms, warnings = edit_terms([TERM], [DOUBLE])
    assert terms[0]["weight"] == -0.16 and warnings
    static, warnings = edit_terms([], [{**ADD, "source": "env_reward"}])
    assert static[0]["source"] == "env_reward" and not warnings


@pytest.mark.parametrize(
    "edit",
    [
        {},
        {"action": "add", "name": "无权重", "source": SOURCE},
        {"action": "add", "name": "净空", "source": SOURCE, "weight": 1},
        {"action": "other", "name": "净空"},
        {"action": "set", "name": "净空"},
        {"action": "remove", "name": "净空", "code": "PRIVATE"},
        {"action": "multiply", "name": "净空"},
        {**DOUBLE, "name": "missing"},
        {**DOUBLE, "factor": False},
        {**DOUBLE, "factor": float("nan")},
        {**DOUBLE, "factor": 10**2000},
        {**DOUBLE, "weight": 2},
        {**ADD, "weight": float("inf")},
        {**ADD, "weight": 1e100},
        {**ADD, "source": "provider/token"},
        {**ADD, "source": "eval('PRIVATE')"},
        {**ADD, "unit": "../PRIVATE"},
        {**ADD, "unit": "cm"},
        {**TANH, "code": "PRIVATE"},
        {**TANH, "index": 1},
        {**TANH, "index": -1},
        {**TANH, "scale": 0},
        {**TANH, "subtract": "reset/clearance"},
    ],
)
def test_bad_edits_fail_atomically_without_echoing_private_text(edit):
    terms = [{**TERM}]
    with pytest.raises(ValueError) as exc:
        edit_terms(terms, [edit], META)
    assert "PRIVATE" not in str(exc.value)
    assert terms == [TERM]


@pytest.mark.parametrize("edits", [None, [], [TANH, DOUBLE], [ADD] * 33, [ADD, ADD]])
def test_batch_size_and_uniqueness(edits):
    with pytest.raises(ValueError):
        edit_terms([TERM], edits, META)


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {SOURCE: {"shape": [2], "unit": "m"}},
        {SOURCE: {**ROW, "available": False}},
        {SOURCE: {**ROW, "reward_allowed": False}},
        {SOURCE: {**ROW, "shape": [2, 3]}},
        {SOURCE: {**ROW, "shape": [2, 1, 2]}},
        {SOURCE: {**ROW, "shape": [0]}},
        {SOURCE: {**ROW, "missing_count": 1}},
        {SOURCE: {**ROW, "nonfinite_count": 1}},
    ],
)
def test_snapshot_requires_permission_presence_finite_values_and_valid_index(metadata):
    with pytest.raises(ValueError):
        edit_terms([TERM], [DOUBLE], metadata)


def test_vector_and_subtract_source_are_checked_together():
    other = "state/clearance"
    edit = {**ADD, "index": 1, "subtract": other}
    meta = {SOURCE: {**ROW, "shape": [2, 2]}, other: ROW}
    result, warnings = edit_terms([], [edit], meta)
    assert not warnings and result[0]["subtract"] == other
    for invalid in ({"unit": "ft"}, {"shape": [3]}, {"reward_allowed": False}):
        with pytest.raises(ValueError):
            edit_terms([], [edit], {**meta, other: {**ROW, **invalid}})


@pytest.fixture
def export(tmp_path, monkeypatch):
    doc = {
        "nodes": [
            {
                "id": "r",
                "type": "FlowRLReward",
                "data": {"params": {"reward_terms": json.dumps([TERM]), "base_weight": 0.4}},
            },
            {"id": "s", "type": "PythonScript", "data": {"params": {"code": "PRIVATE"}}},
        ],
        "edges": [
            {"source": "s", "sourceHandle": "out1", "target": "r", "targetHandle": "formula"}
        ],
    }
    path = tmp_path / "试验.json"
    path.write_text(json.dumps(doc, indent=2) + "\n")
    checked = []

    def check(body, *, execute=False):
        assert not execute
        checked.append(body)
        return {"ok": True}

    monkeypatch.setattr(runtime, "invoke", check)
    return path, checked


def test_readonly_and_stale_preview_cannot_commit(export):
    path, checked = export
    raw = path.read_bytes()
    ws = Workspace(path.parent)
    result = ws.preview_reward(path.name, digest(raw), "r", [DOUBLE])
    assert result["warnings"] and "plan_id" not in result and not result["written"]
    assert "PRIVATE" not in json.dumps(result)
    assert checked and checked[0] != raw
    assert path.read_bytes() == raw
    with pytest.raises(ValueError, match="Stale"):
        ws.preview_reward(path.name, "stale", "r", [DOUBLE])
    with pytest.raises(ValueError, match="FlowRLReward"):
        ws.preview_reward(path.name, digest(raw), "s", [DOUBLE])
    with pytest.raises(ValueError):
        ws.commit("bad")
    with pytest.raises(ValueError):
        ws.preview(path.name, [{"node": "r", "key": "reward_terms", "value": "[]"}])
    assert len(checked) == 1


def test_write_revalidates_one_use_commit_exact_undo_and_preserves_bytes(export, monkeypatch):
    path, checked = export
    raw = path.read_bytes()
    ws = Workspace(path.parent, write=True)
    preview = ws.preview_reward(path.name, digest(raw), "r", [TANH, ADD], META)
    token = preview["plan_id"]
    assert not preview["warnings"] and not preview["written"]
    assert path.read_bytes() == raw
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="Stale"):
        ws.commit(token)
    path.write_bytes(raw)
    result = ws.commit(token)
    assert result["written"] and result["current"] == digest(path.read_bytes())
    assert checked == [path.read_bytes()] * 2
    assert path.read_bytes().endswith(raw[raw.index(b'"base_weight"') :])
    row = graphs.inspect_graph(json.loads(path.read_bytes()), "r")["nodes"][0]
    assert row["reward_terms_editable"] and row["reward_terms"] == preview["changes"][0]["new"]
    with pytest.raises(ValueError):
        ws.commit(token)
    ws.commit(result["undo_id"], undo=True)
    assert path.read_bytes() == raw
    with pytest.raises(ValueError):
        ws.commit(result["undo_id"], undo=True)
    monkeypatch.setattr(runtime, "invoke", lambda raw: {"ok": False})
    assert "plan_id" not in ws.preview_reward(path.name, digest(raw), "r", [DOUBLE])


def test_noop_signal_conflict_missing_or_malformed_declaration(export):
    path, checked = export
    raw = path.read_bytes()
    ws = Workspace(path.parent, write=True)
    result = ws.preview_reward(path.name, digest(raw), "r", [{**DOUBLE, "factor": 1}])
    assert not result["changes"] and "plan_id" not in result
    assert checked == [raw]
    doc = json.loads(raw)
    doc["edges"][0]["targetHandle"] = "signal"
    assert graphs.inspect_graph(doc, "r")["nodes"][0]["signal_connected"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="signal"):
        ws.preview_reward(path.name, digest(path.read_bytes()), "r", [DOUBLE])
    params = doc["nodes"][0]["data"]["params"]
    params["reward_terms"] = "PRIVATE"
    summary = graphs.inspect_graph(doc)
    assert "PRIVATE" not in json.dumps(summary) and summary["nodes"][0]["reward_terms_invalid"]
    del params["reward_terms"]
    assert not graphs.inspect_graph(doc, "r")["nodes"][0]["reward_terms_editable"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="原生编辑器"):
        ws.preview_reward(path.name, digest(path.read_bytes()), "r", [ADD], META)
    assert checked == [raw]


@pytest.mark.parametrize("prefix", ["ghp_", "sk-", "github_pat_"])
@pytest.mark.parametrize("field", ["name", "source", "subtract"])
def test_credential_like_text_is_opaque_in_inspection_errors_and_previews(prefix, field):
    marker = prefix + "x" * 16
    value = marker if field == "name" else f"info/{marker}"
    terms = [{**TERM, field: value}]
    doc = {
        "nodes": [
            {
                "id": "r",
                "type": "FlowRLReward",
                "data": {"params": {"reward_terms": json.dumps(terms)}},
            }
        ],
        "edges": [],
    }
    row = graphs.inspect_graph(doc)["nodes"][0]
    assert row["reward_terms_invalid"] and marker not in json.dumps(row)
    with pytest.raises(ValueError) as exc:
        edit_terms([], [{"action": "add", **terms[0]}])
    assert marker not in str(exc.value)


@pytest.mark.parametrize("key", ["observation", "next_observation", "action", "target"])
def test_physical_columns_have_no_implied_unit(key):
    edit = {**ADD, "source": key, "index": 1, "op": "tanh"}
    catalog = {key: {**ROW, "unit": None, "shape": [2, 3]}}
    for metadata in (catalog, None):
        with pytest.raises(ValueError, match="unit"):
            edit_terms([], [edit], metadata)
        result, _ = edit_terms([], [{**edit, "unit": "m"}], metadata)
        assert "unit" not in result[0]
        updated, _ = edit_terms(result, [{**DOUBLE, "name": edit["name"]}], metadata)
        assert updated[0]["weight"] == 2 * edit["weight"]


def test_subtract_physical_column_needs_confirmed_unit_too():
    metadata = {**META, "action": {**ROW, "unit": None}}
    with pytest.raises(ValueError, match="unit"):
        edit_terms([], [{**ADD, "subtract": "action"}], metadata)
    with pytest.raises(ValueError, match="单位"):
        edit_terms([], [{**ADD, "subtract": "action", "unit": "rad/s"}], metadata)


@pytest.mark.parametrize("unit", ["N/A", "-", ".", "UNKNOWN"])
def test_unit_placeholder_never_counts_as_confirmation(unit):
    with pytest.raises(ValueError, match="unit"):
        edit_terms([], [{**ADD, "unit": unit}])
