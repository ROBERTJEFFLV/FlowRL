"""Pure synthetic replay metadata, no training, environment or checkpoint needed."""

import pytest
import torch
from tensordict import TensorDict

from flowrl.checkpoint import _reward_paths, differences

KEY = "provider/scan/clearance"


def test_absent_optional_fields_match_legacy_checkpoint_but_values_still_matter():
    old = {"reward": {"base_weight": 1, "formula": "name"}}
    now = {"reward": {**old["reward"], "reward_terms": [], "reward_context": False}}
    assert not list(differences(old, now))
    assert not list(differences(now, old))
    for field, value in (
        ("reward_context", True),
        ("reward_terms", [{"name": "clearance"}]),
        ("base_weight", 0),
    ):
        changes = list(differences(old, {"reward": {**now["reward"], field: value}}))
        assert len(changes) == 1 and changes[0].startswith("reward." + field)


@pytest.mark.parametrize(
    "key",
    [
        ("reward_sources", KEY),
        ("reward_sources", "provider", "scan", "clearance"),
        ("reward_sources/provider", "scan/clearance"),
        "reward_sources/" + KEY,
    ],
)
def test_flat_and_nested_rows_are_selected_only_by_request_or_explicit_context(key):
    data = TensorDict({}, [2, 3])
    raw = torch.arange(6).reshape(2, 3)
    data[key] = raw
    data["reward_sources", "info/other"] = torch.zeros(2, 3, 2)
    data["reward_sources", "info/token"] = torch.ones(2, 3)
    selected = _reward_paths(data, {KEY}, ["info/other"], allow_context=False)
    assert set(selected) == {KEY}
    for t, row in enumerate(data.unbind(1)):
        torch.testing.assert_close(row[selected[KEY]], raw[:, t])
    assert set(_reward_paths(data, {KEY}, ["info/other"], allow_context=True)) == {
        KEY,
        "info/other",
    }
    assert _reward_paths(data, set(), None, allow_context=False) == {}


def test_ambiguous_paths_and_missing_or_nonfinite_steps_fail_closed():
    data = TensorDict({}, [2, 3])
    data["reward_sources", KEY] = torch.ones(2, 3)
    data["reward_sources/" + KEY] = torch.ones(2, 3)
    with pytest.raises(ValueError, match="重复路径"):
        _reward_paths(data, {KEY}, None, allow_context=False)
    del data["reward_sources/" + KEY]
    data["reward_sources", KEY][1, 2] = float("nan")
    with pytest.raises(ValueError, match="非有限"):
        _reward_paths(data, {KEY}, None, allow_context=False)
    with pytest.raises(ValueError, match="state/missing.*重新采集"):
        _reward_paths(data, set(), ["state/missing"], allow_context=True)


@pytest.mark.parametrize(
    "context",
    [None, {}, [KEY, KEY], ["state/token"], ["reward"], ["reset/frame"], ["provider/../x"]],
)
def test_only_recorded_public_extensions_are_replayed(context):
    data = TensorDict({}, [2, 3])
    with pytest.raises(ValueError):
        _reward_paths(data, set(), context, allow_context=True)
