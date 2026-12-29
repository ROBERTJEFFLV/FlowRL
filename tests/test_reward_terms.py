"""Declarative numeric transforms, metadata checks and exact per-row gradients."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from flowrl.reward_terms import (
    compute_terms,
    parse_terms,
    term_sources,
    validate_term_metadata,
    validate_terms,
)

TERM = {"name": "净空", "source": "provider/sensor/clearance", "weight": -2}


def test_subtract_select_normalize_transform_and_gradient():
    x = torch.tensor([[99.0, 2.0], [88.0, -3.0]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0.5, 1.5], dtype=torch.float64, requires_grad=True)
    ctx = {"reward": torch.zeros(2, 1, dtype=x.dtype), TERM["source"]: x, "target": y}
    before = {k: v.detach().clone() for k, v in ctx.items()}
    term = {**TERM, "subtract": "target", "index": 1, "op": "tanh", "offset": 0.5, "scale": 2}
    raw, weight = compute_terms([term], ctx)["净空"]
    expected = torch.tanh(torch.tensor([[0.5], [-2.5]], dtype=x.dtype))
    torch.testing.assert_close(raw, expected)
    assert weight == -2 and raw.shape == (2, 1) and raw.device == x.device
    xx, yy = torch.autograd.grad((raw * weight).sum(), (x, y))
    torch.testing.assert_close(xx[:, 0], torch.zeros_like(y))
    torch.testing.assert_close(xx[:, 1], expected[:, 0] ** 2 - 1)
    torch.testing.assert_close(yy, -xx[:, 1])
    assert all(torch.equal(before[k], v) for k, v in ctx.items())
    twice = compute_terms([{**term, "weight": weight * 2}], ctx)["净空"]
    torch.testing.assert_close(twice[0] * twice[1], 2 * raw * weight)
    assert term_sources([term]) == {"target", TERM["source"]}


@pytest.mark.parametrize(
    ("op", "expected"),
    [("identity", [-3.0, 2.0]), ("abs", [3.0, 2.0]), ("relu", [0.0, 2.0]), ("square", [9.0, 4.0])],
)
def test_scalar_defaults_and_numeric_subtraction(op, expected):
    ctx = {"reward": torch.zeros(2, 1), TERM["source"]: torch.tensor([-2, 3])}
    raw, _ = compute_terms([{**TERM, "subtract": 1, "op": op, "index": None}], ctx)["净空"]
    torch.testing.assert_close(raw, torch.tensor(expected).unsqueeze(1))


def test_per_lane_subtraction_matches_selected_column_and_termination_is_not_done():
    ctx = {
        "reward": torch.zeros(2, 1),
        "next_observation": torch.tensor([[30.0, 6.0], [40.0, 3.0]]),
        "observation": torch.tensor([[10.0, 4.0], [20.0, 3.0]]),
        "terminated": torch.tensor([False, False]),
        "done": torch.tensor([True, False]),
    }
    terms = [
        {**TERM, "source": "next_observation", "subtract": "observation", "index": 1},
        {**TERM, "source": "terminated", "name": "stop"},
    ]
    out = compute_terms(terms, ctx)
    torch.testing.assert_close(out["净空"][0], torch.tensor([[2.0], [0.0]]))
    assert not out["stop"][0].any()
    assert compute_terms([], {}) == {}


@pytest.mark.parametrize(
    "override",
    [
        {"weight": True},
        {"weight": float("nan")},
        {"scale": 0},
        {"scale": -1},
        {"scale": float("inf")},
        {"offset": "1"},
        {"subtract": None},
        {"subtract": "reset/clearance"},
        {"subtract": {}},
        {"subtract": "state/A + 1"},
        {"source": "reward"},
        {"source": "next/private"},
        {"source": "reset_info/clearance"},
        {"source": "state/../env"},
        {"source": "env_reward*2"},
        {"source": "info/password"},
        {"name": "base"},
        {"name": "terminated"},
        {"name": "formula"},
        {"name": "next[0]"},
        {"op": "cos"},
        {"op": "__import__"},
        {"index": True},
        {"index": -1},
        {"index": 0.5},
        {"expression": "x+1"},
        {"source": "provider/"},
        {"weight": 10**400},
    ],
)
def test_only_explicit_finite_terms(override):
    with pytest.raises(ValueError):
        validate_terms([{**TERM, **override}])


def test_bounded_arrays_duplicate_fields_and_no_tensor_runtime_needed_for_preview():
    assert parse_terms(json.dumps([TERM])) == [TERM]
    assert parse_terms("[]") == []
    for value in (
        "null",
        '[{"name":"a","name":"b","source":"done","weight":1}]',
        [TERM, TERM],
        [{**TERM, "name": f"n{i}"} for i in range(33)],
        {},
        ({"name": "x"},),
    ):
        with pytest.raises(ValueError):
            parse_terms(value)
    script = """
import sys
from flowrl.reward_terms import parse_terms,term_sources
assert term_sources(parse_terms('[{"name":"a","weight":2,"source":"next_info/clearance"}]'))=={"next_info/clearance"}
assert 'torch' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-S", "-c", script],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )


def test_snapshot_prohibitions_missing_and_bounds():
    key = TERM["source"]
    ctx = {"reward": torch.ones(2, 1), key: torch.ones(2, 2)}
    term = {**TERM, "index": 1}
    assert validate_term_metadata([term], {}) == {key}
    assert not validate_term_metadata([term], {key: {"shape": [2, 2], "reward_allowed": True}})
    with pytest.raises(ValueError, match="index"):
        validate_term_metadata([term], {key: {"shape": [2], "reward_allowed": True}})
    for info in (
        {"reward_allowed": False},
        {"available": False},
        {"missing_count": 1},
        {"nonfinite_count": 1},
    ):
        with pytest.raises(ValueError, match=key):
            validate_term_metadata([term], {key: {"shape": [2, 2], **info}})
        with pytest.raises(ValueError, match=key):
            compute_terms([term], ctx, {key: info})
    with pytest.raises(ValueError, match=key):
        compute_terms([term], ctx, {key: {"mask": torch.tensor([True, False])}})
    with pytest.raises(ValueError, match="重新采集"):
        compute_terms([{**term, "subtract": "next/clearance"}], ctx)
    assert compute_terms([term], ctx, {key: {"mask": torch.ones(2, dtype=torch.bool)}})


@pytest.mark.parametrize(
    ("value", "extra"),
    [
        (torch.ones(2, 3), {}),
        (torch.ones(2, 1), {"index": 1}),
        (torch.ones(1, 1), {}),
        (torch.ones(2, 1, 1), {}),
        (torch.tensor([2.0, float("nan")]), {"op": "tanh"}),
        (torch.tensor([1e30, 2.0]), {"op": "square"}),
        (torch.tensor([1e30, 1.0]), {"weight": 1e30}),
        (torch.tensor([1.0, 1.0]), {"scale": 1e-100}),
    ],
)
def test_invalid_shapes_and_intermediate_overflows_fail(value, extra):
    with pytest.raises(ValueError):
        compute_terms([{**TERM, **extra}], {"reward": torch.ones(2, 1), TERM["source"]: value})
