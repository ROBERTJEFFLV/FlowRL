"""Compile only. No ALE, ROM, native project or script execution."""

import pytest

from examples.breakout114.proposal import operations
from flowrl_mcp import designer
from flowrl_mcp.canvas_plan import PlanError, plan
from test_canvas_scripts import snapshot


def test_live_only_and_no_execution():
    ops = operations()
    result = plan(snapshot(), ops)
    assert len(result["operations"]) == 11
    assert len(result["diff"]) == 11
    assert result["warnings"]
    assert "def run" not in str(result["diff"])
    assert result["operations"][5]["params"]["mode"] == "preview"
    assert result["operations"][4]["params"]["base_weight"] == 0
    with pytest.raises(ValueError):
        designer._params("FlowRLEnv", ops[1]["params"], defaults=True)
    for index, field, value in [
        (2, "output_types", "TENSOR"),
        (3, "output_types", "SCALAR"),
        (5, "mode", "train"),
    ]:
        changed = operations()
        changed[index]["params"][field] = value
        with pytest.raises(PlanError):
            plan(snapshot(), changed)
