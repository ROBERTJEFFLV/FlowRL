import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/CodefyUI/backend"))
from app.nodes.utility.sequential_node import SequentialModelNode
from codefy.model_check import inspect_layers


def default():
    return json.loads(SequentialModelNode.define_params()[0].default)


def test_shape_and_counts_use_real_layers():
    state = torch.get_rng_state()
    result = inspect_layers(default(), [1, 28, 28])
    assert result["output"] == [10] and result["forward"] == "cpu"
    assert result["rows"][0]["output"] == [32, 28, 28]
    assert result["rows"][0]["count"] == 320
    assert sum(r["count"] for r in result["rows"]) == result["count"]
    assert torch.equal(state, torch.get_rng_state())


def test_shape_fails_at_wrong_conv_and_wrong_linear():
    spec = default()
    spec["nodes"][1]["params"]["out_channels"] = 31
    result = inspect_layers(spec, [1, 28, 28])
    assert "Conv2d" in result["error"]
    assert result["rows"][-1]["id"] == "c2"
    assert result["rows"][-1]["input"][0] == 31
    changed = inspect_layers(default(), [1, 84, 84])
    assert "Linear" in changed["error"]
    assert changed["rows"][-1]["input"] == [28224]


def test_large_shape_does_not_allocate():
    assert "error" in inspect_layers(default(), [1, 1000000, 1000000])


def test_string_output_preview_is_bounded_but_can_expand():
    from app.core.output_queries import serialize_value

    s = "x" * 70000
    assert len(serialize_value(s, "", 4096)["value"]) == 4000
    assert len(serialize_value(s, "", 65536, True)["value"]) == 4000
    assert len(serialize_value(s, "", 8000)["value"]) == 8000
    assert len(serialize_value(s, "", 100000)["value"]) == 65536
