"""Exercise the native PythonScript callbacks on numbers only, without an ALE runtime."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("app.core.script_policy", reason="requires the optional editor")
torch = pytest.importorskip("torch")
gym = pytest.importorskip("gymnasium")

from app.nodes.utility.python_script_node import PythonScriptNode

from codefy.nodes.flowrl_nodes import FlowRLReward
from flowrl.rewards import WeightedReward
from flowrl.vision import FrameFeatures
from flowrl_mcp.canvas_scripts import script_params

SOURCE = Path(__file__).resolve().parents[1] / "examples/breakout114"


def callback(name):
    params = {
        "code": (SOURCE / f"{name}.py").read_text(encoding="utf-8"),
        "input_ports": 1,
        "output_ports": 1,
        "input_types": "TENSOR",
        "output_types": "ANY",
    }
    checked, _, ports = script_params(params, {}, {}, creating=True)
    assert checked == params and ports == {"out1": "ANY"}
    assert not PythonScriptNode.static_issues(checked)
    result = PythonScriptNode().execute({}, checked)
    assert list(result) == ["out1"] and callable(result["out1"])
    return result["out1"]


def frame(count, state=(0, 0, 0, 0)):
    data = np.zeros((7, 18, 3), dtype=np.uint8)
    data[:6, :, 0].flat[:count] = 1
    data[6, :4, 0] = state
    return data


def test_native_frame_features_and_visibility():
    # Provide only a space. No simulator, reset(), or step() is used.
    shell = gym.Env()
    shell.observation_space = gym.spaces.Box(0, 255, shape=(7, 18, 3), dtype=np.uint8)
    features = FrameFeatures(shell, callback("observation"))
    assert features.observation_space.shape == (114,)
    assert features.observation_space.dtype == np.float32
    first = frame(108, (10, 4, 6, 1))
    original = first.copy()
    assert features._features(first)[108:].tolist() == [10, 4, 0, 0, 6, 1]
    assert features._features(frame(107, (8, 3, 7, 1)))[108:].tolist() == [
        8,
        3,
        -2,
        -1,
        7,
        1,
    ]
    assert features._features(frame(106, (5, 3, 8, 0)))[108:].tolist() == [
        0,
        0,
        0,
        0,
        8,
        0,
    ]
    assert features._features(frame(106, (9, 2, 8, 1)))[108:].tolist() == [
        9,
        2,
        0,
        0,
        8,
        1,
    ]
    np.testing.assert_array_equal(first, original)


def test_batch_reward_ignores_base_and_reset():
    observe = callback("observation")
    formula = callback("reward")
    reward = FlowRLReward().execute(
        {"formula": formula},
        {
            "base_weight": 0.0,
            "feature_weight": 0.0,
            "end_weight": 0.0,
            "custom_weight": 1.0,
            "reward_terms": "[]",
        },
    )["reward_fn"]
    assert isinstance(reward, WeightedReward)
    before = [frame(n, (2, 1, 4, 1)) for n in (108, 108, 0, 105)]
    after = [frame(n, (0, 0, 2, 0)) for n in (107, 106, 108, 105)]
    ctx = {
        "observation": torch.from_numpy(np.stack([observe(f, f) for f in before])),
        "next_observation": torch.from_numpy(
            np.stack([observe(f, p) for f, p in zip(after, before)])
        ),
        "reward": torch.full((4, 1), 17.0),
        "terminated": torch.ones((4, 1), dtype=torch.bool),
    }
    original = {key: value.clone() for key, value in ctx.items()}
    terms = {}
    result = reward(ctx, terms=terms)
    assert result.shape == (4, 1) and result.device == ctx["reward"].device
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, torch.tensor([[1.0], [2.0], [0.0], [0.0]]))
    torch.testing.assert_close(result[:, 0], terms["formula"][:, 2])
    for key, unchanged in original.items():
        torch.testing.assert_close(ctx[key], unchanged)


def test_unknown_frames_and_nonbinary_values_fail_closed():
    observe = callback("observation")
    zero = frame(0)
    assert not observe(zero, zero).any()
    with pytest.raises(ValueError, match="合成帧"):
        observe(np.zeros((210, 160, 3), dtype=np.uint8), zero)
    wrong = zero.copy()
    wrong[1, 2, 0] = 2
    with pytest.raises(ValueError, match="占据"):
        observe(zero, wrong)
    formula = callback("reward")
    for values in (torch.zeros(1, 113), torch.full((2, 114), 0.25)):
        with pytest.raises(ValueError):
            formula({"observation": values, "next_observation": values})
