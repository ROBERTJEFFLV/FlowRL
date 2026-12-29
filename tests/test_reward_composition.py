"""Check reward composition with a manual expression and a differentiable input."""

import pytest
import torch

from flowrl import Config
from flowrl.rewards import WeightedReward
from flowrl_mcp.designer import _params


def test_formula_base_and_declarative_components_and_gradients():
    x = torch.tensor([[0.5], [1.5]], requires_grad=True)
    obs = torch.ones(2, 1)
    ctx = {
        "next_observation": obs,
        "reward": 2 * obs,
        "terminated": torch.tensor([[True], [False]]),
    }
    ctx["provider/clearance"] = x

    def bonus(copy):
        copy["next_observation"].zero_()
        return copy["reward"] / 4

    params = {
        "base_weight": 0.25,
        "end_weight": -0.25,
        "formula": bonus,
        "custom_weight": 2,
    }
    spec = [
        {
            "name": "clearance",
            "source": "provider/clearance",
            "weight": -2,
            "op": "tanh",
            "offset": 0.5,
            "scale": 2,
        }
    ]
    parts = {}
    actual = WeightedReward(**params, reward_terms=spec)(ctx, terms=parts)
    raw = torch.tanh((x - 0.5) / 2)
    base = torch.tensor([[1.25], [1.5]])
    torch.testing.assert_close(actual, base - 2 * raw)
    torch.testing.assert_close(
        parts["clearance"], torch.cat([raw, -2 * obs, -2 * raw], dim=1)
    )
    torch.testing.assert_close(WeightedReward(**params)(ctx), base)
    torch.testing.assert_close(WeightedReward(**params, reward_terms=[])(ctx), base)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0], raw.square() - 1
    )
    assert obs.eq(1).all() and actual.shape == (2, 1) and actual.device == x.device
    spec[0]["weight"] *= 2
    torch.testing.assert_close(
        WeightedReward(**params, reward_terms=spec)(ctx), base - 4 * raw
    )
    with pytest.raises(ValueError):
        WeightedReward(reward_terms=spec)(
            ctx, metadata={"provider/clearance": {"reward_allowed": False}}
        )


def test_config_and_discovery_have_bounded_inert_defaults():
    assert Config().reward_terms == []
    assert _params("FlowRLReward", {}, defaults=True)["reward_terms"] == "[]"
    assert _params("FlowRLEnvData", {}, defaults=True)["index"] == -1
    for key, val in [
        ("scale", 0),
        ("index", -2),
        ("op", "eval"),
        ("source", "__builtins__"),
    ]:
        with pytest.raises(ValueError):
            _params("FlowRLEnvData", {key: val}, defaults=True)
    with pytest.raises(ValueError):
        _params("FlowRLReward", {"reward_terms": '["foo()"]'}, defaults=True)
    with pytest.raises(ValueError):
        Config(reward_terms=[{"name": "bad"}]).validate()
