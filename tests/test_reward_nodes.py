"""Reward declarations exercise the actual editor nodes and a stubbed run."""

import json
from copy import deepcopy
from unittest.mock import patch

import pytest

pytest.importorskip("app.core.node_base", reason="requires CodefyUI")
from codefy.nodes.flowrl_nodes import FlowRLEnv, FlowRLEnvData, FlowRLReward, FlowRLRun
from flowrl.reward_inputs import resolve_terms, signal_term


def env():
    return FlowRLEnv().execute({}, {"env_id": "CartPole-v1"})


def test_signal_and_reward_node_defaults_keep_legacy_inputs():
    signal = FlowRLEnvData().execute(env(), {})["signal"]
    assert signal == {
        "name": "signal", "source": "env_reward", "weight": 1.0, "index": None,
        "op": "identity", "offset": 0.0, "scale": 1.0,
    }
    assert all(p.optional for p in FlowRLReward.define_inputs())
    assert [p.name for p in FlowRLReward.define_inputs()] == ["formula", "signal"]
    assert FlowRLReward.define_params()[-1].default == "[]"
    assert FlowRLReward().execute({}, {})["reward_fn"].reward_terms == []
    assert signal_term({"index": 0, "subtract": "  "}) == {**signal, "index": 0}
    assert signal_term({"subtract": "-2.5"}) == {**signal, "subtract": -2.5}
    assert signal_term({"subtract": "state/min"}) == {**signal, "subtract": "state/min"}


@pytest.mark.parametrize("use_signal", [True, False])
def test_declarations_preserve_formula_and_reach_config_before_execution(monkeypatch, use_signal):
    monkeypatch.delenv("FLOWRL_DEVICE", raising=False)
    settings = {
        "capture_env_data": True, "op": "tanh", "name": "clearance",
        "source": "next/clearance", "subtract": "state/safety", "weight": -2.0,
        "offset": 1.0, "scale": 2.0, "index": -1,
    }
    data = FlowRLEnvData().execute(env(), settings)
    signal = data["signal"]
    original = deepcopy(data)
    params = {"reward_terms": "[]" if use_signal else json.dumps([signal])}

    def formula(ctx):
        pytest.fail("Graph wiring must never evaluate a reward script")

    inputs = {"formula": formula, **({"signal": signal} if use_signal else {})}
    reward = FlowRLReward().execute(inputs, params)["reward_fn"]
    assert reward.formula is formula and reward.reward_terms == [signal]
    with patch("flowrl.run", return_value={}) as stub:
        FlowRLRun().execute(
            {"env": data["env"], "reward_fn": reward}, {"mode": "preview", "engine": "legacy"}
        )
    cfg = stub.call_args.args[0]
    assert cfg.reward_terms == stub.call_args.kwargs["reward_fn"].reward_terms == [signal]
    assert cfg.reward_terms[0] is not signal and cfg.reward_terms[0] is not reward.reward_terms[0]
    assert data == original


def test_signal_conflict_is_rejected_before_creating_a_reward():
    signal = signal_term({})
    with pytest.raises(ValueError, match="signal.*reward_terms"):
        FlowRLReward().execute({"signal": signal}, {"reward_terms": json.dumps([signal])})
    with pytest.raises(ValueError, match="signal.*reward_terms"):
        resolve_terms([signal], signal)
    with pytest.raises(ValueError):
        FlowRLReward().execute({"signal": {"env": {}}}, {})
    with pytest.raises(ValueError):
        FlowRLReward().execute({}, {"reward_terms": "foo()"})


@pytest.mark.parametrize("params", [
    {"index": -2}, {"index": True}, {"scale": 0}, {"weight": float("nan")},
    {"subtract": "NaN"}, {"source": "abs(action)"}, {"subtract": "sqrt(2)"},
])
def test_bad_signal_fields_cannot_reach_the_runner(params):
    with pytest.raises(ValueError):
        FlowRLEnvData().execute(env(), params)
