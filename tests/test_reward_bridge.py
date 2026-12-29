"""Replay worker envelopes and evaluation events, without starting any worker or trainer."""

import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from codefy._bridge import prepare, rebuild
from codefy.isaac_job import _main
from flowrl import Config
from flowrl.rewards import WeightedReward

TERM = {"name": "gap", "source": "provider/clearance", "weight": -0.25, "op": "tanh"}


@pytest.mark.parametrize("legacy", [True, False])
def test_json_worker_envelope_restores_declared_terms_and_legacy_defaults(tmp_path, legacy):
    from test_canvas import simple

    graph, *_ = simple()
    cfg = Config(reward_terms=[TERM], reward_context=True)
    reward = WeightedReward(reward_terms=[TERM], reward_context=True, base_weight=0.4)
    specs = prepare(tmp_path, {"graph": graph, "reward_fn": reward})
    options = asdict(cfg)
    weighted = specs["reward_fn"]["weighted"]
    if legacy:
        for key in ("reward_terms", "reward_context"):
            del options[key]
            del weighted[key]
    before = json.dumps([options, "preview", specs], allow_nan=False)
    (tmp_path / "request.json").write_text(before, encoding="utf-8")
    with patch("flowrl.run", return_value={"status": "fixture"}) as stub:
        _main(tmp_path)
    stub.assert_called_once()
    restored_cfg = stub.call_args.args[0]
    restored = stub.call_args.kwargs["reward_fn"]
    assert restored_cfg.reward_terms == restored.reward_terms == ([] if legacy else [TERM])
    assert restored_cfg.reward_context is restored.reward_context is (not legacy)
    assert restored.base_weight == 0.4 and restored.formula is None
    assert stub.call_args.kwargs["graph"].plan == graph.plan
    assert (tmp_path / "request.json").read_text(encoding="utf-8") == before


def test_weighted_bridge_does_not_rebuild_code_or_infer_permission(tmp_path):
    def never_called(ctx):
        pytest.fail("the bridge must not run a script")

    with pytest.raises(ValueError, match="formula"):
        prepare(tmp_path, {"reward_fn": WeightedReward(formula=never_called, reward_context=True)})
    for bad in ({"formula": "fn"}, {"reward_context": "false"}, {"reward_terms": "[1]"}):
        with pytest.raises(ValueError):
            rebuild(tmp_path, {"reward_fn": {"weighted": bad}}, "cpu")
    rebuilt = rebuild(tmp_path, {"reward_fn": {"weighted": {"reward_terms": json.dumps([TERM])}}}, "cpu")
    assert rebuilt["reward_fn"].reward_terms == [TERM]
    assert rebuilt["reward_fn"].reward_context is False


@pytest.mark.parametrize("allow", [None, False, True])
def test_node_context_is_opt_in_even_when_terms_need_the_same_field(monkeypatch, allow):
    pytest.importorskip("app.core.node_base", reason="requires CodefyUI")
    from codefy.nodes.flowrl_nodes import FlowRLEnv, FlowRLReward, FlowRLRun

    monkeypatch.delenv("FLOWRL_DEVICE", raising=False)
    params = {"reward_terms": json.dumps([TERM])}
    if allow is not None:
        params["reward_context"] = allow
    observed = []

    def formula(ctx):
        observed.append(set(ctx))
        return ctx["reward"].clone()

    node = FlowRLReward()
    option = next(p for p in node.define_params() if p.name == "reward_context")
    assert option.default is False
    with pytest.raises(ValueError, match="reward_context"):
        node.execute({"formula": formula}, {**params, "reward_context": 1})
    reward = node.execute({"formula": formula}, params)["reward_fn"]
    env = FlowRLEnv().execute({}, {"env_id": "CartPole-v1"})
    with patch("flowrl.run", return_value={}) as stub:
        FlowRLRun().execute({**env, "reward_fn": reward}, {"mode": "preview", "engine": "legacy"})
    assert stub.call_args.args[0].reward_context is reward.reward_context is (allow is True)
    assert not observed
    x = torch.tensor([[0.5], [0.25]])
    reward({
        "reward": x, "next_observation": x, "provider/clearance": x, "terminated": x.bool(),
    })
    assert ("provider/clearance" in observed[0]) is (allow is True)


def test_training_and_evaluation_metrics_are_separate(monkeypatch):
    pytest.importorskip("app.core.node_base", reason="requires CodefyUI")
    from codefy.nodes.flowrl_nodes import FlowRLEnv, FlowRLRun

    monkeypatch.delenv("FLOWRL_DEVICE", raising=False)
    metrics = []
    context = SimpleNamespace(log_metric=lambda *entry: metrics.append(entry))

    def fake_run(cfg, *, progress, **kwargs):
        progress({"update": 3, "reward": 8, "grad_norm": 2, "ratio_error": 0.01})
        progress({"eval_step": 4, "score": 1})
        return {"evaluation": {
            "frames": 4, "episodes": 0, "mean_return": None, "env_reward": 1, "reward": -1,
            "mae": float("nan"), "tracking": 2, "terminated": 0, "truncated": False,
        }}

    env = FlowRLEnv().execute({}, {"env_id": "CartPole-v1"})
    with patch("flowrl.run", side_effect=fake_run):
        FlowRLRun().execute(env, {"mode": "preview", "engine": "legacy"}, context=context)
    assert metrics == [
        ("reward", 8, 3), ("grad_norm", 2, 3), ("ratio_error", 0.01, 3),
        ("eval_frames", 4, 3), ("eval_episodes", 0, 3), ("eval_env_reward", 1, 3),
        ("eval_reward", -1, 3), ("eval_tracking", 2, 3), ("eval_terminated", 0, 3),
    ]
