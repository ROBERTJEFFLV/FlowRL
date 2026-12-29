"""Exercise the editor wiring and bounded event with no environment or trainer."""

import json
from copy import deepcopy
from unittest.mock import patch

import pytest

pytest.importorskip("app.core.node_base", reason="requires CodefyUI")
from app.core.node_base import ParamType

from codefy.nodes.flowrl_nodes import FlowRLEnv, FlowRLEnvData, FlowRLRun, summarize


def test_environment_data_defaults_and_branch_isolation():
    assert [p.name for p in FlowRLEnvData.define_inputs()] == ["env"]
    assert [p.name for p in FlowRLEnvData.define_outputs()] == ["env", "signal"]
    option = FlowRLEnvData.define_params()[0]
    assert option.name == "capture_env_data" and option.param_type == ParamType.BOOL
    assert option.default is False
    original = FlowRLEnv().execute({}, {"env_id": "CartPole-v1", "num_envs": 3})
    before = deepcopy(original)
    data = FlowRLEnvData()
    assert data.execute(original, {})["env"] is original["env"]
    branch = data.execute(original, {"capture_env_data": True})
    assert branch["env"]["env"] == {**before["env"]["env"], "capture_env_data": True}
    assert original == before
    with pytest.raises(ValueError, match="capture_env_data"):
        data.execute(original, {"capture_env_data": "false"})
    with pytest.raises(ValueError, match="FlowRLEnvData.env"):
        data.execute({"env": {"env": {"env_id": "test"}}}, {})


@pytest.mark.parametrize("mode", ["old", "off", "on"])
def test_runner_accepts_only_the_optional_flag_and_forwards_it(monkeypatch, mode):
    monkeypatch.delenv("FLOWRL_DEVICE", raising=False)
    env = FlowRLEnv().execute({}, {"env_id": "CartPole-v1"})
    if mode != "old":
        env = FlowRLEnvData().execute(env, {"capture_env_data": mode == "on"})
    with patch("flowrl.run", return_value={}) as stub:
        result = FlowRLRun().execute(env, {"mode": "preview", "engine": "legacy"})
        assert "environment" not in json.loads(result["summary"])
        assert stub.call_args.args[0].capture_env_data is (mode == "on")
        env["env"]["env"]["unknown"] = True
        with pytest.raises(ValueError, match="FlowRLRun.env"):
            FlowRLRun().execute(env, {"mode": "preview"})
        stub.assert_called_once()


def test_environment_summary_drops_extra_values_and_bounds_the_directory():
    item = {
        "name": "next/clearance",
        "unit": "m",
        "frame": "body",
        "shape": [16, 1],
        "dtype": "float32",
        "source": "provider",
        "available": True,
        "reward_allowed": True,
        "finite_count": 16,
        "count": 16,
        "preview": list(range(16)),
        "preview_valid": [True] * 16,
        "values": list(range(16)),
        "private": "SECRET",
    }
    report = {"environment": {"schema": 1, "variables": [item], "path": "SECRET"}}
    encoded = summarize(report)["summary"]
    assert "SECRET" not in encoded
    catalog = json.loads(encoded)["environment"]
    assert catalog["catalog"] == "environment.json" and catalog["data"] == "environment.bin"
    (row,) = catalog["variables"]
    assert row["name"] == item["name"] and row["shape"] == [16, 1]
    assert row["preview"] == list(range(8)) and "values" not in row
    assert row["preview_valid"] == [True] * 8
    assert len(item["preview"]) == 16
    report["environment"]["variables"] = [item] * 1000
    encoded = summarize(report)["summary"]
    assert len(encoded) < 65000
    catalog = json.loads(encoded)["environment"]
    assert catalog["partial"] and catalog["variable_count"] == 1000
    assert 0 < len(catalog["variables"]) < 1000


def test_runner_emits_a_bounded_environment_progress_frame(monkeypatch):
    from app.core.run_events import node_status_payload

    monkeypatch.delenv("FLOWRL_DEVICE", raising=False)
    item = {"name": "next/distance", "preview": list(range(10)), "values": "PRIVATE"}
    catalog = {"schema": 1, "variables": [item]}

    def fake_run(cfg, *, progress, **kwargs):
        progress({"environment": catalog})
        return {"environment": catalog}

    events = []
    env = FlowRLEnv().execute({}, {"env_id": "CartPole-v1"})
    with patch("flowrl.run", side_effect=fake_run):
        result = FlowRLRun().execute(
            env, {"mode": "preview", "engine": "legacy"}, progress_callback=events.append
        )
    (frame,) = events
    payload = node_status_payload("run", "progress", frame, {})
    assert "PRIVATE" not in json.dumps(payload)
    (output,) = payload["outputs"]
    assert output["output_kind"] == "progress"
    assert output["progress"]["event"] == "flowrl_environment"
    assert output["progress"]["environment"] == json.loads(result["summary"])["environment"]
