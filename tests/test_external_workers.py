"""Round 2. Exercise the production sampler and the isolated bridge without requiring Isaac."""

from dataclasses import replace
import json
import os
import sys

import pytest

from flowrl import Config, run
from flowrl.canvas import Graph, Op
from test_canvas import simple


def recurrent():
    original, shared, critic, _ = simple()
    state = Op(
        "hidden",
        "RLGRU",
        {"x": shared["out"], "reset": original.nodes["input"]["reset"]},
        {"hidden": 9, "layers": 1, "initial": 0.0, "bptt": 4, "sequence": 0},
    )
    critic.inputs["x"] = original.nodes["actor"].inputs["x"] = state["y"]
    original.sample.params.update(steps=16, updates=1)
    original.end.node.params.update(repeats=2)
    return Graph(original.root, original.end)


def test_process_real_rollout(tmp_path):
    cfg = Config(
        num_envs=2, env_id="InvertedPendulum-v5", output=str(tmp_path), eval_steps=0
    )
    graph = recurrent()
    a = run(cfg, graph=graph)
    b = run(replace(cfg, workers="process"), graph=recurrent())
    assert a["history"][0]["loss"] == b["history"][0]["loss"]
    assert a["control_dt"] == b["control_dt"]
    assert len(set(b["physics"]["worker_pids"])) == 2
    assert all(pid != os.getpid() for pid in b["physics"]["worker_pids"])
    assert len(set(b["physics"]["seeds"])) == 2
    assert b["physics"]["seeds"] == a["physics"]["seeds"]
    assert b["canvas"]["environment_steps"] == 32
    assert b["history"][0]["ratio_error"] < 1e-5
    assert b["history"][0]["episodes"] > 0


def test_process_rejects_callback():
    from flowrl.rollout import make_env

    with pytest.raises(ValueError, match="observation_fn"):
        make_env(Config(workers="process"), observation_fn=lambda x: x)


@pytest.mark.parametrize("backend", ["window", "isaac"])
def test_worker_scope(backend):
    with pytest.raises(ValueError, match="workers"):
        Config(workers="process", backend=backend).validate()


def test_bridge_round_trip(tmp_path):
    from codefy._bridge import prepare, rebuild
    from flowrl.rewards import WeightedReward

    g = recurrent()
    g = Graph(g.root, g.end, audit="full", limit=3)
    reward = WeightedReward(base_weight=0.4, end_weight=-2.0)
    specs = json.loads(json.dumps(prepare(tmp_path, {"graph": g, "reward_fn": reward})))
    built = rebuild(tmp_path, specs, "cpu")
    new = built["graph"]
    assert new.plan == g.plan
    assert new.audit == "full" and new.limit == 3
    assert new.nodes["actor"].inputs["x"].node is new.nodes["critic"].inputs["x"].node
    assert new.width == 9 and new.states[new.nodes["hidden"], "h"] == slice(0, 9)
    assert [s.id for s in new.steps] == [s.id for s in g.steps]
    assert built["reward_fn"] == reward


def test_bridge_explicit_process(tmp_path, monkeypatch):
    from codefy.isaac_job import launch

    monkeypatch.setenv("FLOWRL_ISAAC_PYTHON", sys.executable)
    monkeypatch.setenv("FLOWRL_ISAAC_DEVICE", "cpu")
    from pathlib import Path

    backend = Path(__file__).resolve().parents[1] / "vendor" / "CodefyUI" / "backend"
    monkeypatch.syspath_prepend(str(backend))
    monkeypatch.setenv("PYTHONPATH", str(backend), prepend=os.pathsep)
    from codefy.nodes.flowrl_nodes import selected_optimizer

    def project():
        g = recurrent()
        return Graph(
            g.root, g.end, optimizer_factory=selected_optimizer, audit="summary"
        )

    cfg = Config(env_id="CartPole-v1", num_envs=2, eval_steps=0, output=str(tmp_path))
    rows = []
    result = launch(cfg, "train", rows.append, lambda: False, graph=project())
    assert result["canvas"]["environment_steps"] == 32 and len(rows) == 1
    assert result["status"] == "completed"
    assert result["canvas"]["audit"] == "summary"
    checkpoint = Path(result["checkpoint"])
    assert checkpoint.is_file()
    report = launch(
        replace(cfg, checkpoint=str(checkpoint), eval_steps=4),
        "eval",
        rows.append,
        lambda: False,
        graph=project(),
    )
    assert report["restored_update"] == 1 and report["canvas"]["environment_steps"] == 8
    with pytest.raises(RuntimeError, match="missing-obs"):
        launch(
            replace(cfg, obs_key="missing-obs"),
            "preview",
            rows.append,
            lambda: False,
            graph=project(),
        )


def test_bridge_rejects_unsupported_before_start(monkeypatch):
    from codefy.isaac_job import launch

    g = recurrent()
    fn = Op(
        "outer/internal_fn",
        "RLFunction",
        {"a": g.nodes["shared"].inputs["x"], "fn": lambda x: x},
        {},
    )
    g.nodes["shared"].inputs["x"] = fn["out"]
    graph = Graph(g.root, g.end)
    monkeypatch.setenv("FLOWRL_ISAAC_PYTHON", "/no/worker")
    with pytest.raises(ValueError, match="outer/internal_fn.*RLFunction"):
        launch(Config(), "preview", lambda _: None, lambda: False, graph=graph)


def test_bridge_cancel_and_timeout(tmp_path, monkeypatch):
    from codefy.isaac_job import launch

    worker = tmp_path / "sleep"
    worker.write_text("#!/bin/sh\nexec sleep 60\n")
    worker.chmod(0o700)
    monkeypatch.setenv("FLOWRL_ISAAC_PYTHON", str(worker))
    with pytest.raises(TimeoutError, match="timeout"):
        launch(Config(), "preview", lambda _: None, lambda: False, timeout=0.25)
    with pytest.raises(InterruptedError):
        launch(
            Config(),
            "preview",
            lambda _: None,
            lambda: True,
            timeout=2,
            cancel_grace=0.05,
        )
