"""Fake job handles only. No simulator, model, external process, or training."""

import json
from copy import deepcopy
from threading import Event

import pytest

from flowrl_instinct.recipe import compile_recipe, seed_recipe
from flowrl_instinct.runtime import Budget, RunError, configure_local, run_plan

BUDGET = Budget(2, 8, 16)


@pytest.fixture(autouse=True)
def local():
    configure_local()
    yield
    configure_local()


def recipe(seed=0):
    text = f"runtime: {{steps: 8, num_envs: 2, seed: {seed}}}"
    return compile_recipe(seed_recipe("V7", text))


class Fixture:
    def __init__(self):
        self.events = []
        self.result = {
            "policy_device": "synthetic:0",
            "physics_device": "synthetic:1",
            "pre_reset": {"next/clearance": {"values": [0.1, 0.3], "unit": "m"}},
            "post_reset": {"next/clearance": {"values": [99.0]}},
            "metrics": {"eval_reward": 2.5},
            "log": "PRIVATE",
        }
        self.interrupt = None
        self.fail = None

    def __call__(self, job_id):
        self.events.append(job_id)
        return self

    def validate(self, config, *, cancelled):
        self.events.append("validate")
        assert not cancelled()
        config["runtime"]["steps"] = 7000
        if self.fail:
            raise self.fail
        return True

    def preview(self, config, *, cancelled):
        self.events.append("preview")
        assert config["runtime"]["steps"] == 1
        if self.interrupt:
            self.interrupt.set()
            assert cancelled()
        return {"steps": 1, **self.result}

    def train(self, config, *, cancelled):
        self.events.append("train")
        assert config["runtime"]["steps"] == 8
        return {"steps": 8, **self.result}

    def cancel(self):
        self.events.append("cancel")

    def close(self):
        self.events.append("close")


def authorized(job, budget=BUDGET):
    configure_local(job, allow_simulation=True, allow_train=True, budget=budget)


def test_engine_has_no_implicit_native_entry_or_permissions():
    plan = recipe()
    assert run_plan(plan) == plan and run_plan(plan) is not plan
    with pytest.raises(RunError, match="未配置"):
        run_plan(plan, "validate")
    job = Fixture()
    configure_local(job)
    assert run_plan(plan) == plan and job.events == []
    report = run_plan(plan, "validate")
    assert not report["executed"]
    assert job.events == [report["job_id"], "validate", "close"]
    for mode in ("preview", "train"):
        with pytest.raises(RunError, match="授权"):
            run_plan(plan, mode)
    configure_local(job, allow_simulation=True, budget=BUDGET)
    run_plan(plan, "preview")
    with pytest.raises(RunError, match="授权"):
        run_plan(plan, "train")
    assert "train" not in job.events


@pytest.mark.parametrize("budget", [None, Budget(1, 8, 16), Budget(2, 8, 1)])
def test_preview_denied_before_open(budget):
    job = Fixture()
    authorized(job, budget)
    with pytest.raises(RunError, match="预算"):
        run_plan(recipe(), "preview")
    assert not job.events


@pytest.mark.parametrize("budget", [Budget(2, 7, 16), Budget(2, 8, 15)])
def test_training_budget_is_independent_of_one_step_preview(budget):
    job = Fixture()
    authorized(job, budget)
    run_plan(recipe(), "preview")
    with pytest.raises(RunError, match="预算"):
        run_plan(recipe(), "train")
    assert "train" not in job.events


def test_recompile_and_one_use_preview_receipt():
    job = Fixture()
    authorized(job)
    plan = recipe()
    before = deepcopy(plan)
    with pytest.raises(RunError, match="单步预览"):
        run_plan(plan, "train")
    run_plan(plan, "preview")
    with pytest.raises(RunError, match="单步预览"):
        run_plan(recipe(7), "train")
    run_plan(plan, "preview")
    authorized(job)
    with pytest.raises(RunError, match="单步预览"):
        run_plan(plan, "train")
    preview = run_plan(plan, "preview")
    assert preview["synthetic"] and preview["stage"] == "preview"
    assert (
        preview["policy_device"] == "synthetic:0"
        and preview["physics_device"] == "synthetic:1"
    )
    assert preview["variables"]["next/clearance"] == {
        "preview": [0.1, 0.3],
        "source": "pre_reset",
        "frame": None,
        "unit": "m",
    }
    assert "PRIVATE" not in json.dumps(preview)
    assert "metrics" not in preview
    job.result["pre_reset"]["next/clearance"]["values"][0] = 0.5
    assert preview["variables"]["next/clearance"]["preview"][0] == 0.1
    train = run_plan(plan, "train")
    assert train["job_id"] != preview["job_id"]
    assert train["stages"] == ["plan", "open", "validate", "train", "close"]
    assert train["metrics"] == {"eval_reward": 2.5}
    assert train["revision"] == plan["revision"] and plan == before
    with pytest.raises(RunError, match="单步预览"):
        run_plan(plan, "train")


@pytest.mark.parametrize(
    "error,message",
    [
        (ImportError("PRIVATE"), "缺少原生依赖"),
        (RuntimeError("PRIVATE"), "进程"),
        (InterruptedError("PRIVATE"), "中断"),
    ],
)
def test_failure_redaction_and_cleanup(error, message):
    job = Fixture()
    authorized(job)
    job.fail = error
    with pytest.raises(RunError, match=message) as exc:
        run_plan(recipe(), "preview")
    assert job.events[-2:] == ["cancel", "close"]
    assert exc.value.report["status"] == "failed"
    assert "PRIVATE" not in json.dumps(exc.value.report)
    job.fail = None
    with pytest.raises(RunError, match="单步预览"):
        run_plan(recipe(), "train")


def test_cooperative_cancellation_does_not_grant_training():
    job = Fixture()
    authorized(job)
    job.interrupt = Event()
    with pytest.raises(RunError, match="取消"):
        run_plan(recipe(), "preview", cancelled=job.interrupt.is_set)
    assert job.events[-3:] == ["preview", "cancel", "close"]
    size = len(job.events)
    with pytest.raises(RunError, match="取消"):
        run_plan(recipe(), "preview", cancelled=job.interrupt.is_set)
    assert len(job.events) == size
    with pytest.raises(RunError, match="单步预览"):
        run_plan(recipe(), "train")


@pytest.mark.parametrize(
    "bad",
    [
        {"steps": 2},
        {"physics_device": "PRIVATE"},
        {"pre_reset": {}},
        {"pre_reset": {"ENV/password": {"values": [1]}}},
        {"pre_reset": {"distance": {"values": [float("nan")]}}},
    ],
)
def test_bad_first_step_never_satisfies_preview(bad):
    job = Fixture()
    authorized(job)
    job.result.update(bad)
    with pytest.raises(RunError, match="无效"):
        run_plan(recipe(), "preview")
    assert job.events[-2:] == ["cancel", "close"]
    with pytest.raises(RunError, match="单步预览"):
        run_plan(recipe(), "train")


def test_no_command_checkpoint_or_mode_injection():
    job = Fixture()
    authorized(job)
    plan = recipe()
    for key in ("checkpoint", "fixed_batch", "command", "entrypoint", "path"):
        with pytest.raises(ValueError, match="计划"):
            run_plan({**plan, key: "x"}, "preview")
    plan["config"]["runtime"]["steps"] += 1
    with pytest.raises(ValueError, match="计划"):
        run_plan(plan, "preview")
    with pytest.raises(ValueError):
        run_plan(recipe(), "unknown")
    with pytest.raises(ValueError):
        configure_local("untrusted.module")
    with pytest.raises(ValueError):
        configure_local(job, allow_train="yes")
    with pytest.raises(ValueError):
        Budget(True, 8, 16)
    assert not job.events


def test_study_preview_cannot_authorize_standalone_training():
    job = Fixture()
    authorized(job)
    plan = recipe()
    run_plan(plan, "preview", scope=object())
    with pytest.raises(RunError, match="预览"):
        run_plan(plan, "train")
