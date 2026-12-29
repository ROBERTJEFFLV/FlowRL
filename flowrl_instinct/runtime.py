"""Host-only adapter boundary for demonstration recipes. Nothing is imported by name."""

import json
import math
import re
import secrets
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock

from flowrl.env_snapshot import _label, _name

from .recipe import compile_recipe, seed_recipe

MODES = ("plan", "validate", "preview", "train")


@dataclass(frozen=True)
class Budget:
    max_envs: int
    max_steps: int
    max_transitions: int

    def __post_init__(self):
        for n in (self.max_envs, self.max_steps, self.max_transitions):
            if type(n) is not int or n < 1:
                raise ValueError("预算需要明确的正整数。")

    def permits(self, num_envs, steps):
        return (
            num_envs <= self.max_envs
            and steps <= self.max_steps
            and num_envs * steps <= self.max_transitions
        )


class RunError(ValueError):
    """Public diagnostic only. Never forward an adapter traceback or arbitrary logs."""

    def __init__(self, report, reason):
        report.update(status="failed", reason=reason)
        self.report = report
        super().__init__(f"{report['job_id']} · {report['stage']} · {reason}")


@dataclass
class _Host:
    factory: object = None
    allow_simulation: bool = False
    allow_train: bool = False
    budget: Budget | None = None
    preview: tuple[str, object] | None = None


_host = _Host()
_gate = Lock()


def configure_local(
    factory=None, *, allow_simulation=False, allow_train=False, budget=None
):
    """Install a trusted local job factory. Calling without arguments closes the gate."""
    global _host
    if factory is not None and not callable(factory):
        raise ValueError("仅接受宿主提供的可信作业工厂。")
    if type(allow_simulation) is not bool or type(allow_train) is not bool:
        raise ValueError("请显式指定布尔权限。")
    if budget is not None and type(budget) is not Budget:
        raise ValueError("请提供本机 Budget。")
    with _gate:
        _host = _Host(factory, allow_simulation, allow_train, budget)


def _canonical(plan):
    # Re-compile before crossing the trusted boundary. A caller may have
    # mutated config, added a checkpoint, or copied a revision from another plan.
    try:
        candidate = compile_recipe(seed_recipe(yaml_text=plan["yaml"]))
        if json.dumps(plan, sort_keys=True, allow_nan=False) == json.dumps(
            candidate, sort_keys=True, allow_nan=False
        ):
            return candidate
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
        pass
    raise ValueError("只接受完整且未变更的演示计划，不能混用固定批、检查点或命令。")


def _numeric(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError
    return value


def _summary(result, mode, steps):
    if (
        type(result) is not dict
        or type(result.get("steps")) is not int
        or result["steps"] != steps
    ):
        raise ValueError
    summary = {"steps": steps}
    for key in ("policy_device", "physics_device"):
        device = result[key]
        if not isinstance(device, str) or not re.fullmatch(
            r"(?:cuda|cpu|synthetic)(?::[0-9]{1,4})?", device
        ):
            raise ValueError
        summary[key] = device
    # Only expose explicitly public, bounded first-transition samples. A
    # reset observation cannot silently stand in for a terminal observation.
    fields = result["pre_reset"]
    if type(fields) is not dict or not 1 <= len(fields) <= 64:
        raise ValueError
    variables = {}
    for name, row in fields.items():
        if type(row) is not dict or set(row) - {"values", "unit", "frame"}:
            raise ValueError
        sample = row["values"]
        if type(sample) is not list or not 1 <= len(sample) <= 8:
            raise ValueError
        variables[_name(name)] = {
            "preview": [_numeric(x) for x in sample],
            "unit": _label(row.get("unit"), unit=True),
            "frame": _label(row.get("frame")),
            "source": "pre_reset",
        }
    summary["variables"] = variables
    if mode == "train":
        metrics = result["metrics"]
        if type(metrics) is not dict or not 1 <= len(metrics) <= 64:
            raise ValueError
        summary["metrics"] = {_name(k): _numeric(v) for k, v in metrics.items()}
        if "evaluation_protocol" in result:
            summary["evaluation_protocol"] = _name(result["evaluation_protocol"])
    return summary


def _run(host, plan, mode, report, cancelled, scope):
    def check():
        if cancelled():
            raise RunError(report, "作业已取消。")

    if host.factory is None:
        raise RunError(report, "本机未配置可信 InstinctLab 校验入口。仅支持 plan。")
    config = plan["config"]
    runtime = config["runtime"]
    steps = 1 if mode == "preview" else runtime["steps"]
    if mode != "validate":
        if not host.allow_simulation or (mode == "train" and not host.allow_train):
            raise RunError(report, "缺少本机模拟授权或单独训练授权。")
        if not host.budget or not host.budget.permits(runtime["num_envs"], steps):
            raise RunError(report, "缺少预算或环境数、步数、总采样量超出预算。")
        preview, host.preview = host.preview, None
        if mode == "train" and preview != (plan["revision"], scope):
            raise RunError(report, "请先使用同版本配置完成一次单步预览。")

    check()
    report["stages"].append("open")
    worker = host.factory(report["job_id"])
    try:
        check()
        report["stages"].append("validate")
        if worker.validate(deepcopy(config), cancelled=cancelled) is not True:
            raise RunError(report, "原生配置校验未通过。")
        check()
        if mode != "validate":
            request = deepcopy(config)
            request["runtime"]["steps"] = steps
            report["stages"].append(mode)
            execute = worker.preview if mode == "preview" else worker.train
            result = execute(request, cancelled=cancelled)
            check()
            try:
                report.update(_summary(result, mode, steps))
            except (TypeError, ValueError, KeyError, OverflowError):
                raise RunError(
                    report, "原生作业返回了无效的步数、设备、复位前变量或指标。"
                ) from None
    except BaseException:
        report["stages"].append("cancel")
        worker.cancel()
        raise
    finally:
        report["stages"].append("close")
        worker.close()
    check()
    if mode == "preview":
        host.preview = (plan["revision"], scope)
    report.update(status="completed", executed=mode in ("preview", "train"))
    return {**plan, **report}


def study_permit():
    """Capability bound to a specific host installation, never serialized."""
    with _gate:
        if (
            _host.factory
            and _host.allow_simulation
            and _host.allow_train
            and _host.budget
        ):
            return _host
    return None


def run_plan(plan, mode="plan", *, cancelled=None, permit=None, scope=None):
    """No simulator by default. Native jobs are serialized per host process."""
    if mode not in MODES:
        raise ValueError("未知执行模式。")
    plan = _canonical(plan)
    if mode == "plan":
        return plan
    report = {
        "job_id": secrets.token_hex(16),
        "stage": mode,
        "stages": ["plan"],
        "revision": plan["revision"],
        "synthetic": True,
    }
    if not _gate.acquire(blocking=False):
        raise RunError(report, "本机已有作业，请稍后重试。")
    try:
        if permit is not None and permit is not _host:
            raise RunError(report, "本机授权已变化，请重新预览。")
        return _run(
            _host,
            plan,
            mode,
            report,
            cancelled if cancelled is not None else lambda: False,
            scope,
        )
    except RunError:
        raise
    except ImportError:
        raise RunError(
            report, "可信入口缺少原生依赖，请检查本机 InstinctLab 和 Isaac Lab 安装。"
        ) from None
    except (InterruptedError, KeyboardInterrupt):
        raise RunError(report, "作业中断。") from None
    except Exception:  # noqa: BLE001 - redact untrusted native failure detail
        raise RunError(report, "原生进程启动、执行或清理失败，请在本机检查。") from None
    finally:
        _gate.release()
