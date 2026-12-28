"""Bounded projections of saved FlowRL reports. Never deserialize checkpoints."""

from __future__ import annotations

import math
import re
from collections import Counter

_EVAL = "frames episodes mean_return reward env_reward mae tracking terminated truncated"
_TRAIN = (
    _EVAL
    + " update loss grad_norm grad_clip ratio_error optimizer_steps update_fps sample_fps pipeline_fps cuda_peak_mib"
)
_STATES = ("无需梯度", "无路径", "零梯度", "已求导")


def _number(v):
    if type(v) is int and v.bit_length() <= 63:
        return v
    if type(v) is float and math.isfinite(v):
        return v
    return None


def _numbers(row, fields):
    return {k: _number(row[k]) for k in fields.split() if k in row}


def _label(v):
    if isinstance(v, str) and v.isprintable() and len(v) <= 160:
        return v
    return None


def _map(value):
    return value if isinstance(value, dict) else {}


def _rows(obj, key):
    rows = obj.get(key, [])
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"Invalid FlowRL report field: {key}")
    return rows


def _history(report):
    if (
        not isinstance(report, dict)
        or not isinstance(report.get("status"), str)
        or "history" not in report
    ):
        raise ValueError("Expected FlowRL report.json with status and history")
    return _rows(report, "history")


def summarize(report: dict) -> dict:
    """Keep recorded devices separate from settings, evaluation separate from training."""
    history = _history(report)
    config = _map(report.get("config"))
    canvas = _map(report.get("canvas"))
    hardware = _map(report.get("hardware"))
    physics = _map(report.get("physics"))
    first = _rows(history[0], "steps") if history else []
    devices = {
        k: _label(hardware[k])
        for k in ("requested_device", "device", "observation_device", "loss_device", "precision")
        if k in hardware
    }
    for key in ("gradient_devices", "parameter_devices", "loss_buffer_devices"):
        if isinstance(hardware.get(key), list):
            devices[key] = [_label(v) for v in hardware[key][:8]]
    return {
        **{k: _label(report.get(k)) for k in ("status", "mode", "engine")},
        "task": {k: _label(config.get(k)) for k in ("backend", "env_id")}
        | _numbers(config, "seed num_envs steps updates"),
        "hardware": devices,
        "physics": {k: _label(physics.get(k)) for k in ("backend", "device")},
        "canvas": {
            "audit": _label(canvas.get("audit")),
            "intent": _label(canvas.get("intent")),
            "offline": canvas.get("offline") if type(canvas.get("offline")) is bool else None,
            **_numbers(canvas, "version environment_steps dropped"),
        },
        "history_count": len(history),
        "first_step_loss": _number(first[0].get("loss")) if first else None,
        "last_update": _numbers(history[-1], _TRAIN) if history else {},
        "evaluation": _numbers(_map(report.get("evaluation")), _EVAL),
    }


def gradients(report: dict, node: str | None = None, limit: int = 12, offset: int = 0) -> dict:
    """Page measured edge reads across updates, keeping call IDs and missing data."""
    if not 1 <= limit <= 32 or offset < 0 or (node is not None and not _label(node)):
        raise ValueError("Use limit 1..32, a nonnegative offset and a valid node ID")
    items = []
    counts = Counter()
    total = recorded = partial = dropped = 0
    for index, row in enumerate(_history(report)):
        for step_index, step in enumerate(_rows(row, "steps")):
            edges = _rows(step, "edge_gradients")
            recorded += len(edges)
            count = step.get("edge_gradients_dropped")
            missing = count if type(count) is int and 0 < count <= 2**31 else 0
            dropped += missing
            if step.get("edge_gradients_partial") or missing or "edge_gradients" not in step:
                partial += 1
            for edge in edges:
                source, target = _label(edge.get("source")), _label(edge.get("target"))
                if node and not any(
                    end and node in (end, end.rpartition(".")[0]) for end in (source, target)
                ):
                    continue
                state = edge.get("state")
                if state not in _STATES:
                    state = "unknown"
                counts[state] += 1
                if offset <= total < offset + limit:
                    items.append(
                        {
                            "history_index": index,
                            "update": _number(row.get("update")),
                            "step_index": step_index,
                            "version": _number(step.get("version")),
                            "source": source,
                            "target": target,
                            "state": state,
                            "norm": _number(edge.get("norm")),
                            **_numbers(edge, "source_call call"),
                        }
                    )
                total += 1
    result = {
        "recorded_edges": recorded,
        "partial_steps": partial,
        "reported_dropped_edges": dropped,
        "matched": total,
        "states": dict(counts),
        "items": items,
        "next_offset": offset + limit if total > offset + limit else None,
    }
    if not recorded:
        result["note"] = "No edge measurements. Check full audit and backward execution."
    elif partial:
        result["note"] = "Partial capture. Missing edges have unknown gradients."
    return result


def _identities(report):
    canvas = _map(report.get("canvas"))
    values = _map(canvas.get("identity"))
    digests = {k: values.get(k) for k in ("initial", "batch", "rng")}
    digests["graph"] = canvas.get("graph_id")
    return {k: v for k, v in digests.items() if isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)}


def compare(baseline: dict, candidate: dict) -> dict:
    """Report signed arithmetic changes without inferring causality or ranking runs."""
    a, b = summarize(baseline), summarize(candidate)
    for summary, report in ((a, baseline), (b, candidate)):
        audit = gradients(report, limit=1)
        summary["edge_audit"] = {
            k: audit[k] for k in ("recorded_edges", "states", "partial_steps", "reported_dropped_edges")
        }
    left, right = _identities(baseline), _identities(candidate)
    same = {
        k: left[k] == right[k] if k in left and k in right else None
        for k in ("graph", "initial", "batch", "rng")
    }
    delta = {}
    for field in ("last_update", "evaluation"):
        delta[field] = {
            k: _number(b[field][k] - x)
            for k, x in a[field].items()
            if x is not None and b[field].get(k) is not None
        }
    if a["first_step_loss"] is not None and b["first_step_loss"] is not None:
        delta["first_step_loss"] = _number(b["first_step_loss"] - a["first_step_loss"])
    return {
        "baseline": a,
        "candidate": b,
        "same_recorded_digest": same,
        "candidate_minus_baseline": delta,
        "note": "Descriptive only. Null digest matches are unknown. Check task, budgets and seeds.",
    }
