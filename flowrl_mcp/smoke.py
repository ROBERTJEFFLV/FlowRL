"""Prepare a bounded native P0 / ActorLab run on an isolated, trusted copy."""

import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

from .graphs import is_module_override

_ALLOWED = {
    "Start",
    "FlowRLEnv",
    "FlowRLRun",
    "RLInput",
    "RLLayer",
    "RLSample",
    "RLClip",
    "RLSum",
    "RLOptimize",
    "RLDetach",
    "RLLoopFields",
    "RLCall",
    "RLAction",
    "RLPendulum",
    "RLMath",
    "RLLoop",
}
_REQUIRED = {"Start", "FlowRLEnv", "FlowRLRun", "RLSample", "RLOptimize"}


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Smoke test requires {low} <= {name} <= {high}.")
    return value


def prepare(doc: dict, mode: str, output: Path) -> bytes:
    """Use only after graph schema checks. Run native validation on these bytes."""
    if mode not in ("preview", "train") or not output.is_absolute():
        raise ValueError("Choose preview or train and an absolute run directory.")
    if doc.get("presets") or doc.get("subgraphs") or doc.get("segmentGroups"):
        raise ValueError("Use a flat P0 or ActorLab graph without presets or groups.")
    if len(doc["nodes"]) > 32 or len(doc["edges"]) > 64:
        raise ValueError("Smoke test limited to 32 nodes and 64 edges.")
    counts = Counter(n["type"] for n in doc["nodes"])
    if counts.keys() - _ALLOWED or any(counts[k] != 1 for k in _REQUIRED) or counts["RLLoop"] > 1:
        raise ValueError(
            "Use built-in P0 or ActorLab nodes, one run, sampler and optimizer, at most one loop."
        )

    # Avoid alternate execution metadata (e.g. bypasses or preset overrides)
    # on a graph whose budget was checked against the visible nodes only.
    if doc.keys() - {
        "name",
        "description",
        "settings",
        "nodes",
        "edges",
        "presets",
        "subgraphs",
        "segmentGroups",
    }:
        raise ValueError("Use a plain graph export without extra metadata.")
    settings = doc.get("settings", {})
    if not isinstance(settings, dict) or settings.keys() - {"seed", "device"}:
        raise ValueError("Smoke test settings support only seed and device.")
    data = deepcopy(doc)
    for edge in data["edges"]:
        if edge.keys() - {"id", "type", "source", "target", "sourceHandle", "targetHandle"}:
            raise ValueError("Use plain exported links without overrides.")
        if edge.get("targetHandle") == "load_from":
            raise ValueError("Disconnect load_from before a fresh smoke test.")
    for node in data["nodes"]:
        kind = node["type"]
        body = node.get("data", {})
        if "flowrlModule" in body:
            if not is_module_override(body.pop("flowrlModule")):
                raise ValueError("Invalid display module.")
        if node.keys() - {"id", "type", "position", "data"} or body.keys() - {"params", "label"}:
            raise ValueError("Use plain exported nodes without overrides.")
        params = body.setdefault("params", {})
        node["data"] = body
        if kind == "FlowRLEnv":
            if (
                params.get("backend", "gym") != "gym"
                or params.get("workers", "serial") != "serial"
                or params.get("env_id") not in ("CartPole-v1", "TorchRL-Pendulum-v0")
                or params.get("window")
                or params.get("image_key")
                or params.get("shared_visual")
            ):
                raise ValueError(
                    "Use serial Gym CartPole-v1 or TorchRL-Pendulum-v0 without window or image inputs."
                )
            params["num_envs"] = min(8, _integer(params.get("num_envs", 1), 1, 2**31 - 1, "num_envs"))
        elif kind == "FlowRLRun":
            if any(
                params.get(k)
                for k in ("checkpoint", "fixed_batch", "forward_only", "backward_only", "compare_policy")
            ):
                raise ValueError(
                    "Remove checkpoints, fixed batches and offline flags for a fresh smoke test."
                )
            if (
                params.get("engine", "auto") not in ("auto", "explicit")
                or params.get("restore_mode", "strict") != "strict"
            ):
                raise ValueError("Smoke test requires the explicit graph engine and strict mode.")
            params.update(
                mode=mode,
                output=str(output),
                eval_steps=0,
                eval_one_episode=False,
                eval_score_goal=0,
                audit="full",
                trace_graph=True,
                limit=1,
                engine="explicit",
            )
        elif kind == "RLSample":
            params.update(
                steps=min(8, _integer(params.get("steps", 8), 1, 2**31 - 1, "steps")), updates=1
            )
        elif kind == "RLOptimize":
            # Even one rollout can otherwise schedule multiple optimizer steps.
            params.update(start_at=1, every=1, repeats=1, minibatch_envs=0)
        elif kind == "RLLayer":
            _integer(params.get("width", 16), 1, 256, "width")
            if params.get("kind", "dense") not in ("actor", "critic", "dense", "linear"):
                raise ValueError("Smoke tests support only vector layers.")
        elif kind == "RLLoop":
            _integer(params.get("horizon", 3), 1, 8, "horizon")
            _integer(params.get("bptt", 0), 0, 8, "bptt")
        for key, value in params.items():
            if kind == "FlowRLRun" and key == "output":
                continue
            if type(value) not in (int, float, bool) and not (
                isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{0,64}", value)
            ):
                raise ValueError("Use only simple scalar parameters for the smoke test.")
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
