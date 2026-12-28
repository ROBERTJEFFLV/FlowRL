"""Bounded paired studies via the local CodefyUI coordinator, without a second queue."""

import http.client
import json
import math
import os
import random
import re
import stat
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt

from tools.graph_patch import digest

from . import graphs, runtime, smoke

Metric = Literal[
    "auto",
    "eval_mean_return",
    "eval_env_reward",
    "eval_reward",
    "eval_mae",
    "eval_tracking",
    "eval_episodes",
    "eval_terminated",
    "eval_truncated",
    "eval_frames",
    "reward",
    "grad_norm",
    "ratio_error",
]
Direction = Literal["maximize", "minimize"]
Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
StudyID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Seed = Annotated[int, Field(strict=True, ge=0, le=2**32 - 1 - 10_000)]
Repetitions = Annotated[int, Field(strict=True, ge=1, le=8)]


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    node: Annotated[str, Field(min_length=1, max_length=256)]
    key: Annotated[str, Field(min_length=1, max_length=48)]
    value: StrictBool | StrictInt | StrictFloat


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Annotated[str, Field(pattern=r"^[\w.-]{1,48}$")]
    edits: list[Change] = Field(default_factory=list, max_length=16)
    candidate_id: Annotated[str, Field(min_length=1, max_length=128)] | None = None
    graph: str | None = None
    revision: Revision | None = None


def _token(path):
    # The path is supplied only by the operator. CodefyUI rotates this at startup.
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or info.st_mode & 0o077
        ):
            raise ValueError("Use the owner's private CodefyUI session.token file (0600).")
        token = stream.read(257).strip()
    if not re.fullmatch(rb"[a-zA-Z0-9_-]{16,256}", token):
        raise ValueError("Invalid CodefyUI session token file.")
    return token.decode("ascii")


def _node(doc, kind):
    return next(n for n in doc["nodes"] if n["type"] == kind)


def _prepare(doc, root, objective_node=None):
    """Inherit the smoke allowlist, then restore only checked training fields."""
    graphs.check_document(doc)
    prepared = json.loads(smoke.prepare(doc, "train", root))
    for kind, bounds in (
        ("FlowRLEnv", {"num_envs": (1, 8)}),
        ("RLSample", {"steps": (2, 128), "updates": (1, 32)}),
        (
            "RLOptimize",
            {"repeats": (1, 8), "every": (1, 32), "start_at": (1, 32), "minibatch_envs": (0, 8)},
        ),
    ):
        src = _node(doc, kind).get("data", {}).get("params", {})
        dst = _node(prepared, kind)["data"]["params"]
        for key, (lo, hi) in bounds.items():
            if key not in src:
                # Keep smoke defaults for omitted fields, never the unrestricted runtime default.
                continue
            value = src[key]
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"Study requires {lo} <= {kind}.{key} <= {hi}.")
            dst[key] = value
    run = _node(prepared, "FlowRLRun")
    run["data"]["params"]["eval_steps"] = 512
    # A study's metric producer ID is shared by all variants. Relabel a private
    # copy only, leaving the original candidate and exported IDs untouched.
    old = run["id"]
    if objective_node and old != objective_node:
        if any(n["id"] == objective_node for n in prepared["nodes"]):
            raise ValueError("Objective node ID collision between study variants.")
        run["id"] = objective_node
        for edge in prepared["edges"]:
            for side in ("source", "target"):
                if edge[side] == old:
                    edge[side] = objective_node
    prepared.pop("description", None)
    prepared.pop("name", None)
    return prepared


def _interval(deltas):
    # Resample complete matched differences, never individual frames.
    if len(deltas) < 2:
        return None
    rng = random.Random(0)
    means = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(4000))
    return [means[99], means[3899]]


def _summary(row):
    return {
        k: row[k]
        for k in (
            "study_id",
            "status",
            "revision",
            "seed",
            "repetitions",
            "objective",
            "counts",
            "budget",
            "attempts_submitted",
            "last_cursor",
            "created",
        )
        if k in row
    }


def _analyze(row):
    out = _summary(row)
    variants, paired = [], []
    for item in sorted(row["variants"], key=lambda v: v["index"]):
        observations = []
        for rep in item["repetitions"]:
            a = rep["current"] or {}
            value = a.get("objective_value")
            if (
                a.get("status") != "succeeded"
                or type(value) not in (float, int)
                or not math.isfinite(value)
            ):
                continue
            recorded = a.get("final_metrics") or {}
            measurements = {
                key: recorded[key]
                for key in get_args(Metric)
                if key != "auto"
                and type(recorded.get(key)) in (float, int)
                and math.isfinite(recorded[key])
            }
            observations.append(
                dict(seed=rep["seed"], value=value, run_id=a["run_id"], metrics=measurements)
            )
        by_seed = {o["seed"]: o["value"] for o in observations}
        complete = len(by_seed) == len(observations) == row["repetitions"]
        eligible = item["eligible"] and complete
        if "seed" in row:
            expected = {(row["seed"] + i) % 2**32 for i in range(row["repetitions"])}
            eligible = eligible and set(by_seed) == expected
        variants.append(
            dict(
                label=item["label"],
                eligible=eligible,
                observations=observations,
                mean=fmean(by_seed.values()) if eligible else None,
                rank=item["rank"] if eligible else None,
                missing=row["repetitions"] - len(by_seed),
            )
        )
        if len(variants) == 1:
            baseline = by_seed
        else:
            seeds = sorted(baseline.keys() & by_seed.keys())
            deltas = [by_seed[n] - baseline[n] for n in seeds]
            valid = bool(eligible and variants[0]["eligible"] and len(seeds) == row["repetitions"])
            paired.append(
                dict(
                    label=item["label"],
                    baseline=variants[0]["label"],
                    n=len(deltas),
                    seeds=seeds,
                    complete=valid,
                    mean_delta=fmean(deltas) if valid else None,
                    ci95=_interval(deltas) if valid else None,
                )
            )
    out.update(
        variants=variants,
        paired=paired,
        note="Candidate minus first variant. Only complete successful seed pairs. "
        "Exploratory percentile bootstrap, 4000 draws; very few seeds and multiple "
        "comparisons limit inference. Matched seeds do not guarantee identical samples.",
    )
    return out


class StudyClient:
    def __init__(self, ws):
        self.ws = ws
        if ws.run_dir is None:
            raise ValueError("Studies require --runs.")
        port = os.environ.get("FLOWRL_STUDIES_PORT", "")
        path = Path(os.environ.get("FLOWRL_STUDIES_TOKEN_FILE", ""))
        if not port.isdecimal() or not 1 <= int(port) <= 65535:
            raise ValueError("Set FLOWRL_STUDIES_PORT to the local CodefyUI port.")
        if not path.is_absolute() or path.name != "session.token":
            raise ValueError("Set FLOWRL_STUDIES_TOKEN_FILE to an absolute session.token path.")
        self.port, self.token_file = int(port), path
        self.plans = {}

    def _request(self, suffix="", body=None):
        # Direct numeric loopback TCP. No proxy, redirect, URL, header or token supplied by the model.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            headers = {}
            encoded = None
            if body is not None:
                headers = {
                    "Content-Type": "application/json",
                    "X-CodefyUI-Token": _token(self.token_file),
                }
                encoded = json.dumps(body, allow_nan=False).encode()
                if len(encoded) > 2_000_000:
                    raise ValueError("Study request exceeds 2 MB.")
            conn.request(
                "POST" if body is not None else "GET", "/api/studies" + suffix, encoded, headers
            )
            response = conn.getresponse()
            if response.status not in (200, 201):
                raise ValueError(
                    f"CodefyUI returned HTTP {response.status}. Check session, project, budget and revision."
                )
            raw = response.read(4_000_001)
            if len(raw) > 4_000_000:
                raise ValueError("CodefyUI response exceeds 4 MB.")
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError("Expected a CodefyUI study response.")
            return result
        except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeError):
            raise ValueError(
                "Study connection failed. Check local CodefyUI and session.token. Retry the exact request."
            ) from None
        finally:
            conn.close()

    def _graph(self, graph, revision):
        _, raw, doc = self.ws.graph(graph)
        if digest(raw) != revision:
            raise ValueError("Stale study source. Inspect the graph again.")
        return raw, doc

    def create(
        self, graph, revision, variants, seed=7, repetitions=3, metric="auto", direction="maximize"
    ):
        if type(repetitions) is not int or not 1 <= repetitions <= 8:
            raise ValueError("Use 1..8 repetitions.")
        count = len(variants) * repetitions
        if (
            not 2 <= len(variants) <= 8
            or count > 32
            or type(seed) is not int
            or not 0 <= seed <= 2**32 - repetitions - 10_000
        ):
            raise ValueError(
                "Use 2..8 variants, 1..8 repetitions, at most 32 runs and seeds admitting eval seed +10000 in uint32."
            )
        if metric not in get_args(Metric) or direction not in get_args(Direction):
            raise ValueError("Choose a supported objective.")
        raw, base = self._graph(graph, revision)
        originals, submitted = {}, []
        node_id = None
        for i, spec in enumerate(variants):
            v = Variant.model_validate(spec)
            if v.label in originals or bool(v.graph) != bool(v.revision):
                raise ValueError("Use unique labels and supply graph and revision together.")
            if sum(map(bool, (v.graph, v.candidate_id, v.edits))) != (0 if i == 0 else 1):
                raise ValueError(
                    "First variant is the unedited baseline. Each other variant needs edits, a candidate or a graph."
                )
            if v.candidate_id:
                from .designer import resolve_candidate

                doc = resolve_candidate(self.ws, v.candidate_id)
            elif v.graph:
                _, doc = self._graph(v.graph, v.revision)
            elif v.edits:
                doc = json.loads(graphs.preview(raw, [e.model_dump() for e in v.edits])[0])
            else:
                doc = base
            candidate = _prepare(doc, self.ws.run_dir, node_id)
            task = _node(candidate, "FlowRLEnv")["data"]["params"]["env_id"]
            if not i:
                node_id = _node(candidate, "FlowRLRun")["id"]
                env_id = task
                if metric == "auto":
                    metric = "eval_mean_return" if task == "CartPole-v1" else "eval_env_reward"
            elif task != env_id:
                raise ValueError("Study variants must use the same environment.")
            originals[v.label] = deepcopy(doc)
            submitted.append({"label": v.label, "graph": candidate})
        device = os.getenv("FLOWRL_DEVICE", "cuda:0")
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
            raise ValueError("Set FLOWRL_DEVICE to match the local CodefyUI server.")
        payload = dict(
            objective=dict(node_id=node_id, metric=metric, direction=direction),
            variants=submitted,
            repetitions=repetitions,
            seed=seed,
            options={"device": device},
            budget=dict(
                max_runs=min(32, count + min(count, 4)),
                max_parallel_runs=1,
                max_run_seconds=180,
                max_active_seconds=1800,
            ),
            resume_policy="explicit",
        )
        # The native run ID is independent from FlowRL's report subdirectory.
        # Keep each treatment isolated across studies; retries share its group.
        key = digest(
            json.dumps(
                ["flowrl.studies.v1", revision, payload], sort_keys=True, allow_nan=False
            ).encode()
        )
        groups = {}
        for i, entry in enumerate(submitted):
            group = "study-" + digest(f"{key}-{i}".encode())[:24]
            folder = self.ws.run_dir / group
            if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
                raise ValueError("Invalid study report directory. Check the dedicated runs root.")
            groups[entry["label"]] = group
            _node(entry["graph"], "FlowRLRun")["data"]["params"]["output"] = str(folder)
            if not runtime.invoke(json.dumps(entry["graph"]).encode())["ok"]:
                raise ValueError(f"Native validation failed for {entry['label']}. Check its graph.")
        payload["idempotency_key"] = "flowrl-mcp-" + key
        detail = self._request(body=payload)
        sid = detail["study_id"]
        if (
            not re.fullmatch("[a-f0-9]{32}", sid)
            or detail["idempotency_key"] != payload["idempotency_key"]
        ):
            raise ValueError("Unexpected study identity. Check the local CodefyUI server.")
        self.plans[sid] = (
            (graph, revision, deepcopy(variants)),
            originals,
            detail["request_digest"],
            groups,
        )
        return _summary(detail)

    def _plan(self, sid):
        if sid not in self.plans:
            raise ValueError("Study not attached. Re-submit its exact original plan to reattach.")
        return self.plans[sid]

    def source(self, study_id):
        return deepcopy(self._plan(study_id)[0])

    def variant(self, study_id, label):
        return deepcopy(self._plan(study_id)[1][label])

    def _detail(self, sid):
        _, _, expected, _ = self._plan(sid)
        row = self._request("/" + sid)
        if row["study_id"] != sid or row["request_digest"] != expected:
            raise ValueError("Study identity changed.")
        return row

    def analyze(self, study_id):
        out = _analyze(self._detail(study_id))
        groups = self._plan(study_id)[3]
        for variant in out["variants"]:
            variant["report_group"] = groups[variant["label"]]
        out["reports"] = (
            "Native run IDs differ from report IDs. Use list_assets(runs) in each report_group "
            "and verify summarize_run.task.seed and status. Retries can yield multiple reports "
            "per seed; do not assume a unique match."
        )
        return out

    def manage(self, study_id, action, expected_revision=None, cursor=0):
        row = self._detail(study_id)
        if action == "status":
            return _summary(row)
        if action == "events":
            events = self._request(f"/{study_id}/events?cursor={cursor}&limit=32")
            return dict(
                **_summary(events),
                cursor=events["cursor"],
                events=[{k: e[k] for k in ("type", "cursor", "ts")} for e in events["events"]],
            )
        if action not in ("cancel", "resume") or expected_revision != row["revision"]:
            raise ValueError("Check status and supply the current expected_revision.")
        if action == "resume" and any(
            (self.ws.run_dir / group).is_symlink() for group in self._plan(study_id)[3].values()
        ):
            raise ValueError("Invalid study report directory.")
        return _summary(self._request(f"/{study_id}/{action}", {"expected_revision": expected_revision}))


def register(server, ws, tool):
    ws.studies = StudyClient(ws)

    @tool(write=True)
    def create_study(
        graph: str,
        revision: Revision,
        variants: Annotated[list[Variant], Field(min_length=2, max_length=8)],
        seed: Seed = 7,
        repetitions: Repetitions = 3,
        metric: Metric = "auto",
        direction: Direction = "maximize",
    ) -> dict[str, Any]:
        """Queue a bounded native study on trusted P0/ActorLab copies. First label is baseline, then edits, candidate_id or graph+revision. Training plus 512 evaluation steps."""
        return ws.studies.create(
            graph,
            revision,
            [v.model_dump(exclude_defaults=True) for v in variants],
            seed,
            repetitions,
            metric,
            direction,
        )

    @tool(write=True, destructive=True)
    def manage_study(
        study_id: StudyID,
        action: Literal["status", "events", "cancel", "resume"] = "status",
        expected_revision: StrictInt | None = None,
        cursor: Annotated[int, Field(strict=True, ge=0)] = 0,
    ) -> dict[str, Any]:
        """Check an attached study, read the next events, or cancel/resume at a checked revision. No budget increase."""
        return ws.studies.manage(study_id, action, expected_revision, cursor)

    @tool()
    def analyze_study(study_id: StudyID) -> dict[str, Any]:
        """Summarize matched seed-level objective deltas and descriptive bootstrap intervals for a native study."""
        return ws.studies.analyze(study_id)
