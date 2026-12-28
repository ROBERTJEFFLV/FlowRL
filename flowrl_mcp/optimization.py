"""Optuna proposals, separate-seed replication and reviewed parameter promotion."""

import json
import math
import random
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt

from tools.graph_patch import digest

from . import graphs
from .studies import Direction, Metric, Revision, Seed, StudyID, _node, _prepare


class Axis(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    node: Annotated[str, Field(min_length=1, max_length=256)]
    key: Annotated[str, Field(min_length=1, max_length=48)]
    values: Annotated[list[StrictInt | StrictFloat | StrictBool], Field(min_length=2, max_length=32)]


def _objective(doc, metric):
    env = _node(doc, "FlowRLEnv")["data"]["params"]["env_id"]
    if metric == "auto":
        return "eval_mean_return" if env == "CartPole-v1" else "eval_env_reward"
    return metric


def _point(raw, axes, target):
    """Recover every search dimension from the actual variant, never a user-supplied score."""
    nodes = {n["id"]: n for n in target["nodes"]}
    edits = []
    for axis in axes:
        value = nodes[axis.node]["data"]["params"][axis.key]
        if value not in axis.values:
            return None
        edits.append(dict(node=axis.node, key=axis.key, value=value))
    # Do not give the optimizer credit for unrelated edits.
    if json.loads(graphs.preview(raw, edits)[0]) != target:
        return None
    return tuple(e["value"] for e in edits)


def suggest(ws, graph, revision, space, history, metric, direction, count, sampler_seed):
    try:
        import optuna
    except ImportError:
        raise ValueError("Install requirements-mcp.txt in the MCP interpreter.") from None

    _, raw, doc = ws.graph(graph)
    if digest(raw) != revision:
        raise ValueError("Stale graph. Inspect the latest version before proposing trials.")
    _prepare(doc, ws.run_dir)
    objective = _objective(doc, metric)
    if len({(a.node, a.key) for a in space}) != len(space):
        raise ValueError("Use each parameter once.")
    # Check the complete discrete domain before sampling; reject out-of-budget values.
    for a in space:
        if len(set(a.values)) != len(a.values):
            raise ValueError("Search choices must be distinct.")
        for value in a.values:
            body, _ = graphs.preview(raw, [dict(node=a.node, key=a.key, value=value)])
            _prepare(json.loads(body), ws.run_dir)

    points = {}
    matched = None
    for sid in dict.fromkeys(history):
        source, rev, specs = ws.studies.source(sid)
        if (source, rev) != (graph, revision):
            raise ValueError("History must refer to the same baseline file and revision.")
        record = ws.studies.analyze(sid)
        obj = record["objective"]
        if (obj["metric"], obj["direction"]) != (objective, direction) or record[
            "status"
        ] != "succeeded":
            raise ValueError("Use completed studies with the same metric and direction.")
        seeds = (record["seed"], record["repetitions"])
        if matched is not None and matched != seeds:
            raise ValueError("Use the same training seeds and repetitions for search feedback.")
        matched = seeds
        by_label = {v["label"]: v for v in record["variants"]}
        for spec in specs:
            v = by_label[spec["label"]]
            if not v["eligible"] or spec.get("candidate_id") or spec.get("graph"):
                continue
            point = _point(raw, space, ws.studies.variant(sid, v["label"]))
            if point is not None:
                points.setdefault(point, []).append(v["mean"])
    if history and not points:
        raise ValueError("No completed parameter-only variants match this search space.")

    # Rebuild a small optimizer from verified evidence. The CodefyUI database owns trial results.
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=4, n_ei_candidates=4)
    study = optuna.create_study(direction=direction, sampler=sampler)
    distributions = {
        str(i): optuna.distributions.CategoricalDistribution(a.values) for i, a in enumerate(space)
    }
    for point, scores in points.items():
        study.enqueue_trial({str(i): v for i, v in enumerate(point)})
        trial = study.ask(fixed_distributions=distributions)
        study.tell(trial, sum(scores) / len(scores))

    seen = set(points)
    baseline = _point(raw, space, doc)
    if baseline is not None:
        seen.add(baseline)
    total = math.prod(len(a.values) for a in space)
    requested = min(count, total - len(seen))
    variants = [{"label": "baseline"}]
    sources = {}
    strategy = "TPE" if len(points) >= 4 else "random startup"

    def accept(point, method):
        seen.add(point)
        label = f"trial_{len(variants)}"
        edits = [dict(node=a.node, key=a.key, value=v) for a, v in zip(space, point)]
        variants.append(dict(label=label, edits=edits))
        sources[label] = method

    for _ in range(16):
        if len(sources) == requested:
            break
        trial = study.ask(fixed_distributions=distributions)
        point = tuple(trial.params[str(i)] for i in range(len(space)))
        if point in seen:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            continue
        accept(point, strategy)

    # Repeated TPE draws can all land on the same already evaluated point.
    # Visit distinct mixed-radix ranks without materializing the Cartesian product.
    rng = random.Random(sampler_seed)
    for rank in rng.sample(range(total), min(total, len(seen) + requested)):
        if len(sources) == requested:
            break
        choice = []
        for axis in space:
            rank, idx = divmod(rank, len(axis.values))
            choice.append(axis.values[idx])
        if tuple(choice) not in seen:
            accept(tuple(choice), "untried fallback")
    return dict(
        graph=graph,
        revision=revision,
        metric=objective,
        direction=direction,
        sampler=strategy,
        suggestion_sources=sources,
        exhausted=len(seen) == total,
        feedback_points=len(points),
        variants=variants,
        seed=matched[0] if matched else 7,
        repetitions=matched[1] if matched else 3,
        note="No jobs started. Review variants before create_study. Fewer suggestions may be returned for a small or exhausted space.",
    )


def evaluate(ws, study_id, label, seed, repetitions):
    graph, revision, variants = ws.studies.source(study_id)
    source = ws.studies.analyze(study_id)
    original = source["objective"]
    if source["status"] != "succeeded" or not original["metric"].startswith("eval_"):
        raise ValueError("Use a successful study with an evaluation objective.")
    eligible = {v["label"] for v in source["variants"] if v["eligible"]}
    chosen = next((v for v in variants[1:] if v["label"] == label), None)
    if chosen is None or not {label, variants[0]["label"]} <= eligible:
        raise ValueError("Select an eligible candidate and baseline.")

    # FlowRL seeds the post-training rollout at training seed + 10000.
    def used(first, n):
        return {s + offset for s in range(first, first + n) for offset in (0, 10000)}

    new = used(seed, repetitions)
    if new & used(source["seed"], source["repetitions"]):
        raise ValueError("Choose new seeds disjoint from both original training and evaluation.")
    if chosen.get("candidate_id"):
        from .designer import resolve_candidate

        if resolve_candidate(ws, chosen["candidate_id"]) != ws.studies.variant(study_id, label):
            raise ValueError("Candidate changed. Create a fresh study.")
    args = [variants[0], chosen]
    result = ws.studies.create(
        graph, revision, args, seed, repetitions, original["metric"], original["direction"]
    )
    ws.replications[result["study_id"]] = (study_id, label)
    return dict(
        **result,
        source_study=study_id,
        candidate=label,
        note="Fresh training and evaluation seeds relative to this source study only. Check for reuse across other experiments.",
    )


def promote(ws, study_id):
    ref = ws.replications.get(study_id)
    if not ref:
        raise ValueError("Use evaluate_candidate first. Only attached replications can be reviewed.")
    parent, label = ref
    graph, revision, variants = ws.studies.source(study_id)
    row = ws.studies.analyze(study_id)
    if row["status"] != "succeeded" or len(row["paired"]) != 1:
        raise ValueError("Wait for a successful two-variant replication.")
    pair = row["paired"][0]
    if pair["label"] != label or not pair["complete"] or not pair["ci95"]:
        raise ValueError("Incomplete paired evidence.")
    edits = variants[1].get("edits")
    if not edits:
        return dict(written=False, reason="Structural candidate. Review its editor_plan in CodefyUI.")
    lo, hi = pair["ci95"]
    objective = row["objective"]
    if objective["metric"] not in (
        "eval_mean_return",
        "eval_env_reward",
        "eval_reward",
        "eval_mae",
        "eval_tracking",
    ):
        raise ValueError("Use an evaluation quality metric, not a frame or termination count.")
    maximize = objective["direction"] == "maximize"
    if not (lo > 0 if maximize else hi < 0):
        return dict(
            written=False, paired=pair, reason="Exploratory interval does not favor the candidate."
        )
    original = ws.studies.analyze(parent)
    observed = next((p for p in original["paired"] if p["label"] == label), None)
    if (
        original["status"] != "succeeded"
        or original["objective"] != objective
        or not observed
        or not observed["complete"]
    ):
        raise ValueError("Source study no longer supplies matching evidence.")
    gain = observed["mean_delta"]
    if not (gain > 0 if maximize else gain < 0):
        return dict(
            written=False,
            paired=pair,
            source_pair=observed,
            reason="Source study and replication do not both favor the candidate.",
        )
    _, raw, _ = ws.graph(graph)
    if digest(raw) != revision:
        raise ValueError("Stale baseline. Repeat the study for the new graph.")
    proposal = ws.preview(graph, edits)
    if proposal["current"] != revision:
        ws.plans.pop(proposal.get("plan_id"), None)
        raise ValueError("Baseline changed during review.")
    return dict(
        **proposal,
        source_study=parent,
        replication=study_id,
        paired=pair,
        source_pair=observed,
        objective=objective,
        note="Review changes, compute budgets and other metrics. Only apply_patch writes parameters. No weights replaced.",
    )


def register(server, ws, tool):
    ws.replications = {}

    @tool()
    def suggest_parameters(
        graph: str,
        revision: Revision,
        space: Annotated[list[Axis], Field(min_length=1, max_length=6)],
        history: Annotated[list[StudyID], Field(max_length=12)] | None = None,
        metric: Metric = "auto",
        direction: Direction = "maximize",
        count: Annotated[int, Field(strict=True, ge=1, le=3)] = 2,
        sampler_seed: Seed = 7,
    ) -> dict[str, Any]:
        """Suggest Optuna discrete parameter variants, optionally learning from attached same-seed studies. Review then pass variants to create_study."""
        return suggest(ws, graph, revision, space, history or [], metric, direction, count, sampler_seed)

    @tool(write=True)
    def evaluate_candidate(
        study_id: StudyID,
        label: str,
        seed: Seed,
        repetitions: Annotated[int, Field(strict=True, ge=2, le=8)] = 5,
    ) -> dict[str, Any]:
        """Queue baseline and candidate retraining on separate seeds for validation. This creates two runs per repetition."""
        return evaluate(ws, study_id, label, seed, repetitions)

    if ws.write:

        @tool()
        def promote_candidate(study_id: StudyID) -> dict[str, Any]:
            """Review a replication from evaluate_candidate. Return an apply_patch plan only for supported parameter changes; never write directly."""
            return promote(ws, study_id)
