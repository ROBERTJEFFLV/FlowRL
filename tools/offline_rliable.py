"""Optional, standalone rliable analysis of independent tasks with paired seeds."""

import argparse
import json
import math
import re
from importlib.metadata import version
from pathlib import Path


def _observations(variant, seeds, seen_runs):
    scores = {}
    if variant["eligible"] is not True or variant["missing"] != 0:
        raise ValueError("Every selected variant must have all scheduled scores.")
    for obs in variant["observations"]:
        seed, value, run = obs["seed"], obs["value"], obs["run_id"]
        if type(seed) is not int or seed in scores or seed not in seeds:
            raise ValueError("Invalid, duplicate or unexpected seed.")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Expected finite numeric scores.")
        if not isinstance(run, str) or not run or run in seen_runs:
            raise ValueError("Missing or reused run ID.")
        scores[seed] = value
        seen_runs.add(run)
    if scores.keys() != seeds:
        raise ValueError("Missing scheduled seed.")
    return scores


def _matrix(studies, candidate):
    if not isinstance(studies, list) or not 2 <= len(studies) <= 64:
        raise ValueError("Supply 2–64 independent task results from analyze_study.")
    seen_runs, seen_studies = set(), set()
    columns, tasks = [], []
    for study in studies:
        sid = study["study_id"]
        if (
            not re.fullmatch("[a-f0-9]{32}", sid)
            or sid in seen_studies
            or study["status"] != "succeeded"
        ):
            raise ValueError("Expected distinct succeeded studies.")
        seen_studies.add(sid)
        n, start = study["repetitions"], study["seed"]
        if (
            type(n) is not int
            or not 2 <= n <= 8
            or type(start) is not int
            or not 0 <= start < 2**32
        ):
            raise ValueError(
                "Each task must have 2–8 seed pairs and a uint32 start seed."
            )
        seeds = {(start + i) % 2**32 for i in range(n)}
        direction = study["objective"]["direction"]
        metric = study["objective"]["metric"]
        if (
            direction not in ("maximize", "minimize")
            or not re.fullmatch(r"\w{1,64}", metric)
            or metric == "auto"
        ):
            raise ValueError("Expected an explicit metric and direction.")
        variants = {v["label"]: v for v in study["variants"]}
        if not 2 <= len(variants) == len(study["variants"]) <= 8 or not all(
            re.fullmatch(r"[\w.-]{1,48}", name) for name in variants
        ):
            raise ValueError("Expected distinct variant labels.")
        baseline = next(iter(variants))
        if candidate not in variants or candidate == baseline:
            raise ValueError("Choose a non-baseline candidate present in every task.")
        signature = baseline, set(variants), seeds, direction
        if not columns:
            expected = signature
        elif signature != expected:
            raise ValueError(
                "Align baseline, labels, seeds and direction across tasks."
            )
        a, b = (
            _observations(variants[name], seeds, seen_runs)
            for name in (baseline, candidate)
        )
        scores = [
            0.5 if a[k] == b[k] else float((b[k] > a[k]) == (direction == "maximize"))
            for k in sorted(seeds)
        ]
        columns.append(scores)
        tasks.append(
            {
                "study_id": sid,
                "metric": metric,
                "wins": scores.count(1),
                "ties": scores.count(0.5),
                "losses": scores.count(0),
            }
        )
    return baseline, direction, columns, tasks


def analyze(studies, candidate):
    """Pre-pair outcomes, then bootstrap each task column independently."""
    baseline, direction, columns, tasks = _matrix(studies, candidate)
    import numpy as np
    from rliable import library

    # rliable 1.2.0 StratifiedBootstrap.update_indices uses np.random.choice
    # directly. Scope the legacy generator to this single-threaded CLI.
    old_state = np.random.get_state()
    try:
        np.random.seed(0)
        point, intervals = library.get_interval_estimates(
            {"paired": np.array(columns).T},
            lambda values: np.array([values.mean()]),
            reps=4000,
            task_bootstrap=False,
            method="percentile",
            confidence_interval_size=0.95,
        )
    finally:
        np.random.set_state(old_state)
    return {
        "baseline": baseline,
        "candidate": candidate,
        "direction": direction,
        "paired_win_score": float(point["paired"][0]),
        "ci95": intervals["paired"][:, 0].tolist(),
        "tasks": tasks,
        "pairs_per_task": len(columns[0]),
        "bootstrap_seed": 0,
        "replicates": 4000,
        "versions": {name: version(name) for name in ("rliable", "arch", "numpy")},
        "note": "Equal weight per task. Ties count half. Exploratory interval conditional on this fixed task suite. Independent tasks and seeds assumed, not verified.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "studies",
        type=Path,
        help="JSON array of complete analyze_study outputs, one per independent task",
    )
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    try:
        result = analyze(
            json.loads(args.studies.read_text(encoding="utf-8")), args.candidate
        )
    except ImportError:
        parser.error("Install the optional dependencies in docs/mcp-statistics.md.")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(f"Invalid study input: {exc}")
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
