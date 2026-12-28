"""Bounded per-step diagnostics on saved JSON. No training imports or tensor loads."""

import math
from collections import Counter
from typing import Annotated, Any, Literal

from pydantic import Field

from .reports import _history, _identities, _label, _map, _number, _numbers, _rows

Run = Annotated[str, Field(min_length=1, max_length=321)]
Label = Annotated[str, Field(min_length=1, max_length=160)]
Index = Annotated[int, Field(ge=0, strict=True)]
Hypothesis = Literal["path_removed", "path_restored", "reproduced"]
_STATES = ("冻结", "未选", "无路径", "未采集", "零梯度", "已求导")
_MAX_ROWS = 16


def _step(report, history_index, step_index):
    history = _history(report)
    if history_index >= len(history):
        return {}
    steps = _rows(history[history_index], "steps")
    return steps[step_index] if step_index < len(steps) else {}


def _path(step, module, term):
    row = _map(_map(step.get("paths")).get(term))
    state = _map(step.get("status")).get(module)
    if state not in ("无路径", "零梯度", "已求导") or module not in row:
        return "unknown", None
    if row[module] is None:
        return "no_path", None
    n = _number(row[module])
    if n is None or n < 0:
        return "unknown", None
    return ("zero" if n == 0 else "nonzero"), n


def _diagnose(step, module=None):
    if not step or "backward" not in _rows_order(step):
        return {
            "available": False,
            "reason": "Choose a recorded backward step with full audit.",
        }
    modules, paths = [], []
    counts = Counter()
    total_paths = 0
    for name, state in _map(step.get("status")).items():
        if not _label(name) or (module and name != module):
            continue
        state = state if state in _STATES else "unknown"
        counts[state] += 1
        if len(modules) < _MAX_ROWS:
            modules.append(
                {
                    "module": name,
                    "state": state,
                    "delta": _number(_map(step.get("delta")).get(name)),
                }
            )
    for term, row in _map(step.get("paths")).items():
        if not _label(term):
            continue
        for name in _map(row):
            if not _label(name) or (module and name != module):
                continue
            total_paths += 1
            if len(paths) < _MAX_ROWS:
                state, norm = _path(step, name, term)
                paths.append(
                    {"term": term, "module": name, "state": state, "norm": norm}
                )
    return dict(
        available=bool(counts),
        optimizer=_label(step.get("id")),
        stepped="step" in _rows_order(step),
        **_numbers(step, "version invocation loss norm clip clipped action_grad"),
        states=dict(counts),
        modules=modules,
        paths=paths,
        omitted_modules=sum(counts.values()) - len(modules),
        omitted_paths=total_paths - len(paths),
        note="Raw per-term norms before weighting. Delta measures parameter change. Filter by module for detail.",
    )


def _rows_order(step):
    return step["order"] if isinstance(step.get("order"), list) else []


def _weights(step):
    # Nested RLSums can contain intermediate terms; use only direct final inputs.
    weights = {}
    for component in _rows(step, "components"):
        term = _label(component.get("label"))
        if term and component.get("final") is True:
            weights[term] = (
                None if term in weights else _number(component.get("weight"))
            )
    return weights


def _conflicts(step, module=None):
    weights = _weights(step)
    pairs = []
    total = negative = effective_negative = effective = 0
    for pair in _rows(step, "conflicts"):
        name, left, right = (_label(pair.get(k)) for k in ("module", "left", "right"))
        cosine = _number(pair.get("cosine"))
        if (module and name != module) or not all((name, left, right)) or left == right:
            continue
        if cosine is None or abs(cosine) > 1:
            continue
        total += 1
        negative += int(cosine < 0)
        a, b = weights.get(left), weights.get(right)
        weighted = dot = None
        x, y = _path(step, name, left)[1], _path(step, name, right)[1]
        if a and b and x and y:
            weighted = cosine if (a > 0) == (b > 0) else -cosine
            # G_ij = ||g_i|| ||g_j|| cos(theta), for this module alone.
            dot = _number(weighted * abs(a) * x * abs(b) * y)
            effective += 1
            effective_negative += int(weighted < 0)
        pairs.append(
            {
                "module": name,
                "left": left,
                "right": right,
                "raw_cosine": cosine,
                "left_weight": a,
                "right_weight": b,
                "weighted_cosine": weighted,
                "weighted_dot": dot,
            }
        )
        if len(pairs) > _MAX_ROWS:
            pairs.sort(key=_priority)
            pairs.pop()
    return {
        "measured_pairs": total,
        "negative_raw": negative,
        "weighted_pairs": effective,
        "negative_weighted": effective_negative,
        "pairs": sorted(pairs, key=_priority),
        "omitted": total - len(pairs),
        "note": "Module-local, pre-clip pairs. Null weighted direction means zero or unavailable. Negative cosine alone does not establish harm."
        if total
        else "No defined pair recorded. Check shared trainable paths, full audit and step indices.",
    }


def _priority(pair):
    c = pair["weighted_cosine"]
    return (c is None, pair["raw_cosine"] if c is None else c)


def _verify(a, b, module, term, hypothesis):
    left, right = _identities(a), _identities(b)
    x, y = _step(a, 0, 0), _step(b, 0, 0)
    same_graph = hypothesis == "reproduced"
    checks = {
        k: k in left and left[k] == right.get(k) for k in ("initial", "batch", "rng")
    }
    checks["expected_graph_relation"] = (
        "graph" in left
        and "graph" in right
        and (left["graph"] == right["graph"]) == same_graph
    )
    checks["fixed_full"] = all(
        r.get("status") == "completed"
        and _map(r.get("canvas")).get("offline") is True
        and r["canvas"].get("audit") == "full"
        for r in (a, b)
    )
    checks["same_first_backward"] = (
        bool(_label(x.get("id")))
        and x["id"] == y.get("id")
        and "backward" in _rows_order(x)
        and _rows_order(x) == _rows_order(y)
        and all(
            _number(x.get(k)) is not None and x[k] == y.get(k)
            for k in ("version", "invocation")
        )
    )
    m, n = _number(x.get("loss")), _number(y.get("loss"))
    checks["same_first_loss"] = (
        m is not None
        and n is not None
        and math.isclose(m, n, rel_tol=1e-6, abs_tol=1e-8)
    )
    u, v = _weights(x), _weights(y)
    checks["same_final_weights"] = (
        bool(u.get(term)) and u == v and None not in u.values()
    )
    before, after = _path(x, module, term), _path(y, module, term)
    checks["measured"] = all(p[0] != "unknown" for p in (before, after))
    verdict = "inconclusive"
    if all(checks.values()):
        if same_graph:
            match = before[0] == after[0] and (
                before[1] is None
                or math.isclose(before[1], after[1], rel_tol=1e-6, abs_tol=1e-8)
            )
        else:
            expected = (
                ("nonzero", "no_path")
                if hypothesis == "path_removed"
                else ("no_path", "nonzero")
            )
            match = (before[0], after[0]) == expected
        verdict = "supported" if match else "contradicted"
    return {
        "hypothesis": hypothesis,
        "verdict": verdict,
        "checks": checks,
        "baseline": {"first_loss": m, "state": before[0], "norm": before[1]},
        "candidate": {"first_loss": n, "state": after[0], "norm": after[1]},
        "note": "First-step observation only. Recorded hashes are not independently verified. Multiple graph edits, implementation or device changes may confound attribution.",
    }


def register(server, ws, tool):
    @tool()
    def diagnose_gradients(
        run_id: Run,
        module: Label | None = None,
        history_index: Index = 0,
        step_index: Index = 0,
    ) -> dict[str, Any]:
        """Inspect one backward step. Return module IDs, raw loss paths, clipping and parameter deltas. Indices start at zero."""
        return _diagnose(_step(ws.report(run_id), history_index, step_index), module)

    @tool()
    def analyze_conflicts(
        run_id: Run,
        module: Label | None = None,
        history_index: Index = 0,
        step_index: Index = 0,
    ) -> dict[str, Any]:
        """Rank loss pairs by weighted cosine on one module or all modules in one recorded step. Indices start at zero."""
        return _conflicts(_step(ws.report(run_id), history_index, step_index), module)

    @tool()
    def verify_hypothesis(
        baseline: Run,
        candidate: Run,
        module: Label,
        term: Label,
        hypothesis: Hypothesis,
    ) -> dict[str, Any]:
        """Check first-step term-to-module path removal/restoration or same-graph norm reproduction in two full fixed-batch runs. Use IDs from diagnose_gradients."""
        if baseline == candidate:
            raise ValueError("Select two distinct runs.")
        return _verify(
            ws.report(baseline), ws.report(candidate), module, term, hypothesis
        )
