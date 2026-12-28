"""Opt-in CPU experiment on one trusted full-audit run. Never imported by MCP."""

import argparse
import json
from pathlib import Path

import torch
from torchjd.aggregation import PCGrad


def compare(report, audit, seed=0):
    """Check the first recorded scalarization before trying a different aggregation."""
    step = report["history"][0]["steps"][0]
    terms = [c for c in step["components"] if c.get("final")]
    weights = {c["label"]: c["weight"] for c in terms}
    if len(weights) != len(terms) or not 2 <= len(terms) <= 16:
        raise ValueError("Expected 2–16 distinct direct loss inputs.")
    rows, observed = [], []
    for entry in audit.values():
        if not entry["selected"] or entry["frozen"]:
            continue
        ref = entry["before"]

        def vector(t, ref=ref):
            if t is None:
                return torch.zeros_like(ref, dtype=torch.float64).flatten()
            if (
                t.shape != ref.shape
                or not t.is_floating_point()
                or not torch.isfinite(t).all()
            ):
                raise ValueError("Invalid gradient tensor.")
            return t.detach().double().flatten()

        rows.append(
            torch.stack(
                [vector(entry["paths"][name]) * w for name, w in weights.items()]
            )
        )
        observed.append(vector(entry["raw"]))
    jacobian = torch.cat(rows, dim=1)
    raw = torch.cat(observed)
    total = jacobian.sum(0)
    if not torch.isfinite(jacobian).all() or not torch.allclose(
        total, raw, atol=1e-6, rtol=1e-4
    ):
        raise ValueError(
            "Weighted paths do not reproduce the recorded pre-clip gradient."
        )
    if (jacobian.norm(dim=1) == 0).any():
        raise ValueError("Every weighted task must have a nonzero gradient.")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        projected = PCGrad()(jacobian)
    if not torch.isfinite(projected).all():
        raise ValueError("Nonfinite PCGrad output.")
    norms = [float(d.norm()) for d in (total, projected)]
    return {
        "seed": seed,
        "terms": list(weights),
        "coordinates": total.numel(),
        "max_abs_reconstruction_error": float((raw - total).abs().max()),
        "weighted_sum_norm": norms[0],
        "pcgrad_norm": norms[1],
        "cosine": float((total / norms[0]) @ (projected / norms[1]))
        if all(norms)
        else None,
        "term_dots_with_sum": (jacobian @ total).tolist(),
        "term_dots_with_pcgrad": (jacobian @ projected).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "run",
        type=Path,
        help="Trusted local directory with report.json and first grad-*.pt",
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    report = json.loads((args.run / "report.json").read_text())
    step = report["history"][0]["steps"][0]
    if "backward" not in step["order"] or report["canvas"]["audit"] != "full":
        p.error("Require a full backward audit.")
    suffix = "" if "step" in step["order"] else f"-call{int(step['invocation'])}"
    name = f"grad-{int(step['version'])}-{step['id'].replace('/', '_')}{suffix}.pt"
    path = args.run / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
        p.error("Require a regular trusted gradient audit no larger than 64 MiB.")
    audit = torch.load(path, map_location="cpu", weights_only=True)
    print(json.dumps(compare(report, audit, args.seed), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
