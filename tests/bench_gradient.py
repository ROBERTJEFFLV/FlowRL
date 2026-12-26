"""Read real UI run artifacts and check first-step gradient isolation and replay."""

from pathlib import Path
import json

import torch

ROOT = Path("evidence/p0p4/fc")


def audit(name, times):
    graph = json.loads(Path("examples/p0p4", name + ".json").read_text())
    labels = {n["id"]: n["data"].get("label") or n["type"] for n in graph["nodes"]}
    dirs = [next((ROOT / "runs").glob("*T" + time + "Z-*")) for time in times]
    reports = [json.loads((p / "report.json").read_text()) for p in dirs]
    steps = [r["history"][0]["steps"] for r in reports]
    assert [len(r["transitions"]) for r in reports] == [8, 0, 0]
    if name.endswith("_Final"):
        assert [r["canvas"]["environment_steps"] for r in reports] == [8, 0, 0]
        for run, expected in zip(steps, (8, 0, 0), strict=True):
            assert all(step["real_steps"] == expected for step in run)
        assert all(not r["config"]["checkpoint"] for r in reports)
    assert all(s[0]["loss"] == steps[0][0]["loss"] for s in steps)
    assert all(s[0]["terms"] == steps[0][0]["terms"] for s in steps)
    (value,) = (
        key
        for key in steps[0][0]["paths"]
        if key.endswith(".value") or labels[key.split(".")[0]] == "ValueLoss"
    )
    results = dict(
        runs=[p.name for p in dirs],
        first_loss=steps[0][0]["loss"],
        final_loss=[s[-1]["loss"] for s in steps],
        value_path=[
            {labels[k]: v for k, v in s[0]["paths"][value].items()} for s in steps
        ],
        module_max_diff={},
        other_path_max_diff=0,
        restored_max_diff=0,
    )

    def grad(p, i):
        return torch.load(
            next(p.glob(f"grad-{i + 1}-*.pt")), map_location="cpu", weights_only=True
        )

    def diff(a, b):
        if a is None and b is None:
            return 0.0
        return float((a - b).abs().max())

    for i in range(len(steps[0])):
        live, cut, restored = (grad(p, i) for p in dirs)
        assert live.keys() == cut.keys() == restored.keys()
        for key, source in live.items():
            row = cut[key]
            module = labels[key.split(".")[0]]
            fields = ("before", "raw", "clipped", "delta")
            results["restored_max_diff"] = max(
                results["restored_max_diff"],
                *(diff(source[k], restored[key][k]) for k in fields),
                *(
                    diff(v, restored[key]["paths"][k])
                    for k, v in source["paths"].items()
                ),
            )
            if i:
                continue
            assert torch.equal(row["before"], source["before"])
            for loss, original in source["paths"].items():
                changed = row["paths"][loss]
                if loss == value and module in ("Visual", "Memory"):
                    assert changed is None and original is not None
                else:
                    results["other_path_max_diff"] = max(
                        results["other_path_max_diff"], diff(changed, original)
                    )
            metrics = results["module_max_diff"].setdefault(module, {})
            for k in fields:
                metrics[k] = max(metrics.get(k, 0.0), diff(row[k], source[k]))
    assert results["other_path_max_diff"] < 1e-6
    assert results["restored_max_diff"] < 1e-6
    for m, fields in results["module_max_diff"].items():
        assert (fields["raw"] > 0) == (m in ("Visual", "Memory"))
    return results


if __name__ == "__main__":
    checks = dict(
        FC_Explicit=("124542", "124639", "124843"),
        FC_Expanded=("125305", "125317", "125325"),
    )
    latest = ROOT / "final" / "runs.json"
    if latest.exists():
        runs = json.loads(latest.read_text())
        checks["FC_Expanded_Final"] = [
            runs[label]["run"][9:15]
            for label in ("25-expanded-train", "35-cut", "36-restore")
        ]
    result = {k: audit(k, v) for k, v in checks.items()}
    print(json.dumps(result, indent=2))
