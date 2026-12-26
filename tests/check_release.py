"""Compare final-build UI artifacts, including a clean backend restart."""

import json
import os
from pathlib import Path
import torch
from check_execution import ROOT, read, detailed, compare
from check_round2 import discrete, same, load
import check_canvas as ref


def cartpole(base):
    root = base / "release"

    def run(name):
        return root / "runs" / name

    def report(name):
        return read(run(name) / "report.json")

    def ck(name, part="latest"):
        return load(run(name) / (part + ".pt"))

    graph = root / "Release.json"
    doc = read(graph)
    ids = {n["data"].get("label", n["type"]): n["id"] for n in doc["nodes"]}
    bundle = (root / "bundle.txt").read_text().strip()
    assert bundle == (root / "reload-bundle.txt").read_text().strip()
    # The archived runs refer to their own deployment. Verify today's separately.
    from test_editor_release import test_editor_release

    manifest = (base / "ui/release/entry.sha256").read_text().splitlines()
    assert "vendor/CodefyUI/frontend/dist" + bundle in {
        line.split(maxsplit=1)[1] for line in manifest
    }
    test_editor_release()
    out = dict(
        bundle=bundle,
        structure=compare(graph, run("06-train")),
        ports=detailed(doc, report("06-train")["canvas"]),
        numerical=discrete(run("06-train"), ids),
    )
    stop = report("05-stop")
    assert (
        stop["status"] == "cancelled"
        and len(stop["history"]) == ck("05-stop")["update"]
    )
    out["cancel_completed"] = len(stop["history"])
    first = ck("06-train")
    assert report("10-reloaded-eval")["canvas"]["environment_steps"] == 48
    assert report("11-resume")["canvas"]["version"] == 4
    for k in ("modules", "optim", "version"):
        same(first[k], ck("11-resume", "initial")[k])
        for name in ("07-offline", "09-back", "back"):
            same(first[k], ck(name)[k])
    rows = {}
    for name in ("07-offline", "08-double", "09-back", "cut", "back"):
        record = report(name)
        assert record["canvas"]["environment_steps"] == 0
        r = record["history"][0]["steps"][0]
        value = r["paths"][ids["RLClip"] + ".value"]
        diffs = {}
        grad = load(next(run(name).glob("grad-1-*.pt")))
        basegrad = load(next(run("06-train").glob("grad-1-*.pt")))
        for label in ("Actor", "Critic", "Shared"):
            diffs[label] = sum(
                int(torch.count_nonzero(v["delta"] - basegrad[k]["delta"]))
                for k, v in grad.items()
                if k.startswith(ids[label] + ".")
            )
        rows[name] = dict(
            loss=r["loss"],
            shared=value[ids["Shared"]],
            critic=value[ids["Critic"]],
            changed_delta=diffs,
        )
        if name == "cut":
            for key, v in grad.items():
                if key.startswith(ids["Shared"] + "."):
                    assert v["paths"][ids["RLClip"] + ".value"] is None
                same(
                    v["paths"][ids["RLClip"] + ".policy"],
                    basegrad[key]["paths"][ids["RLClip"] + ".policy"],
                )
    a, b = rows["07-offline"], rows["cut"]
    assert (
        a["shared"] > 0
        and b["shared"] is None
        and a["critic"] == b["critic"]
        and a["loss"] == b["loss"]
    )
    assert b["changed_delta"]["Shared"] and not (
        b["changed_delta"]["Actor"] or b["changed_delta"]["Critic"]
    )
    assert (
        rows["08-double"]["loss"] != a["loss"] and rows["09-back"] == rows["back"] == a
    )
    out["edits"] = rows
    print(rows)
    return out


def continuous(base):
    root = base / "sac"
    ref.E = root
    ref.R = root / "runs"
    graph = root / "ui/P4_SAC.json"
    folder = ref.R / "P4_SAC-train"
    checks = compare(graph, folder)
    checks.update(detailed(read(graph), read(folder / "execution.json")))
    ids = ref.names("P4_SAC")
    for label in ("train", "tau", "back"):
        case = "P4_SAC-" + label
        checks[label] = ref.audit("P4_SAC", case, {})
        row = ref.report(case)["history"][0]["steps"][1]
        assert row["action_grad"] > 0
        assert row["delta"][ids["Q1"]] == row["delta"][ids["Q2"]] == 0
        checks[label]["action_grad"] = row["action_grad"]
    print("nonzero actor action gradient", checks["train"]["action_grad"])
    return checks


if __name__ == "__main__":
    import sys

    base = ROOT / "evidence/round2"
    for section, fn in [("release", cartpole), ("sac", continuous)]:
        if len(sys.argv) > 1 and section != sys.argv[1]:
            continue
        result = fn(base)
        dest = Path(os.environ.get("FLOWRL_CHECK_OUTPUT", "runs/check-round2"))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / (section + "-numbers.json")).write_text(
            json.dumps(result, indent=2) + "\n"
        )
