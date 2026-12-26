"""Validate measurements from gui_regular/viewport and the UI comparison campaign."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def read(file):
    return json.loads(file.read_text())


def reference(folder):
    """Independent CPU calculation from the saved CartPole observations and initial weights."""
    graph = read(folder / "graph.json")
    state = torch.load(folder / "initial.pt", map_location="cpu", weights_only=True)[
        "modules"
    ]
    batch = torch.load(folder / "batch.pt", map_location="cpu", weights_only=True)[
        "data"
    ]
    params = {
        n["data"]["label"]: state[n["id"]]
        for n in graph["nodes"]
        if n["type"] == "RLLayer"
    }
    shared = params["Shared"]
    z = F.linear(batch["observation"], shared["0.weight"], shared["0.bias"]).tanh()
    law = torch.distributions.Categorical(logits=F.linear(z, **params["Actor"]))
    ratio = (
        (law.log_prob(batch["action"]) - batch["action_log_prob"]).exp().unsqueeze(-1)
    )
    v, nxt = batch["state_value"], batch["next"]
    adv = nxt["reward"] + 0.99 * (~nxt["terminated"]) * nxt["state_value"] - v
    for j in range(adv.shape[1] - 2, -1, -1):
        adv[:, j] += 0.99 * 0.95 * (~nxt["done"][:, j]) * adv[:, j + 1]
    target = v + adv
    a = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-6)
    return (
        -torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a).mean(),
        F.smooth_l1_loss(F.linear(z, **params["Critic"]), target),
        -law.entropy().mean(),
    )


def compare(folder):
    reference_terms = reference(folder / "initial")
    runs = [folder / part for part in ("fixed", "altered", "restored")]
    traces = [read(run / "execution.json") for run in runs]
    base, changed, restored = traces
    assert base["identity"] == changed["identity"] == restored["identity"]
    assert all(t["environment_steps"] == 0 and t["offline"] for t in traces)
    assert base["trace"] == restored["trace"]
    assert base["reads"] == changed["reads"] == restored["reads"]
    first = next(
        i
        for i, (a, b) in enumerate(zip(base["trace"], changed["trace"], strict=True))
        if a != b
    )
    losses, states = [], []
    for path, data in zip(runs, traces):
        node = next(
            n for n in read(path / "graph.json")["nodes"] if n["type"] == "RLSum"
        )
        weights = node["data"]["params"]
        y = data["trace"][first]
        assert (y["node"], y["port"], y["version"], y["call"]) == (
            node["id"],
            "out",
            0,
            1,
        )
        expected = sum(t * weights[k] for t, k in zip(reference_terms, "abc"))
        error = abs(float(expected) - y["values"][0])
        assert error < 1e-5
        losses.append(
            dict(
                b=weights["b"],
                cpu=float(expected),
                actual=y["values"][0],
                absolute_error=error,
            )
        )
        states.append(
            torch.load(path / "latest.pt", map_location="cpu", weights_only=True)[
                "modules"
            ]
        )

    def differences(other):
        return sum(
            int((t != other[n][k]).sum())
            for n, group in states[0].items()
            for k, t in group.items()
        )

    assert differences(states[1]) > 0 and differences(states[2]) == 0
    return dict(
        identity=base["identity"],
        phase=y["phase"],
        first_index=first,
        port=y["node"] + ".out",
        version=0,
        call=1,
        reads=len(data["reads"]),
        trace_records=len(data["trace"]),
        losses=losses,
        different_elements=[differences(s) for s in states],
    )


def matrix(folder):
    checks = []
    for w, h in ((1366, 768), (1920, 1080)):
        for zoom in (75, 100, 125):
            key = f"{w}x{h}-{zoom}"
            case = read(folder / (key + ".json"))
            graph = read(folder / (key + "-graph.json"))
            assert case["viewport"] == dict(width=w, height=h)
            assert abs(case["selected"]["zoom"] * 100 - zoom) < 0.1
            assert (
                len(graph["edges"]) == case["edges"] == 2
                and "preview" in case["preview"]
            )
            stages = (
                "selected",
                "wired",
                "drawer",
                "fit",
                "sidebar_closed",
                "bottom_closed",
            )
            assert all(case[s]["hit"] == "hit" for s in stages)
            checks.append(
                dict(
                    view=key,
                    bundle=case["bundle"],
                    hits=len(stages),
                    edges=case["edges"],
                )
            )
    return checks


def screen(folder):
    graph = read(folder / f"Regular{folder.name}.json")
    assert (len(graph["nodes"]), len(graph["edges"])) == (15, 20)
    train = read(folder / "train/report.json")
    evaluated = read(folder / "eval/report.json")
    assert train["history"][0]["frames"] == evaluated["evaluation"]["frames"] == 8
    assert evaluated["restored_update"] == 1
    for label, expected in (("applied", 2), ("undo", 1)):
        nodes = read(folder / (label + ".json"))["nodes"]
        reward = next(n for n in nodes if n["type"] == "FlowRLReward")
        assert reward["data"]["params"]["base_weight"] == expected
    trial = read(folder / "trial.json")
    assert abs(trial["after"] - trial["before"] - trial["raw"]) < 1e-5
    assert not trial["events"]
    return dict(
        train=train["run_dir"].split("/")[-1],
        evaluation=evaluated["run_dir"].split("/")[-1],
        trial=trial,
        loss=train["history"][0]["loss"],
    )


def cut_edge(folder):
    paths = [folder / part for part in ("direct", "cut", "back")]
    reports = [read(path / "report.json") for path in paths]
    assert all(
        r["canvas"]["identity"] == reports[0]["canvas"]["identity"]
        and r["canvas"]["environment_steps"] == 0
        for r in reports
    )
    steps = [r["history"][0]["steps"][0] for r in reports]
    assert steps[0]["loss"] == steps[1]["loss"] == steps[2]["loss"]
    labels = {
        n["data"]["label"]: n["id"]
        for n in read(folder / "Regular1920.json")["nodes"]
        if n["type"] in ("RLLayer", "RLMath")
    }
    gradients = [step["paths"][labels["Error"] + ".out"] for step in steps]
    assert gradients[0] == gradients[2] and all(
        v is None for v in gradients[1].values()
    )
    assert gradients[0][labels["Predict"]] > 0
    weights = [
        torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
        for path in paths
    ]
    exact = {}
    for key in ("modules", "optim"):
        try:
            torch.testing.assert_close(weights[0][key], weights[2][key], atol=0, rtol=0)
        except AssertionError as err:
            exact[key] = {"bitwise": False, "error": str(err)}
        else:
            exact[key] = {"bitwise": True}
        torch.testing.assert_close(weights[0][key], weights[2][key], atol=1e-5, rtol=0)
    differences = {
        node: sum(
            int((v != weights[1]["modules"][node][k]).sum()) for k, v in group.items()
        )
        for node, group in weights[0]["modules"].items()
    }
    assert all(differences[labels[n]] == 0 for n in ("Actor", "Critic"))
    assert all(differences[labels[n]] > 0 for n in ("CNN", "Predict"))
    return dict(
        loss=steps[0]["loss"],
        different_elements=differences,
        gradients=gradients,
        predict_change=[s["delta"][labels["Predict"]] for s in steps],
        restored=exact,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--screens-only", action="store_true")
    args = parser.parse_args()
    root = args.folder
    result = dict(
        matrix=matrix(root / "matrix-final"),
        screens=[screen(root / w) for w in ("1366", "1920")],
    )
    if not args.screens_only:
        result.update(compare=compare(root / "after"), cut=cut_edge(root / "1920"))
    print(json.dumps(result, indent=2))
