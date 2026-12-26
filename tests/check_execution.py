"""Cross-check saved GUI wires against the port plan and measured call sites."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence/p0p4"
PROJECTS = ROOT / "examples/p0p4"


def read(path):
    return json.loads(path.read_text())


def compare(graph_file, run):
    graph = read(graph_file)
    plan = read(run / "plan.json")
    actual = read(run / "execution.json")
    report = read(run / "report.json")
    assert report["status"] == "completed" and actual == report["canvas"]
    assert plan == actual["plan"]
    nodes = {n["id"]: n for n in graph["nodes"] if n["type"].startswith("RL")}
    assert set(nodes) == {p["id"] for p in plan}, graph_file
    inputs = {(e["target"], e["targetHandle"]): e for e in graph["edges"]}
    ports = 0
    for p in plan:
        idx = p["id"]
        assert p["op"] == nodes[idx]["type"]
        for param, val in p["params"].items():
            assert nodes[idx]["data"]["params"][param] == val, (
                graph_file,
                idx,
                param,
                val,
            )
        assert set(p["inputs"]) == {key for node, key in inputs if node == idx}
        for key, observed in p["inputs"].items():
            edge = inputs[idx, key]
            if edge["source"] in nodes:
                expected = edge["source"] + "." + edge["sourceHandle"]
                assert expected == observed, (graph_file, idx, key, expected, observed)
                ports += 1
    counts = {(c["phase"], c["node"]): c["calls"] for c in actual["counts"]}
    for t in actual["trace"]:
        assert counts[t["phase"], t["node"]] > 0
        assert t["device"] == report["hardware"]["device"]
    (sample,) = [p for p in plan if p["op"] == "RLSample"]
    updates = sample["params"]["updates"]
    steps = sample["params"]["steps"] * updates
    assert counts["collect", sample["id"]] == steps
    assert actual["environment_steps"] == steps * report["config"]["num_envs"]
    executed = 0
    for p in plan:
        if p["op"] != "RLOptimize":
            continue
        expected = updates * p["params"]["repeats"]
        rows = [
            s for row in report["history"] for s in row["steps"] if s["id"] == p["id"]
        ]
        assert counts["update", p["id"]] == len(rows) == expected
        for s in rows:
            assert s["order"] == ["zero_grad", "backward", "clip", "step"]
            assert (run / f"grad-{s['version']}-{s['id']}.pt").is_file()
        executed += expected
    assert executed == actual["version"]
    return dict(
        graph=str(graph_file.relative_to(ROOT)),
        run=str(run.relative_to(ROOT)),
        nodes=len(graph["nodes"]),
        edges=len(graph["edges"]),
        matched_rl_wires=ports,
        steps=actual["environment_steps"],
        updates=executed,
        trace=len(actual["trace"]),
    )


if __name__ == "__main__":
    cases = {
        name: E / "runs" / (name + "-train")
        for name in ("P0", "P3", "P4_World", "P4_SAC", "P4_PPO")
    }
    cases["P1_Camera"] = E / "vision/final/train"
    for name in ("P2_GRU", "P2_LSTM", "P2_Fusion"):
        cases[name] = E / "memory/final" / (name + "-train")
    fc = read(E / "fc/final/runs.json")
    for name, entry in [
        ("FC_Expanded_Final", "25-expanded-train"),
        ("MuJoCo_Expanded_Final", "camera-train"),
    ]:
        cases[name] = E / "fc/runs" / fc[entry]["run"]
    release = read(E / "fc/release/runs.json")
    for name, entry in [
        ("FC_Expanded_Release", "25-expanded-train"),
        ("MuJoCo_Expanded_Release", "camera-train"),
    ]:
        cases[name] = E / "fc/release/runs" / release[entry]["run"]
    out = [compare(PROJECTS / (name + ".json"), run) for name, run in cases.items()]
    out.append(compare(E / "release/P4_SAC.json", E / "release/runs/P4_SAC-train"))
    print(json.dumps(out, indent=2))
