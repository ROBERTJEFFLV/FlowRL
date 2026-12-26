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


def detailed(graph, actual):
    """Independently derive the mandatory tensor dependencies for one full batch.

    Model references and step links are schedules, not calls to tensor operators.
    This checker handles the flat, single-batch Round 2 algorithm exports.
    """
    from collections import Counter, defaultdict

    assert (
        actual.get("audit") == "full" and actual.get("trace") and actual.get("reads")
    ), "证据不足，无法完整核验"
    types = {n["id"]: n["type"] for n in graph["nodes"]}
    params = {
        n["id"]: n["data"]["params"]
        for n in graph["nodes"]
        if n["type"].startswith("RL")
    }
    incoming = defaultdict(dict)
    for e in graph["edges"]:
        incoming[e["target"]][e["targetHandle"]] = (e["source"], e["sourceHandle"])
    (sample,) = [n for n in types if types[n] == "RLSample"]
    (run,) = [n for n in types if types[n] == "FlowRLRun"]
    assert params[sample]["updates"] == 1
    steps = params[sample]["steps"]
    counts = {(t["phase"], t["node"]): t["calls"] for t in actual["counts"]}
    seen = defaultdict(dict)
    for t in actual["trace"]:
        key = t["phase"], t["node"]
        assert key in counts and 0 < t["call"] <= counts[key], ("计数缺失", key)
        assert types[t["node"]] == t["op"]
        assert seen[key].setdefault(t["call"], t["version"]) == t["version"], (
            "版本矛盾",
            key,
        )
    reads = Counter()
    for r in actual["reads"]:
        dst = r["target"], r["input"]
        assert incoming[dst[0]].get(dst[1]) == (r["source"], r["port"]), (
            "来源不符",
            dst,
        )
        reads[(r["phase"], *dst, r["version"])] += 1
    versions = defaultdict(list)
    required = Counter()

    def traverse(node, phase, v, cached):
        if node in cached:
            return
        cached.add(node)
        versions[phase, node].append(v)
        for key, (src, port) in incoming[node].items():
            if port in ("model", "step", "group"):
                continue
            required[phase, node, key, v] += 1 + (
                params[node]["horizon"]
                if types[node] == "RLImagine" and key == "state"
                else 0
            )
            if port != "batch":
                traverse(src, phase, v, cached)
        if types[node] in ("RLProbability", "RLClip"):
            for field, (src, _) in incoming[sample].items():
                required[phase, sample, field, v] += 1
                traverse(src, phase, v, cached)

    for _ in range(steps):
        traverse(sample, "collect", 0, set())
        if "critic" in incoming[sample]:
            traverse(incoming[sample]["critic"][0], "bootstrap", 0, set())
            required["bootstrap", sample, "critic", 0] += 1
    ops = []
    step = incoming[run]["optimize"][0]
    while step:
        assert step not in ops
        ops.append(step)
        step = incoming[step].get("previous", (None,))[0]
    v = 0
    for op in reversed(ops):
        if types[op] == "RLSoftUpdate":
            versions["soft", op].extend(
                [v] * sum(k in incoming[op] for k in ("target", "second"))
            )
            continue
        for _ in range(params[op]["repeats"]):
            required["learn", op, "loss", v] += 1
            traverse(incoming[op]["loss"][0], "learn", v, set())
            v += 1
            versions["update", op].append(v)
    if types[incoming[run]["rollout"][0]] == "RLReplay":
        versions["learn", incoming[run]["rollout"][0]].append(0)
    for key, vs in versions.items():
        assert counts.get(key) == len(vs), ("调用数", key, counts.get(key), len(vs))
        for i, version in enumerate(vs, 1):
            assert seen[key].get(i) == version, (
                "追踪或版本不符",
                key,
                i,
                version,
                seen[key].get(i),
            )
    for key, count in required.items():
        assert reads[key] == count, ("实际输入读取不符", key, reads[key], count)
    assert v == actual["version"]
    return dict(
        operators=len(versions),
        calls=sum(map(len, versions.values())),
        reads=sum(required.values()),
    )


def check_cell_instances():
    """Resolve the exported GRU Cell and Gates interfaces independently of CodefyUI."""
    from collections import Counter

    root = ROOT / "evidence/round2/modules/memory"
    doc = read(root / "R2_Cell.json")
    actual = read(root / "R2_Cell/report.json")["canvas"]
    bodies = {"subgraph:" + g["id"]: g for g in doc["subgraphs"]}
    nodes, expected = {}, {}

    def walk(g, prefix=""):
        local = {n["id"]: n for n in g["nodes"]}
        for key, node in local.items():
            if node["type"] in bodies:
                walk(bodies[node["type"]], prefix + key + "/")
            elif node["type"].startswith("RL"):
                nodes[prefix + key] = node

        def resolve(key, port, side):
            scope = local
            path = prefix
            while scope[key]["type"] in bodies:
                body = bodies[scope[key]["type"]]
                (inner,) = [r for r in body["interface"][side] if r["port"] == port]
                path += key + "/"
                scope = {n["id"]: n for n in body["nodes"]}
                key, port = inner["innerNode"], inner["innerPort"]
            return path + key, port

        for e in g["edges"]:
            dst = resolve(e["target"], e["targetHandle"], "inputs")
            if dst[0] in nodes:
                assert dst not in expected
                expected[dst] = resolve(e["source"], e["sourceHandle"], "outputs")

    walk(doc)
    plan = {p["id"]: p for p in actual["plan"]}
    assert nodes.keys() == plan.keys()
    for (node, key), (src, port) in expected.items():
        assert plan[node]["inputs"][key] == src + "." + port, (node, key)
    feeds = Counter()
    for row in actual["reads"]:
        pair = (row["target"], row["input"])
        assert expected[pair] == (row["source"], row["port"]), pair
        feeds[row["phase"], *pair] += 1
    counts = {(r["node"], r["phase"]): r["calls"] for r in actual["counts"]}
    trace = {
        (r["node"], r["phase"], r["call"]) for r in actual["trace"] if r["version"] == 0
    }

    def one(kind):
        (key,) = [k for k, n in nodes.items() if n["type"] == kind]
        return key, nodes[key]["data"]["params"]

    sample, settings = one("RLSample")
    cell, params = one("RLGRU")
    steps = settings["steps"]
    for key, node in nodes.items():
        kind = node["type"]
        if kind == "RLState":
            assert not any(k == key for k, _ in counts)
            continue
        if kind in ("RLOptimize", "RLSample"):
            continue
        calls = steps * params["layers"] if key.count("/") == 2 else 1
        assert counts[key, "learn"] == calls, (key, calls)
        assert all((key, "learn", i) in trace for i in range(1, calls + 1))
        if key.count("/") == 2:
            for phase in ("collect", "check", "bootstrap"):
                assert counts[key, phase] == calls, (phase, key)
    for key, port in expected:
        # Cell functions, initial states and ownership links are declarations.
        if port in ("h_in", "c_in", "cell"):
            continue
        assert feeds["learn", key, port] == (
            steps * params["layers"] if key.count("/") == 2 else 1
        ), (key, port)
    assert counts[sample, "collect"] == counts[cell, "collect"] == steps
    return dict(
        expanded_nodes=len(nodes),
        matched=len(expected),
        actual_reads=sum(feeds.values()),
        gate_calls=steps * params["layers"],
        layers=params["layers"],
        steps=steps,
        states=[n for n in nodes if nodes[n]["type"] == "RLState"],
    )


def round2():
    from copy import deepcopy

    folder = ROOT / "evidence/round2/algorithms"
    out = {}
    for name in ["P0", "P4_World", "P4_PPO", "P4_SAC"]:
        graph = folder / "ui" / (name + ".json")
        run = folder / "runs" / (name + "-train")
        if not (run / "report.json").exists():
            raise FileNotFoundError(run)
        out[name] = compare(graph, run)
        data = read(graph)
        real = read(run / "execution.json")
        out[name].update(detailed(data, real))
        failures = {}
        for mutation in (
            "empty",
            "endpoints",
            "missing_count",
            "source",
            "stale",
            "summary",
            "off",
        ):
            report = deepcopy(real)
            if mutation == "empty":
                report["trace"] = []
            elif mutation == "endpoints":
                report["trace"] = [
                    r for r in report["trace"] if r["op"] in ("RLSample", "RLOptimize")
                ]
            elif mutation == "missing_count":
                report["counts"].pop(1)
            elif mutation == "source":
                report["reads"][0]["source"] = report["reads"][0]["target"]
            elif mutation == "stale":
                next(
                    t
                    for t in report["trace"]
                    if t["phase"] == "learn" and t["version"] > 0
                )["version"] = 0
            else:
                report["audit"] = mutation
            # Both views corrupted identically. Equality alone must not pass.
            execution = deepcopy(report)
            assert execution == report
            try:
                detailed(data, execution)
            except AssertionError as error:
                failures[mutation] = str(error)
            else:
                raise AssertionError(mutation)
        out[name]["rejected"] = failures
        print(name, out[name]["calls"], out[name]["reads"], flush=True)
    out["R2_Cell"] = check_cell_instances()
    print("R2_Cell", out["R2_Cell"])
    import os

    (
        Path(os.environ.get("FLOWRL_CHECK_OUTPUT", folder)) / "execution-check.json"
    ).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if "--round2" in sys.argv:
        round2()
        sys.exit(0)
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
