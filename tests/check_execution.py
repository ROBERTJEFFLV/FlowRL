"""Cross-check saved GUI wires against the port plan and measured call sites."""

from pathlib import Path
import os
import json

ROOT = Path(__file__).resolve().parents[1]
ROUND2 = Path(os.environ.get("FLOWRL_ROUND2_EVIDENCE", ROOT / "evidence/round2"))
E = ROOT / "evidence/p0p4"
PROJECTS = ROOT / "examples/p0p4"


def read(path):
    return json.loads(path.read_text())


def _expand(doc):
    """Resolve the editor's named interfaces, preserving each instance path."""
    bodies = {"subgraph:" + g["id"]: g for g in doc.get("subgraphs", [])}
    nodes, edges = {}, []

    def walk(g, prefix="", stack=()):
        local = {n["id"]: n for n in g["nodes"]}
        assert len(local) == len(g["nodes"]), ("重复节点", prefix)
        for key, node in local.items():
            kind = node["type"]
            path = prefix + key
            if kind.startswith("subgraph:"):
                assert kind in bodies and kind not in stack, ("子图缺失或递归", path)
                walk(bodies[kind], path + "/", (*stack, kind))
            else:
                assert path not in nodes, ("实例路径冲突", path)
                nodes[path] = dict(node, id=path)

        def resolve(key, port, side):
            scope, path = local, prefix
            while scope[key]["type"] in bodies:
                body = bodies[scope[key]["type"]]
                matches = [r for r in body["interface"][side] if r["port"] == port]
                assert len(matches) == 1, ("子图接口需要单独核验", path + key, port)
                path += key + "/"
                scope = {n["id"]: n for n in body["nodes"]}
                key, port = matches[0]["innerNode"], matches[0]["innerPort"]
            return path + key, port

        for edge in g["edges"]:
            src, port = resolve(edge["source"], edge["sourceHandle"], "outputs")
            dst, key = resolve(edge["target"], edge["targetHandle"], "inputs")
            edges.append(
                dict(source=src, sourceHandle=port, target=dst, targetHandle=key)
            )

    walk(doc)
    return dict(nodes=list(nodes.values()), edges=edges)


def compare(graph_file, run):
    graph = _expand(read(graph_file))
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
        period = p["params"].get("every", 1)
        start = p["params"].get("start_at", 1)
        assert period > 0 and start > 0
        mini = p["params"].get("minibatch_envs", 0)
        replay = next((n for n in plan if n["op"] == "RLReplay"), None)
        size = replay["params"]["size"] if replay else report["config"]["num_envs"]
        chunks = (size + mini - 1) // mini if mini else 1
        repeats = p["params"].get("repeats", 1)
        expected = max(0, (updates - start) // period + 1) * repeats * chunks
        assert len(report["history"]) == updates, "逐批校验要求完整训练历史"
        rows = []
        for n, event in enumerate(report["history"], 1):
            local = [s for s in event["steps"] if s["id"] == p["id"]]
            if n < start or (n - start) % period:
                assert len(local) == 1 and local[0].get("skipped") is True
                continue
            assert len(local) == repeats * chunks
            if chunks > 1:
                assert [
                    (s["epoch"], s["minibatch"], s["environments"]) for s in local
                ] == [
                    (epoch + 1, j + 1, min(mini, size - j * mini))
                    for epoch in range(repeats)
                    for j in range(chunks)
                ]
            rows.extend(local)
        assert counts.get(("update", p["id"]), 0) == len(rows) == expected
        for s in rows:
            assert s["order"] == ["zero_grad", "backward", "clip", "step"]
            assert (
                run / f"grad-{s['version']}-{s['id'].replace('/', '_')}.pt"
            ).is_file()
        executed += expected
    assert executed == actual["version"]
    return dict(
        graph=os.path.relpath(graph_file, ROOT),
        run=os.path.relpath(run, ROOT),
        nodes=len(graph["nodes"]),
        edges=len(graph["edges"]),
        matched_rl_wires=ports,
        steps=actual["environment_steps"],
        updates=executed,
        trace=len(actual["trace"]),
    )


def detailed(graph, actual):
    """Reconstruct one complete training batch from the exported graph alone.

    A read binds an output *port and call* to a particular input invocation.
    Schema 1 did not store producer calls and wrote 1 for virtual consumers.
    Validate those archives to their historical contract and flag the limit.
    """
    from collections import Counter, defaultdict

    assert (
        actual.get("audit") == "full"
        and actual.get("trace")
        and actual.get("reads")
        and not actual.get("dropped")
    ), "证据不足，无法完整核验"
    graph = _expand(graph)
    schema = actual.get("trace_schema", 1)
    assert schema in (1, 2), "未知追踪格式"
    types = {n["id"]: n["type"] for n in graph["nodes"]}
    params = {
        n["id"]: n["data"]["params"]
        for n in graph["nodes"]
        if n["type"].startswith("RL")
    }
    incoming = defaultdict(dict)
    used = defaultdict(set)
    for e in graph["edges"]:
        node, key = e["target"], e["targetHandle"]
        assert key not in incoming[node], ("重复输入", node, key)
        incoming[node][key] = (e["source"], e["sourceHandle"])
        used[e["source"]].add(e["sourceHandle"])
    (sample,) = [n for n in types if types[n] == "RLSample"]
    (run,) = [n for n in types if types[n] == "FlowRLRun"]
    assert params[sample]["updates"] == 1 and not actual.get("offline"), (
        "逐端口独立核验范围仅限单批在线训练"
    )
    steps = params[sample]["steps"]
    root = incoming[run]["rollout"][0]
    train_steps = (
        params[root].get("sequence", 1) if types[root] == "RLReplay" else steps
    )
    counts = Counter()
    required, outputs = Counter(), set()
    virtual = Counter()
    loop_owner, inner_axes = object(), object()
    loop_calls = {}

    def emit(phase, node, version, ports=None):
        kind = types[node]
        if kind == "RLInput":
            ports = ["vector", "critic", "goal", "reset"]
            if phase in ("learn", "check"):
                ports.extend(("action", "next", "reward", "terminated", "done"))
            if used[node] & {"pixels", "next_pixels"}:
                ports.append("pixels")
                if phase in ("learn", "check"):
                    ports.append("next_pixels")
        elif kind == "RLLoop":
            ports = ["final", "states"]
            if "initial_memory" in incoming[node]:
                ports.append("memory")
            if "action" in incoming[node]:
                ports.append("actions")
            if "cost" in incoming[node]:
                ports.extend(("costs", "loss"))
        elif ports is None:
            ports = {
                "RLSample": ("action", "logp", "value"),
                "RLReplay": ("sample",),
                "RLClip": ("policy", "value", "entropy"),
                "RLProbability": ("logp", "old", "value", "entropy"),
                "RLGAE": ("advantage", "target"),
                "RLImagine": ("states", "actions"),
                "RLPendulum": ("next_state", "reward"),
                "RLAction": ("action", "logp"),
                "RLDelay": ("y", "h_out"),
                "RLGRU": ("y", "h_out"),
                "RLGRUFields": ("ir", "iz", "inn", "hr", "hz", "hn", "prev"),
                "RLLSTMFields": (
                    "xi",
                    "xf",
                    "xg",
                    "xo",
                    "hi",
                    "hf",
                    "hg",
                    "ho",
                    "prev",
                    "prev_c",
                ),
                "RLLSTM": ("y", "h_out", "c_out"),
                "RLOptimize": ("loss",),
            }.get(kind, ("out",))
            if kind == "RLFunction" and "second" in used[node]:
                ports = ("out", "second")
        counts[phase, node] += 1
        call = counts[phase, node]
        for port in ports:
            outputs.add((phase, node, call, port, version))
        return call

    def need(phase, node, key, version, call, cache, repeats=1):
        src, port = incoming[node][key]
        source_call = None if port == "batch" else visit(src, phase, version, cache)
        if source_call is None:
            assert types[src] == "RLSample" and key == "batch", ("批次来源", node, key)
        else:
            assert (phase, src, source_call, port, version) in outputs, (
                "缺少上游输出",
                phase,
                src,
                port,
                source_call,
            )
        target_phase = "update" if types[node] == "RLOptimize" else phase
        if schema == 1:
            if target_phase != phase or (node == sample and phase != "collect"):
                call = 1
            source_call, target_phase = None, phase
        required[
            phase, src, port, source_call, target_phase, node, key, call, version
        ] += repeats

    def sample_inputs(phase, version, cache, keys):
        if sample not in cache:
            virtual[phase] += 1
            cache[sample] = virtual[phase]
        for key in keys:
            need(phase, sample, key, version, cache[sample], cache)

    def visit(node, phase, version, cache):
        if node in cache:
            return cache[node]
        kind = types[node]
        ports = None
        if kind == "RLLoopFields":
            outer = incoming[cache[loop_owner]]
            ports = ["state", "index"]
            for key, port in (
                ("context", "context"),
                ("controls", "control"),
                ("initial_memory", "memory"),
            ):
                if key in outer:
                    ports.append(port)
        call = cache[node] = emit(phase, node, version, ports)
        if inner_axes in cache:
            loop_calls[phase, node, call] = cache[inner_axes]
        if kind == "RLLoop":
            for key in ("initial", "initial_memory", "context", "controls"):
                if key in incoming[node]:
                    need(phase, node, key, version, call, cache)
            for t in range(params[node].get("horizon", 3)):
                body = {loop_owner: node, inner_axes: (t, 0)}
                for key in (
                    "valid",
                    "reset",
                    "next_state",
                    "next_memory",
                    "action",
                    "cost",
                ):
                    if key in incoming[node]:
                        need(phase, node, key, version, call, body)
            return call
        for key, (_, port) in incoming[node].items():
            if port in ("model", "step", "group") or key in (
                "fn",
                "cell",
                "cell_c",
                "h_in",
                "c_in",
            ):
                continue
            n = 1 + (
                params[node]["horizon"] if kind == "RLImagine" and key == "state" else 0
            )
            need(phase, node, key, version, call, cache, n)
        if kind in ("RLGRU", "RLLSTM", "RLDelay"):
            # Callable cells have no internal tensor graph in the export.
            # An explicit formula gets one fresh cache per layer and step.
            # The h and c outputs of one LSTM call share that cache.
            src = incoming[node].get("cell", (None,))[0]
            gates = src in params
            paired = kind == "RLLSTM" and gates
            assert ("cell_c" in incoming[node]) == paired, (
                "cell/cell_c 必须成对",
                node,
            )
            if gates:
                assert kind != "RLDelay", "RLDelay.cell 只接受脚本"
                times = {"learn": train_steps, "check": steps}.get(phase, 1)
                layers = params[node].get("layers", 1)
                for pos in range(times * layers):
                    t, layer = divmod(pos, layers)
                    if phase in ("collect", "bootstrap"):
                        t = call - 1
                    inner = {inner_axes: (t, layer)} if schema == 2 else {}
                    for key in ("cell", "cell_c") if paired else ("cell",):
                        if schema == 2:
                            need(phase, node, key, version, call, inner)
                        else:
                            # Original GRU reports omitted this last virtual read.
                            visit(incoming[node][key][0], phase, version, inner)
        if kind in ("RLProbability", "RLClip"):
            keys = ["critic"]
            if kind == "RLClip" or "policy_cached" not in cache:
                keys.append("actor")
                if kind == "RLProbability":
                    cache["policy_cached"] = True
            sample_inputs(phase, version, cache, keys)
        return call

    for _ in range(steps):
        visit(sample, "collect", 0, {})
        if "critic" in incoming[sample]:
            sample_inputs("bootstrap", 0, {}, ["critic"])
    if types[root] == "RLReplay":
        call = emit("learn", root, 0)
        if schema >= 2:
            need("learn", root, "batch", 0, call, {})
    if schema == 2 and types[root] == "RLReplay":
        # In this one-batch run the initial buffer was empty. Each physical
        # slot is the flattened [environment, time] index modulo capacity.
        capacity = params[root]["capacity"]
        n = actual["environment_steps"]
        assert n > 0 and n % steps == 0
        envs = n // steps
        collected = {
            (s["env"], t["call"] - 1): s
            for t in actual["trace"]
            if t["node"] == sample and t["port"] == "action"
            for s in t.get("samples", [])
        }
        selections = [
            t for t in actual["trace"] if t["node"] == root and t["port"] == "sample"
        ]
        assert len(selections) == 1, f"需要一条 RLReplay.sample 记录，实际 {len(selections)} 条"
        selection = selections[0]
        rows = selection.get("samples", [])
        length = params[root].get("sequence", 1)
        size = params[root]["size"]
        assert not any(
            0 < p.get("minibatch_envs", 0) < size for p in params.values()
        ), "回放来源校验需要完整批，暂不支持回放后再按环境打乱分批"
        assert selection["shape"][:2] == [size, length]
        assert len(rows) == min(16, size * length), "回放来源缺失"
        for j, row in enumerate(rows):
            slot = row.get("replay_index")
            assert type(slot) is int and 0 <= slot < min(n, capacity), ("回放槽位", j)
            assert (
                row.get("sample_index") == j // length
                and row.get("behavior_version") == 0
            )
            assert row.get("time") == j % length
            assert type(row.get("env")) is int and 0 <= row["env"] < envs, ("环境号", j)
            if j % length:
                prev = rows[j - 1]
                assert (prev["replay_index"] + 1) % capacity == slot, ("序列槽位", j)
                assert row["step"] == prev["step"] + 1, ("时间断点", j)
                assert all(row[k] == prev[k] for k in ("env", "episode")), ("跨回合", j)
            if n <= capacity or length > 1:
                last_write = slot + (n - 1 - slot) // capacity * capacity
                env, time = divmod(last_write, steps)
                assert row["env"] == env, ("回放来源环境", j)
                source = collected.get((env, time))
                if source:
                    for field in ("step", "episode", "behavior_version"):
                        assert source[field] == row[field], ("回放来源", j, field)

        def addresses(samples):
            return [{k: v for k, v in s.items() if k != "values"} for s in samples]

        for t in actual["trace"]:
            if t["phase"] == "learn" and t["op"] == "RLInput":
                assert addresses(t.get("samples", [])) == addresses(rows), (
                    "抽样顺序",
                    t["port"],
                )
    ops = []
    step = incoming[run]["optimize"][0]
    while step:
        assert step not in ops
        ops.append(step)
        step = incoming[step].get("previous", (None,))[0]
    size = (params[root]["size"] if types[root] == "RLReplay"
            else actual["environment_steps"] // steps)
    if any(types[node] in ("RLClip", "RLGAE", "RLProbability") for node in params):
        keys = ["actor"]
        if any(types[node] in ("RLGRU", "RLLSTM", "RLDelay") for node in params):
            keys.append("critic")
        # Before any writes, the old policy is checked once per contiguous
        # chunk using the smallest optimizer budget, even for a short tail.
        width = min(params[op].get("minibatch_envs") or size
                    for op in ops if types[op] == "RLOptimize")
        for _ in range(0, size, width):
            sample_inputs("check", 0, {}, keys)
    v = 0
    for op in reversed(ops):
        if params[op].get("start_at", 1) > 1:
            continue
        if types[op] == "RLSoftUpdate":
            for key in ("target", "second"):
                if key in incoming[op]:
                    emit("soft", op, v, (key,))
            continue
        mini = params[op].get("minibatch_envs", 0)
        chunks = (size + mini - 1) // mini if mini else 1
        for _ in range(params[op].get("repeats", 1) * chunks):
            call = emit("update", op, v + 1)
            need("learn", op, "loss", v, call, {})
            v += 1
    assert v == actual["version"]
    observed = {}
    for item in actual["counts"]:
        key = item["phase"], item["node"]
        assert key not in observed, ("重复计数", key)
        observed[key] = item["calls"]
    assert dict(counts) == observed, (
        "调用数不符",
        counts - Counter(observed),
        Counter(observed) - counts,
    )
    seen = set()
    for t in actual["trace"]:
        assert types.get(t["node"]) == t["op"], ("节点类型", t["node"])
        key = t["phase"], t["node"], t["call"], t["port"], t["version"]
        assert (
            type(t["call"]) is int and type(t["version"]) is int and key not in seen
        ), ("重复或无效输出", key)
        if key[:3] in loop_calls:
            assert (t.get("time"), t.get("layer")) == loop_calls[key[:3]], (
                "循环步或层号不符",
                key,
            )
        if schema >= 2 and t["phase"] == "update":
            assert t.get("version_before") == t["version"] - 1, ("更新前版本", key)
        seen.add(key)
    assert seen == outputs, (
        "端口、调用或版本不符",
        next(iter(outputs - seen), None),
        next(iter(seen - outputs), None),
    )
    reads = Counter()
    for r in actual["reads"]:
        assert ("source_call" in r) == ("target_phase" in r) == (schema == 2), (
            "读取记录格式不符"
        )
        assert type(r["call"]) is int and r["call"] > 0 and type(r["version"]) is int, (
            "读取序号或版本",
            r,
        )
        src_call = r.get("source_call")
        assert src_call is None or type(src_call) is int and src_call > 0, (
            "来源调用号",
            r,
        )
        key = (
            r["phase"],
            r["source"],
            r["port"],
            src_call,
            r.get("target_phase", r["phase"]),
            r["target"],
            r["input"],
            r["call"],
            r["version"],
        )
        reads[key] += 1
    assert required == reads, (
        "实际输入读取不符",
        next(iter(required - reads), None),
        next(iter(reads - required), None),
    )
    return dict(
        trace_schema=schema,
        coverage="端口和调用"
        if schema == 2
        else "旧记录未保存来源调用号，跨阶段读取仅可核对次数",
        operators=len(counts),
        calls=sum(counts.values()),
        reads=sum(required.values()),
        output_ports=len(outputs),
    )


def check_cell_instances():
    """Resolve the exported GRU Cell and Gates interfaces independently of CodefyUI."""
    from collections import Counter

    root = ROUND2 / "modules/memory"
    doc = read(root / "R2_Cell.json")
    actual = read(root / "R2_Cell/report.json")["canvas"]
    if actual.get("trace_schema") == 2:
        return detailed(doc, actual)
    flat = _expand(doc)
    nodes = {n["id"]: n for n in flat["nodes"] if n["type"].startswith("RL")}
    expected = {}
    for edge in flat["edges"]:
        dst = edge["target"], edge["targetHandle"]
        if dst[0] in nodes:
            assert dst not in expected
            expected[dst] = edge["source"], edge["sourceHandle"]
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
        coverage="只核验旧版嵌套实例映射和已记录调用，超出追踪上限的输出未核验",
        dropped=actual.get("dropped", 0),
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

    folder = ROUND2 / "algorithms"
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
            "bad_read_call",
            "no_vector",
            "extra_version",
            "duplicate_port",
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
            elif mutation == "bad_read_call":
                for row in report["reads"]:
                    row["call"] = -999
            elif mutation == "no_vector":
                report["trace"] = [
                    row
                    for row in report["trace"]
                    if (row["op"], row["port"]) != ("RLInput", "vector")
                ]
            elif mutation == "extra_version":
                report["reads"].append(dict(report["reads"][0], version=666))
            elif mutation == "duplicate_port":
                report["trace"].append(dict(report["trace"][0]))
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

    dest = Path(os.environ.get("FLOWRL_CHECK_OUTPUT", "runs/check-round2"))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "execution-check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )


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
