"""Static, side-effect-free checks shared by the canvas, CLI and agent.

Work on the editor's *expanded* graph. Never build a model, import a script,
connect a simulator, or infer a dynamic function's return shape.
"""

from __future__ import annotations

from collections import defaultdict


def unavailable(kind, port, head=None):
    """Return the reason this value can't be read at decision time, if any."""
    if kind == "RLInput":
        if port == "critic" and head == "actor":
            return "privileged"
        if port not in ("pixels", "vector", "critic", "reset", "goal"):
            return "future"
    if kind in (
        "RLClip",
        "RLGAE",
        "RLProbability",
        "RLReplay",
        "RLImagine",
        "RLReturn",
        "RLLoop",
        "RLLoopFields",
    ):
        return "future"
    return None


def _check_rewards(kinds, params, incoming, active, problem):
    """Check declarations only. Field availability and width depend on a real batch."""
    from .reward_inputs import SignalConflict, resolve_terms, signal_term

    signals = {}
    for node, kind in kinds.items():
        if node in active and kind == "FlowRLEnvData":
            try:
                signals[node] = signal_term(params[node])
            except ValueError as exc:
                problem(
                    "reward_signal",
                    node,
                    "signal",
                    str(exc).rstrip("。"),
                    "请检查环境数据节点中的分项奖励参数",
                )

    for node, kind in kinds.items():
        if node not in active:
            continue
        signal = origin = None
        for port, (src, handle) in incoming.get(node, {}).items():
            emits = kinds[src] == "FlowRLEnvData" and handle == "signal"
            expects = kind == "FlowRLReward" and port == "signal"
            if emits != expects:
                problem(
                    "reward_signal",
                    node,
                    port,
                    "奖励信号端口不匹配",
                    "请将 FlowRLEnvData.signal 接到 FlowRLReward.signal",
                    source=f"{src}.{handle}",
                )
            elif expects:
                signal = signals.get(src)
                origin = f"{src}.{handle}"
        if kind == "FlowRLReward":
            if type(params[node].get("reward_context", False)) is not bool:
                problem(
                    "reward_context",
                    node,
                    "reward_context",
                    "脚本读取扩展环境字段的权限必须是布尔值",
                    "请用勾选框明确设置 reward_context，默认关闭",
                )
            try:
                resolve_terms(params[node].get("reward_terms", "[]"), signal)
            except SignalConflict:
                problem(
                    "reward_signal",
                    node,
                    "signal",
                    "signal 和 reward_terms 不能同时使用",
                    "请断开 signal 或将 reward_terms 设为 []",
                    source=origin,
                )
            except ValueError as exc:
                problem(
                    "reward_terms",
                    node,
                    "reward_terms",
                    str(exc).rstrip("。"),
                    "请检查分项奖励 JSON 数组及各项的名称、来源和权重",
                )


def findings(nodes, edges, *, executable=None, registered=None):
    """Match the editor's typed wires without evaluating their expressions."""
    kinds = {n["id"]: n["type"] for n in nodes}
    params = {n["id"]: (n.get("data") or {}).get("params") or {} for n in nodes}
    incoming = defaultdict(dict)
    result = []
    seen = set()

    def problem(
        code, node, port, message, suggestion, *, source=None, repair=None, head=None
    ):
        if (node, port, code) in seen:
            return
        seen.add((node, port, code))
        result.append(
            dict(
                code="flowrl_" + code,
                node_id=node,
                port=port,
                message=f"{kinds[node]} {node}.{port} · {message}。{suggestion}",
                detail=message,
                suggestion=suggestion,
                source=source,
                repair=repair,
                head=head,
            )
        )

    for e in edges:
        if e.get("type") == "trigger":
            continue
        src, dst = e["source"], e["target"]
        if src not in kinds or dst not in kinds:
            continue
        incoming[dst][e.get("targetHandle", "")] = (src, e.get("sourceHandle", ""))

    # A sampler is often an ancestor of the triggered Run, not a descendant
    # of Start. Include those dependencies but leave disconnected drafts alone.
    active = set(kinds)
    if executable is not None:
        active = set()
        stack = [n for n in kinds if n in executable and kinds[n] == "FlowRLRun"]
        while stack:
            node = stack.pop()
            if node not in active:
                active.add(node)
                stack.extend(src for src, _ in incoming[node].values())

    if any(kinds[n] in ("FlowRLEnvData", "FlowRLReward") for n in active):
        _check_rewards(kinds, params, incoming, active, problem)

    # The native engine passes the live registry. Never take a declaration
    # from a cached definition, a graph label or a script body.
    from .contracts import contract_findings

    if any(kinds[node] == "FlowRLRun" for node in active):
        contract_active = set()
        stack = [node for node in active if kinds[node] == "FlowRLRun"]
        while stack:
            current = stack.pop()
            if current not in contract_active:
                contract_active.add(current)
                stack.extend(src for src,_ in incoming[current].values())
        result.extend(contract_findings(nodes, edges, active=contract_active, registered=registered))

    # RLContract forwards the identical object. The original typed checks
    # (e.g. a batch input, or a loop field) must still see its real producer.
    contracts = {
        n for n,k in kinds.items() if k == "RLContract" and (
            registered is None or getattr(registered.get(k),"FLOWRL_CONTRACT_KIND",None) == k
        )
    }
    if contracts:
        for links in incoming.values():
            for pin,(src,out) in links.items():
                visited=set()
                while src in contracts and src not in visited and out == "out" and "x" in incoming[src]:
                    visited.add(src)
                    src,out=incoming[src]["x"]
                links[pin]=(src,out)

    def unique(target, port, allowed):
        options = [(s, allowed[k]) for s, k in kinds.items() if k in allowed]
        if len(options) == 1:
            source, handle = options[0]
            return dict(
                source=source,
                sourceHandle=handle,
                target=target,
                targetHandle=port,
                previous=None,
            )
        return None

    # Data dependencies only. Reusing a critic's model on an actor vector
    # does not make the critic's privileged input observable to the actor.
    checked = set()

    def visible(sample, head):
        stack = [(sample, head)]
        while stack:
            node, port = stack.pop()
            if (node, port, head) in checked:
                continue
            checked.add((node, port, head))
            source = incoming[node].get(port)
            if not source:
                continue
            src, handle = source
            kind = kinds[src]
            if handle == "model":
                continue
            why = unavailable(kind, handle, head)
            if why:
                repair = None
                if kind == "RLInput" and handle in (
                    "critic",
                    "reward",
                    "action",
                    "next",
                    "next_pixels",
                ):
                    replacement = "pixels" if handle == "next_pixels" else "vector"
                    repair = dict(
                        source=src,
                        sourceHandle=replacement,
                        target=node,
                        targetHandle=port,
                        previous=handle,
                    )
                problem(
                    why,
                    node,
                    port,
                    "Actor 禁止读取 RLInput.critic，critic 仅供价值头"
                    if why == "privileged"
                    else f"{kind}.{handle} 在决策时不可见，禁止使用未来信息",
                    "请改接当前观测，将动作后信号留给损失分支",
                    source=f"{src}.{handle}",
                    head=head,
                    repair=repair,
                )
            elif kind.startswith("RL"):
                stack.extend((src, key) for key in incoming[src])

    explicit = any(kinds[node] in ("RLSample", "RLOptimize") for node in active)
    rollout_types = {"RLSample": "batch", "RLReplay": "batch"}
    optim_types = {"RLOptimize": "step", "RLSoftUpdate": "step"}
    for run, kind in kinds.items():
        if kind != "FlowRLRun" or run not in active:
            continue
        values = params[run]
        links = incoming[run]
        engine = values.get("engine", "auto")
        fixed = bool(values.get("fixed_batch"))
        attached = "optimize" in links or "rollout" in links
        if engine == "legacy" and attached:
            problem(
                "mixed_engine",
                run,
                "engine",
                "legacy 不能混接 rollout / optimize",
                "请选择 explicit",
            )
        if values.get("backward_only") and (
            values.get("forward_only") or values.get("compare_policy")
        ):
            problem(
                "intent",
                run,
                "backward_only",
                "前向和反向模式冲突",
                "请选择一个固定批执行方式",
            )
        if not fixed and any(
            values.get(k) for k in ("backward_only", "forward_only", "compare_policy")
        ):
            problem(
                "no_batch",
                run,
                "fixed_batch",
                "离线检查未选择固定批",
                "选择 batch.pt 或清除离线开关",
            )
        if fixed and (
            values.get("checkpoint")
            or "load_from" in links
            or values.get("mode", "train") != "train"
            or values.get("restore_mode", "strict") != "strict"
        ):
            problem(
                "batch_conflict",
                run,
                "fixed_batch",
                "固定批与当前运行设置冲突",
                "断开 load_from，清空 checkpoint，并选择 train 和 strict",
            )
        if not (
            attached or fixed or engine == "explicit" or (engine == "auto" and explicit)
        ):
            continue
        for port, allowed in (("rollout", rollout_types), ("optimize", optim_types)):
            if port not in links:
                problem(
                    "missing",
                    run,
                    port,
                    "显式图必须连接 rollout 和 optimize",
                    "请连接 " + " 或 ".join(f"{k}.{v}" for k, v in allowed.items()),
                    repair=unique(run, port, allowed),
                )
            else:
                src, handle = links[port]
                if kinds[src].startswith("RL") and allowed.get(kinds[src]) != handle:
                    problem(
                        "wrong_port",
                        run,
                        port,
                        f"无法接收 {kinds[src]}.{handle}",
                        "请连接 " + " 或 ".join(f"{k}.{v}" for k, v in allowed.items()),
                    )
        sample = links.get("rollout", (None,))[0]
        if kinds.get(sample) == "RLReplay":
            sample = incoming[sample].get("batch", (None,))[0]
        if (
            kinds.get(sample) == "RLSample"
            and fixed
            and params[sample].get("updates", 1) != 1
        ):
            problem(
                "batch_updates",
                sample,
                "updates",
                "固定批只能读取一次",
                "将 updates 设为 1",
            )

    if "RLLoop" in kinds.values():
        # Construct references only. Reuse the loop's real body validator rather
        # than maintaining a second operator allowlist in the editor.
        from .canvas import Op
        from .loops import validate_loop

        refs = {n: Op(n, k, {}, params[n]) for n, k in kinds.items()}
        for dst, wires in incoming.items():
            refs[dst].inputs.update(
                {key: refs[src][handle] for key, (src, handle) in wires.items()}
            )
        for n, op in refs.items():
            if op.kind != "RLLoop" or n not in active:
                continue
            try:
                validate_loop(op)
            except ValueError as exc:
                problem("loop", n, "next_state", str(exc), "请检查循环体输入")

    for node, kind in kinds.items():
        if node not in active:
            continue
        if kind == "RLMath":
            binary = params[node].get("op", "mean") in (
                "add", "subtract", "multiply", "minimum", "smooth_l1", "mse"
            )
            if binary != ("b" in incoming[node]):
                problem("operands", node, "b",
                        "当前算子需要两个输入" if binary else "当前算子只接受输入 a",
                        "请连接 b" if binary else "请断开 b 或改用二元运算")
        if kind == "RLSample":
            visible(node, "actor")
            visible(node, "critic")
        if kind in ("RLClip", "RLGAE", "RLProbability", "RLReplay"):
            source = incoming[node].get("batch")
            if source and kinds[source[0]].startswith("RL"):
                if kinds[source[0]] != "RLSample" or source[1] != "batch":
                    problem(
                        "sample",
                        node,
                        "batch",
                        "此节点需要原始连续批",
                        "请连接 RLSample.batch",
                    )
                elif kind != "RLReplay" and "critic" not in incoming[source[0]]:
                    problem(
                        "critic_missing",
                        source[0],
                        "critic",
                        f"{kind} 需要状态价值",
                        "请连接 Critic 头",
                    )
        if kind == "RLLSTM":
            cell = incoming[node].get("cell")
            if "cell_c" in incoming[node] and not cell:
                problem("cell", node, "cell", "LSTM 门公式只连接了 c", "请同时接新 h 到 cell")
            if cell and kinds[cell[0]].startswith("RL") and "cell_c" not in incoming[node]:
                problem("cell", node, "cell_c", "LSTM 门公式只连接了 h", "请同时接新 c 到 cell_c")
        if not kind.startswith("RL"):
            continue
        for key, (src, handle) in incoming[node].items():
            k = kinds[src]
            if not k.startswith("RL"):
                continue
            if k == "RLLoop":
                need = {
                    "loss": "cost",
                    "costs": "cost",
                    "memory": "next_memory",
                    "actions": "action",
                }.get(handle)
                if need and need not in incoming[src]:
                    problem(
                        "loop_output",
                        src,
                        need,
                        f"生成 {handle} 缺少输入",
                        f"请连接 RLLoop.{need}",
                    )
            if kind == "RLPendulum" and key in ("state", "action") and k == "RLLayer":
                if handle == "out" and params[src].get("kind", "dense") in (
                    "linear",
                    "dense",
                ):
                    width = params[src].get("width", 16)
                    expected = 2 if key == "state" else 1
                    if isinstance(width, int) and width != expected:
                        problem(
                            "shape",
                            node,
                            key,
                            f"输入宽度 {width}，需要 {expected}",
                            f"请将上游输出宽度设为 {expected}",
                        )
            if key == "previous" and optim_types.get(k) != handle:
                problem("order", node, key, "优化顺序需要前序操作", "请连接 step 端口")
            if key == "model" and handle != "model":
                problem("model", node, key, "参数引用与输出值不同", "请连接 model 端口")
            if (
                kind == "RLReturn"
                and key == "terminated"
                and k == "RLInput"
                and handle != "terminated"
            ):
                problem(
                    "terminal",
                    node,
                    key,
                    "TD 需要 bool 真实终止标志，时间截断仍需自举",
                    "请连接 RLInput.terminated",
                    source=f"{src}.{handle}",
                    repair=dict(
                        source=src,
                        sourceHandle="terminated",
                        target=node,
                        targetHandle=key,
                        previous=handle,
                    ),
                )
            if key != "x":
                continue
            if handle in ("model", "batch", "step", "state") and k != "RLLoopFields":
                problem(
                    "tensor",
                    node,
                    key,
                    f"{k}.{handle} 不是数值张量",
                    "请选择数值输出端口",
                )
            if k != "RLInput":
                continue
            image = handle in ("pixels", "next_pixels")
            layer = params[node].get("kind", "dense")
            if not image and (
                kind == "RLCrop" or (kind == "RLLayer" and layer == "cnn")
            ):
                problem(
                    "shape",
                    node,
                    key,
                    f"{k}.{handle} 没有图像空间轴",
                    "请选择 CHW 图像或特征图",
                )
            if image and (
                kind in ("RLGRU", "RLLSTM", "RLDelay")
                or (kind == "RLLayer" and layer in ("actor", "critic"))
            ):
                problem(
                    "shape", node, key, "向量输入收到 CHW 图像", "请先编码或 Flatten"
                )
    return result
