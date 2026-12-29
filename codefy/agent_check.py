"""Small local context for a human or an external coding agent. No execution."""

from collections import Counter

from app.core.graph_engine import build_preset_fallback, validate_graph

# Never export raw Python, names, configuration values, credentials, paths,
# samples or native validation messages that interpolate arbitrary parameters.
_HINTS = {
    "param_not_number": "参数需要数字，请检查输入。",
    "param_not_an_option": "参数值不在可选项内，请重新选择。",
    "param_below_min": "参数小于最小值。",
    "param_above_max": "参数超过最大值。",
    "missing_input": "必需输入未接线，请连接同类型输出。",
    "cycle": "存在即时环。通过记忆节点或循环体传递上一步状态。",
    "no_entry_points": "请添加 Start 并连接环境触发端口。",
    "invalid_output_port": "来源端口不存在，请核对节点定义。",
    "invalid_input_port": "目标端口不存在，请核对节点定义。",
    "type_mismatch": "端口类型不一致，请检查两端节点。",
}


def agent_check(doc):
    nodes, edges = doc["nodes"], doc["edges"]
    errors = validate_graph(
        nodes,
        edges,
        preset_fallback=build_preset_fallback(doc.get("presets", [])),
        subgraphs=doc.get("subgraphs", []),
    )
    kinds = {n["id"]: n["type"] for n in nodes}
    issues = []
    for error in errors[:16]:
        code = getattr(error, "code", None) or "editor"
        params = getattr(error, "params", {})
        node = getattr(error, "node_id", None)
        item = dict(
            code=code,
            node=node,
            port=params.get("port", params.get("param")),
            kind=kinds.get(node),
        )
        if code.startswith("flowrl_") and "detail" in params:
            item.update(
                message=params["detail"] + "。" + params["suggestion"],
                source=params.get("source"),
                head=params.get("head"),
            )
            if code.startswith("flowrl_instinct_"):
                item["modules"] = params["modules"]
            if code.startswith(("flowrl_contract_", "flowrl_instinct_")):
                item.update(
                    node_id=node,
                    source_port=params.get("source_port"),
                    target=params.get("target", node),
                    target_port=params.get("target_port", item["port"]),
                    detail=params["detail"],
                    suggestion=params["suggestion"],
                )
            fix = params.get("repair")
            if fix and fix["target"] in kinds and fix["source"] in kinds:
                # A subgraph expansion or bypass can change endpoints. Never
                # rewrite an expanded edge in the parent document.
                existing = [
                    (e["source"], e.get("sourceHandle"))
                    for e in edges
                    if e["target"] == fix["target"]
                    and e.get("targetHandle") == fix["targetHandle"]
                ]
                if existing == (
                    [(fix["source"], fix["previous"])] if fix["previous"] else []
                ):
                    item["repair"] = fix
        else:
            item["message"] = _HINTS.get(code, "请在编辑器中查看该项的原始校验提示。")
        issues.append(item)
    counts = Counter(k for k in kinds.values() if k.startswith(("RL", "FlowRL", "IL", "InstinctRun")))
    focus = (
        {i["node"] for i in issues}
        if issues
        else {
            key
            for key, k in kinds.items()
            if k in ("FlowRLRun", "RLSample", "RLOptimize", "InstinctRun")
        }
    )
    links = [
        [e["source"], e.get("sourceHandle"), e["target"], e.get("targetHandle")]
        for e in edges
        if e["target"] in focus or e["source"] in focus
    ]
    return dict(
        schema=1,
        ok=not errors,
        stage="static",
        counts=counts,
        issues=issues,
        omitted=len(errors) - len(issues),
        links=links[:24],
        omitted_links=max(len(links) - 24, 0),
        next="只修复首个错误，再重新预检。"
        if errors
        else "接线预检通过。形状、脚本和梯度仍需用可信项目试算。固定批先用只读对比，在线先 preview。",
    )
