"""Static edits over a detached public canvas. No node loading, model calls or writes."""

import json
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from math import isfinite
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, ValidationError

from . import designer, graphs
from .canvas_schema import CanvasSnapshot, Identifier, Role, StrictModel
from .canvas_scripts import ScriptError, script_params

MAX_OPERATIONS = 96
_CONFIG = {
    "FlowRLEnv": "env",
    "FlowRLEnvData": "env",
    "FlowRLTarget": "reference",
    "FlowRLTracking": "tracking",
    "FlowRLPPO": "ppo",
    "FlowRLReward": "reward_fn",
    "FlowRLAuxLoss": "auxiliary",
}


class PlanError(ValueError):
    """Only fixed public messages. Never echo a malformed request."""


Coordinate = Annotated[float, Field(ge=-1_000_000, le=1_000_000, allow_inf_nan=False)]


class Position(StrictModel):
    x: Coordinate
    y: Coordinate


CanvasParams = dict[
    designer.Name,
    int
    | float
    | bool
    | Annotated[str, Field(max_length=100_000)]
    | Annotated[list[Annotated[str, Field(max_length=32)]], Field(max_length=8)],
]


class Add(StrictModel):
    op: Literal["add_node"]
    ref: Identifier
    node_type: Identifier
    params: CanvasParams = Field(default_factory=dict)
    position: Position | None = None


class Wire(StrictModel):
    op: Literal["connect", "remove_edge"]
    source: Identifier
    source_handle: Identifier
    target: Identifier
    target_handle: Identifier


class Params(StrictModel):
    op: Literal["set_params"]
    node_id: Identifier
    params: CanvasParams = Field(min_length=1)


class Module(StrictModel):
    op: Literal["set_module"]
    node_id: Identifier
    module: Literal["auto"] | Role


class Move(StrictModel):
    op: Literal["move_node"]
    node_id: Identifier
    position: Position


class Remove(StrictModel):
    op: Literal["remove_node"]
    node_id: Identifier


class Insert(Add):
    op: Literal["insert_between"]
    source: Identifier
    source_handle: Identifier
    target: Identifier
    target_handle: Identifier
    input_handle: Identifier
    output_handle: Identifier


class Bypass(StrictModel):
    op: Literal["bypass_node"]
    node_id: Identifier
    input_handle: Identifier
    output_handle: Identifier


class Replace(Add):
    op: Literal["replace_node"]
    node_id: Identifier
    input_map: dict[Identifier, Identifier] = Field(default_factory=dict, max_length=96)
    output_map: dict[Identifier, Identifier] = Field(default_factory=dict, max_length=96)


class RewardEdit(StrictModel):
    op: Literal["reward_edit"]
    node_id: Identifier
    edits: list[dict] = Field(min_length=1, max_length=32)
    metadata: dict[str, dict] | None = None


class Multiply(StrictModel):
    op: Literal["multiply_field"]
    node_id: Identifier
    field: Identifier
    metadata: dict[str, dict] | None = None
    factor: Annotated[float, Field(allow_inf_nan=False, ge=-1e6, le=1e6)]


_OP = TypeAdapter(
    Annotated[
        Add | Wire | Params | Module | Move | Remove | Insert | Bypass | Replace | Multiply | RewardEdit,
        Field(discriminator="op"),
    ]
)


@dataclass
class _Node:
    kind: str
    inputs: dict[str, str]
    outputs: dict[str, str]
    override: str | None = None
    fields: dict = field(default_factory=dict)

    def known(self):
        return (
            self.kind in graphs._PORT_TYPES
            or self.kind in designer._PORTS
            or self.kind in ("PythonScript", "RLFunction")
        )


def _new_node(kind: str) -> _Node:
    if kind == "PythonScript":
        return _Node(kind, {}, {})
    if kind == "RLFunction":
        return _Node(
            kind, dict.fromkeys(["fn", "a", "b"], "ANY"), dict.fromkeys(["out", "second"], "ANY")
        )
    spec = designer._CANVAS_PORTS.get(kind)
    if spec is None:
        raise PlanError("该节点不支持新增，请从 discover_nodes 中选择可用类型。")
    return _Node(
        kind,
        dict.fromkeys(spec[0].replace("?", "").split(), "ANY"),
        dict.fromkeys(spec[1].split(), "ANY"),
        fields={"reward_terms": []} if kind == "FlowRLReward" else {},
    )


def _params(kind, values):
    if kind == "RLFunction" and not values:
        return {}
    if kind not in designer._PORTS:
        raise PlanError("该节点不开放参数编辑，请查看 discover_nodes。")
    try:
        return designer._params(kind, values, defaults=False, live=True)
    except (ValueError, OverflowError, TypeError):
        raise PlanError(
            "参数名、类型、范围或选项无效，请按 discover_nodes 的字段约束修改。"
        ) from None


def _compatible(src: _Node, out: str, dst: _Node, inp: str):
    if out == "trigger" or inp == "__trigger":
        if src.kind != "Start" or out != "trigger" or inp != "__trigger" or dst.kind == "Start":
            raise PlanError("仅能将 Start.trigger 接到其他节点的 __trigger。")
        return
    if out not in src.outputs or inp not in dst.inputs:
        raise PlanError("端口不存在，请核对输出和输入端口的确切名称。")
    a, b = src.outputs[out], dst.inputs[inp]
    if "TRIGGER" in (a, b) or (
        a != b
        and "ANY" not in (a, b)
        and (a, b) not in {("IMAGE", "TENSOR"), ("DATASET", "DATALOADER")}
    ):
        raise PlanError("输入输出类型不兼容，请更换端口。")
    if dst.kind == "RLFunction" and inp == "fn" and (src.kind != "PythonScript" or a != "ANY"):
        raise PlanError("请将 PythonScript 返回的局部函数通过 ANY 输出连接到 RLFunction.fn。")
    if dst.kind=="FlowRLEnvData" and (src.kind!="FlowRLEnv" or out!="env" or inp!="env"):
        raise PlanError("请连接 FlowRLEnv.env 到 FlowRLEnvData.env。")
    if out == "signal" or (dst.kind == "FlowRLReward" and inp == "signal"):
        if (src.kind, out, dst.kind, inp) != ("FlowRLEnvData", "signal", "FlowRLReward", "signal"):
            raise PlanError("请连接 FlowRLEnvData.signal 到 FlowRLReward.signal。")
        return
    if dst.kind == "FlowRLRun" and inp == "observation_fn" and (src.kind != "PythonScript" or a != "ANY"):
        raise PlanError("观测函数须由 PythonScript 通过 ANY 输出提供。")
    if dst.kind == "FlowRLReward" and inp == "formula" and (src.kind != "PythonScript" or a != "ANY"):
        raise PlanError("奖励公式须由脚本通过 ANY 输出提供函数。")
    config = _CONFIG.get(src.kind)
    if (config and dst.kind.startswith("RL")) or (
        dst.kind == "FlowRLRun"
        and (
            (config and (config != inp or config != out))
            or (src.kind.startswith("RL") and inp in _CONFIG.values())
        )
    ):
        raise PlanError("配置对象与计算端口不兼容，请接到对应的运行配置输入。")


class _Draft:
    def __init__(self, snapshot: CanvasSnapshot):
        self.nodes = {
            n.id: _Node(
                n.type,
                {p.name: p.data_type for p in n.inputs},
                {p.name: p.data_type for p in n.outputs},
                n.module_override,
                {**n.fields, "reward_terms": n.reward_terms}
                if n.type == "FlowRLReward" else dict(n.fields),
            )
            for n in snapshot.nodes
        }
        self.used = set(self.nodes)
        self.edges = [(e.source, e.sourceHandle, e.target, e.targetHandle) for e in snapshot.edges]
        self.warnings = []
        self.diff = []
        self.operations = []

    def node(self, key, *, grouping=False):
        if key not in self.nodes:
            raise PlanError("节点不存在，请使用当前图的节点 ID 或前面新增节点的 ref。")
        n = self.nodes[key]
        if not grouping and not n.known():
            raise PlanError("未支持的节点仅允许设置展示分组，请检查节点类型。")
        return n

    def wire(self, op: Wire):
        a, out, b, inp = op.source, op.source_handle, op.target, op.target_handle
        src, dst = self.node(a), self.node(b)
        edge = (a, out, b, inp)
        if op.op == "remove_edge":
            if self.edges.count(edge) != 1:
                raise PlanError("未找到唯一连线，请核对两端节点和端口。")
            self.edges.remove(edge)
            verb = "断开"
        else:
            if a == b:
                raise PlanError("节点不允许直接连接自身。")
            _compatible(src, out, dst, inp)
            if edge in self.edges:
                raise PlanError("连线已存在，请删除重复连接操作。")
            if any((target, pin) == (b, inp) for _, _, target, pin in self.edges):
                raise PlanError("输入已占用，请先用 remove_edge 显式移除原连线。")
            self.edges.append(edge)
            verb = "连接"
        self.diff.append(f"{verb} {a}.{out} → {b}.{inp}")

    def _emit_wire(self, a, out, b, inp, action="connect"):
        if out is None or inp is None:
            raise PlanError("无法改写隐藏端口，请选择明确可见的连接。")
        self.apply(
            {"op": action, "source": a, "source_handle": out, "target": b, "target_handle": inp}
        )

    def _emit_add(self, op):
        values = op.model_dump(
            include={"node_type", "params", "position", "ref"}, exclude_none=True
        )
        self.apply({"op": "add_node", **values})

    def insert(self, op: Insert):
        self._emit_wire(op.source, op.source_handle, op.target, op.target_handle, "remove_edge")
        self._emit_add(op)
        self._emit_wire(op.source, op.source_handle, op.ref, op.input_handle)
        self._emit_wire(op.ref, op.output_handle, op.target, op.target_handle)

    def bypass(self, op: Bypass):
        key = op.node_id
        self.node(key)
        inputs = [e for e in self.edges if e[2] == key]
        outputs = [e for e in self.edges if e[0] == key]
        if (
            len(inputs) != 1
            or inputs[0][3] != op.input_handle
            or not outputs
            or any(e[1] != op.output_handle for e in outputs)
        ):
            raise PlanError("旁路要求唯一输入且仅使用指定输出，请核对所有相关连线。")
        source, out, _, _ = inputs[0]
        self.apply({"op": "remove_node", "node_id": key})
        for _, _, target, inp in outputs:
            self._emit_wire(source, out, target, inp)

    def replace(self, op: Replace):
        key = op.node_id
        old = self.node(key)
        incident = [e for e in self.edges if e[0] == key or e[2] == key]
        self.apply({"op": "remove_node", "node_id": key})
        self._emit_add(op)
        new = self.node(op.ref)
        for mapping, previous, current in (
            (op.input_map, old.inputs, new.inputs),
            (op.output_map, old.outputs, new.outputs),
        ):
            if mapping.keys() - previous.keys() or set(mapping.values()) - current.keys():
                raise PlanError("替换映射中的端口不存在，请按旧端口名到新端口名填写。")
        if old.override:
            self.apply({"op": "set_module", "node_id": op.ref, "module": old.override})
        for a, out, b, inp in incident:
            if a == key:
                a, out = op.ref, op.output_map.get(out, out)
            if b == key:
                b, inp = op.ref, op.input_map.get(inp, inp)
            self._emit_wire(a, out, b, inp)

    def reward(self, key, edits, metadata):
        from flowrl.reward_terms import parse_terms

        from .reward_edit import edit_terms

        node = self.node(key)
        if node.kind != "FlowRLReward":
            raise PlanError("请使用 FlowRLReward 节点 ID 或本批次的奖励节点 ref。")
        current = node.fields.get("reward_terms")
        if current is None:
            raise PlanError("无法读取现有 reward_terms，请在画布修复声明并重新分享。")
        try:
            before = parse_terms(current)
            after, warnings = edit_terms(before, edits, metadata)
        except ValueError as exc:
            raise PlanError(str(exc)) from None
        if before == after:
            raise PlanError("奖励项没有变化，请核对权重或变换参数。")
        encoded = json.dumps(after, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        self.apply({"op": "set_params", "node_id": key, "params": {"reward_terms": encoded}})
        old = {term["name"]: term for term in before}
        new = {term["name"]: term for term in after}
        labels = []
        for name in dict.fromkeys([*old, *new]):
            if name not in old:
                labels.append(f"新增 {name}（{new[name]['source']}，权重 {new[name]['weight']}）")
            elif name not in new:
                labels.append(f"移除 {name}")
            elif old[name] != new[name]:
                changes = [
                    f"{k} {old[name].get(k, '默认')} → {new[name].get(k, '默认')}"
                    for k in sorted(old[name].keys() | new[name].keys())
                    if old[name].get(k, '默认') != new[name].get(k, '默认')
                ]
                labels.append(f"{name} " + "，".join(changes))
        self.diff[-1] = f"调整 {key}.reward_terms " + "、".join(labels)
        self.warnings.extend(warnings)

    def multiply(self, op: Multiply):
        node = self.node(op.node_id)
        if op.field.startswith("reward_terms.") and op.field.endswith(".weight"):
            name = op.field[len("reward_terms."):-len(".weight")]
            edit = {"action": "multiply", "name": name, "factor": op.factor}
            return self.reward(op.node_id, [edit], op.metadata)
        v = node.fields.get(op.field)
        if type(v) not in (float, int):
            raise PlanError("该字段无可用数值，请先核对 fields 或明确提供原值。")
        try:
            result = v * op.factor
        except OverflowError:
            raise PlanError("乘积超出范围，请减小倍率。") from None
        if not isfinite(result):
            raise PlanError("乘积超出范围，请减小倍率。")
        if type(v) is int and result.is_integer():
            result = int(result)
        self.apply({"op": "set_params", "node_id": op.node_id, "params": {op.field: result}})
        self.diff[-1] = f"调整 {op.node_id}.{op.field} 从 {v} 到 {result}"

    def validate(self):
        # A cycle may exist briefly during a rewire. Only the final draft is
        # committed. TopologicalSorter is iterative even for a long chain.
        graph = TopologicalSorter()
        occupied = set()
        seen = set()
        for k in self.nodes.values():
            for name, rule in graphs._RULES.get(k.kind, {}).items():
                if name in k.fields and not graphs._valid(k.fields[name], rule):
                    raise PlanError("最终图参数范围不合法，请先修复数值。")
        for edge in self.edges:
            a, out, b, inp = edge
            graph.add(b, a)
            src, dst = self.nodes[a], self.nodes[b]
            if inp is not None:
                if out is not None and edge in seen:
                    raise PlanError("最终图存在重复连线，请先移除。")
                if (b, inp) in occupied:
                    raise PlanError("最终图同一输入有多个来源，请先显式移除原连线。")
                occupied.add((b, inp))
            seen.add(edge)
            if src.known() and dst.known():
                _compatible(src, out, dst, inp)
            if dst.kind == "FlowRLReward" and inp == "signal":
                from flowrl.reward_terms import parse_terms

                if dst.fields.get("reward_terms") is None:
                    raise PlanError("无法确认 reward_terms 与 signal 是否冲突，请先核对声明。")
                if parse_terms(dst.fields["reward_terms"]):
                    raise PlanError("奖励项与 signal 不能同时使用，请断开 signal 或清空数组。")
        try:
            graph.prepare()
        except CycleError:
            raise PlanError("最终图存在即时环路，请断开回接边或改用可微展开节点。") from None

    def parameters(self, key, values, *, creating=False):
        node = self.nodes[key]
        if node.kind != "PythonScript":
            if (
                node.kind == "FlowRLReward" and "reward_terms" in values
                and node.fields.get("reward_terms") is None
            ):
                raise PlanError("无法读取现有 reward_terms，请在画布修复声明并重新分享。")
            result = _params(node.kind, values)
            node.fields.update(result)
            return result
        try:
            result, inputs, outputs = script_params(
                values, node.inputs, node.outputs, creating=creating
            )
        except ScriptError as exc:
            raise PlanError(str(exc)) from None
        for a, out, b, inp in self.edges:
            if (a == key and out not in outputs) or (
                b == key and inp != "__trigger" and inp not in inputs
            ):
                raise PlanError("缩减或调整脚本端口前，请先用 remove_edge 移除相关连线。")
        node.inputs, node.outputs = inputs, outputs
        if "code" in result:
            self.warnings.append("仅对新脚本做静态检查，请在待审区阅读完整代码。确认不会运行脚本。")
        return result

    def apply(self, raw):
        if len(self.operations) >= MAX_OPERATIONS:
            raise PlanError("展开后超过 96 个基础操作，请拆分为更小的提案。")
        try:
            op = _OP.validate_python(raw, strict=True)
        except ValidationError:
            raise PlanError("操作或参数格式错误，请检查必填字段、模块名和坐标。") from None
        if isinstance(op, Insert):
            return self.insert(op)
        if isinstance(op, Bypass):
            return self.bypass(op)
        if isinstance(op, Replace):
            return self.replace(op)
        if isinstance(op, RewardEdit):
            return self.reward(op.node_id, op.edits, op.metadata)
        if isinstance(op, Multiply):
            return self.multiply(op)
        data = op.model_dump(exclude_none=True)
        if isinstance(op, Add):
            if op.ref in self.used:
                raise PlanError("ref 重名，请使用本批次和原图均未使用的新标识。")
            self.used.add(op.ref)
            self.nodes[op.ref] = _new_node(op.node_type)
            data["params"] = self.parameters(op.ref, op.params, creating=True)
            self.diff.append(f"新增 {op.node_type}（{op.ref}）")
        elif isinstance(op, Wire):
            self.wire(op)
        else:
            key = op.node_id
            node = self.node(key, grouping=isinstance(op, Module))
            if isinstance(op, Module):
                node.override = None if op.module == "auto" else op.module
                self.diff.append(f"调整 {key} 分组为 {op.module}")
            elif isinstance(op, Params):
                data["params"] = self.parameters(key, op.params)
                self.diff.append(f"设置 {key} 参数 " + "、".join(data["params"]))
            elif isinstance(op, Move):
                self.diff.append(f"移动 {key} 到 ({op.position.x:g}, {op.position.y:g})")
            elif isinstance(op, Remove):
                del self.nodes[key]
                before = len(self.edges)
                self.edges = [e for e in self.edges if key not in (e[0], e[2])]
                self.diff.append(f"移除 {key} 及 {before - len(self.edges)} 条相关连线")
                self.warnings.append("移除节点时会同时删除它的相关连线。")
        if len(self.nodes) > 2048 or len(self.edges) > 8192:
            raise PlanError("编辑后将超过共享画布容量，请缩小变更。")
        self.operations.append(data)


def plan(snapshot: CanvasSnapshot, operations: list[dict]) -> dict:
    """Produce a reviewable, JSON-compatible proposal while keeping both inputs untouched."""
    if not isinstance(operations, list) or not 1 <= len(operations) <= MAX_OPERATIONS:
        raise PlanError("每批需要 1 至 96 个操作。")
    draft = _Draft(snapshot)
    for i, op in enumerate(operations, start=1):
        try:
            # Only caller-supplied declarations need this check. Expanded
            # reward_edit operations already carry the user's unit hints.
            params = op.get("params") if isinstance(op, dict) else None
            if isinstance(params, dict) and "reward_terms" in params:
                from flowrl.reward_terms import STATIC_SOURCES, parse_terms
                from .reward_edit import check_sources

                op = dict(op)
                metadata = op.pop("metadata", None)
                try:
                    terms = parse_terms(params["reward_terms"])
                    # A raw declaration cannot include a transient unit hint.
                    # Preserve legacy direct dynamic sources with a warning.
                    mappings = {
                        t["name"] for t in terms
                        if metadata is not None or t["source"] in STATIC_SOURCES
                        or t.keys() - {"name", "source", "weight"}
                    }
                    draft.warnings.extend(check_sources(terms, metadata, mappings, {}))
                except ValueError as exc:
                    raise PlanError(str(exc)) from None
            draft.apply(op)
        except PlanError as exc:
            raise PlanError(f"第 {i} 项操作失败。{exc}") from None
    draft.validate()
    return {
        "operations": draft.operations,
        "diff": draft.diff,
        "warnings": list(dict.fromkeys(draft.warnings)),
    }
