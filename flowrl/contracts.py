"""Optional signal declarations for static, side-effect-free FlowRL graph checks.

A registered class may publish FLOWRL_CONTRACT = ModuleContract(inputs=...,
outputs=...). Keys are port names. A declaration describes a wire; no adapter,
model or user code is invoked. Missing facts never prove compatibility.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter

_FIELDS = {"shape", "quantity", "unit", "frame", "gradient", "provides", "requires"}
_TOKEN = re.compile(r"[\w.:+-]{1,64}")
_UNIT = re.compile(r"[\w%°·^./*+-]{1,64}")
_GRADIENT = {"unknown", "provided", "required", "detached"}


def _shape(raw):
    if isinstance(raw, str):
        text = raw.strip()
        if text in ("", "unknown"):
            return ()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        raw = tuple(v.strip() for v in text.split(","))
    if not isinstance(raw, (tuple, list)) or len(raw) > 16:
        raise ValueError("形状应为最多 16 维的列表。")
    result = []
    for d in raw:
        if isinstance(d, str) and re.fullmatch(r"[0-9]{1,10}", d):
            d = int(d)
        if type(d) is int and 1 <= d <= 2**31 - 1:
            result.append(d)
        elif d is None or (isinstance(d, str) and d in ("?", "*", "unknown")):
            result.append(None)
        elif isinstance(d, str) and re.fullmatch("[A-Za-z][A-Za-z_0-9]{0,31}", d):
            result.append(d)
        else:
            raise ValueError("形状维度应为正整数、符号或问号。")
    return tuple(result)


def _capabilities(raw):
    if isinstance(raw, str):
        raw = () if not raw.strip() else tuple(v.strip() for v in raw.split(","))
    if (
        not isinstance(raw, (tuple, list, frozenset, set))
        or len(raw) > 32
        or not all(isinstance(v, str) and _TOKEN.fullmatch(v) for v in raw)
        or len(set(raw)) != len(raw)
    ):
        raise ValueError("能力应为最多 32 个不重复的名称。")
    return frozenset(raw)


@dataclass(frozen=True)
class Signal:
    shape: tuple[int | str | None, ...] | str = ()
    quantity: str = ""
    unit: str = ""
    frame: str = ""
    gradient: str = "unknown"
    provides: frozenset[str] | str = frozenset()
    requires: frozenset[str] | str = frozenset()

    def __post_init__(self):
        object.__setattr__(self, "shape", _shape(self.shape))
        for name in ("quantity", "unit", "frame"):
            value = getattr(self, name)
            pattern = _UNIT if name == "unit" else _TOKEN
            if not isinstance(value, str) or (value and not pattern.fullmatch(value)):
                raise ValueError("物理量、单位和参考系应使用简短标识。")
            if value == "unknown":
                object.__setattr__(self, name, "")
        if not isinstance(self.gradient, str) or self.gradient not in _GRADIENT:
            raise ValueError("梯度选项无效。")
        for name in ("provides", "requires"):
            object.__setattr__(self, name, _capabilities(getattr(self, name)))


@dataclass(frozen=True)
class ModuleContract:
    inputs: Mapping[str, Signal] = field(default_factory=dict)
    outputs: Mapping[str, Signal] = field(default_factory=dict)


def validate_contract_params(params):
    """Validate any subset of the editable RLContract parameters."""
    if (
        not isinstance(params, dict)
        or params.keys() - _FIELDS
        or any(not isinstance(value, str) or len(value) > 512 for value in params.values())
    ):
        raise ValueError("接口声明只接受已定义的字符串字段。")
    Signal(**params)


_REASONS = {
    "params": ("接口声明格式无效", "请核对形状、单位、梯度选项与能力列表"),
    "shape": (
        "张量形状或特征宽度不一致",
        "请同时调整上游输出宽度与下游输入形状，或添加匹配的投影层",
    ),
    "quantity": ("信号的物理量不同", "请共同核对控制器、策略输出与奖励的物理量、单位和参考系"),
    "unit": ("信号单位不同", "请核对两端物理量并显式换算单位，不能只改声明"),
    "frame": ("信号参考系不同", "请统一观测和控制坐标系，或在两端之间加入坐标变换"),
    "gradient": (
        "声明的梯度路径与上游不一致",
        "请检查 RLDetach 及其缩放系数，改接可微分支或修改下游梯度要求",
    ),
    "capability": (
        "上游未提供所需能力",
        "请同时核对环境、控制器与损失要求，选择能提供该能力的实现",
    ),
}


@dataclass(frozen=True)
class _Fact:
    signal: Signal = Signal()
    # Dense layers determine only the last dimension, not the batch/time axes.
    width: int | None = None
    declared: bool = False


def _conflicts(fact, demand):
    known = fact.signal
    if demand.shape and (
        (
            fact.width is not None
            and type(demand.shape[-1]) is int
            and demand.shape[-1] != fact.width
        )
        or (
            known.shape
            and (
                len(known.shape) != len(demand.shape)
                or any(
                    type(a) is int and type(b) is int and a != b
                    for a, b in zip(known.shape, demand.shape)
                )
            )
        )
    ):
        yield "shape"
    # Different physical quantities can also differ in unit and frame. Give
    # one joint repair for that mismatch rather than three cascading errors.
    for name in ("quantity", "unit", "frame"):
        a, b = getattr(known, name), getattr(demand, name)
        if a and b and a != b:
            yield name
            if name == "quantity":
                break
    if (known.gradient == "detached" and demand.gradient in ("required", "provided")) or (
        known.gradient == "provided" and demand.gradient == "detached"
    ):
        yield "gradient"
    if fact.declared and demand.requires - known.provides:
        yield "capability"


def _forward(fact, claim):
    # Preserve known dimensions and evidence along an identity wire. A
    # requirement is a check, not a declaration that a gradient exists.
    old = fact.signal
    shape = old.shape or claim.shape
    if old.shape and claim.shape:
        shape = tuple(
            a if type(a) is int or b is None else b for a, b in zip(old.shape, claim.shape)
        )
    gradient = old.gradient
    if gradient == "unknown" and claim.gradient in ("provided", "detached"):
        gradient = claim.gradient
    return _Fact(
        Signal(
            shape=shape,
            quantity=old.quantity or claim.quantity,
            unit=old.unit or claim.unit,
            frame=old.frame or claim.frame,
            gradient=gradient,
            provides=old.provides | claim.provides,
        ),
        fact.width,
        True,
    )


def contract_findings(nodes, edges, *, active, registered):
    """Inspect only active data edges. Registry classes, never node JSON, supply metadata."""
    selected = {n["id"]: n for n in nodes if n["id"] in active}
    upstream = {key: {} for key in selected}
    order = TopologicalSorter()
    for key in selected:
        order.add(key)
    for e in edges:
        a, b = e["source"], e["target"]
        if (
            a not in selected
            or b not in selected
            or e.get("type") == "trigger"
            or e.get("targetHandle") == "__trigger"
        ):
            continue
        upstream[b][e.get("targetHandle")] = (a, e.get("sourceHandle"))
        order.add(b, a)
    try:
        order.prepare()
    except CycleError:
        # The native validator reports cycles; inspect the acyclic part only.
        pass
    issues = []
    facts = {}

    def report(code, key, port):
        src, out = upstream[key].get(port, (None, None))
        detail, suggestion = _REASONS[code]
        issues.append(
            {
                "code": "flowrl_contract_" + code,
                "node_id": key,
                "port": port,
                "message": detail + "。" + suggestion,
                "detail": detail,
                "suggestion": suggestion,
                "source": src,
                "source_port": out,
                "target": key,
                "target_port": port,
            }
        )

    def inspect(key):
        node = selected[key]
        kind = node["type"]
        params = (node.get("data") or {}).get("params") or {}
        cls = registered.get(kind) if registered is not None else None
        builtin = registered is None or getattr(cls, "FLOWRL_CONTRACT_KIND", None) == kind
        ports = upstream[key]
        incoming = facts.get(ports.get("x"), _Fact())
        if builtin and kind == "RLContract":
            try:
                validate_contract_params(params)
                claim = Signal(**params)
            except ValueError:
                report("params", key, "x")
                return
            conflicts = list(_conflicts(incoming, claim))
            for code in conflicts:
                report(code, key, "x")
            if not conflicts:
                try:
                    facts[key, "out"] = _forward(incoming, claim)
                except ValueError:  # Combined capabilities on an identity chain are bounded too.
                    report("params", key, "x")
            return
        if builtin and kind == "RLDetach":
            detached = params.get("mode", "detach") == "detach" or params.get("factor") == 0
            facts[key, "out"] = (
                replace(incoming, signal=replace(incoming.signal, gradient="detached"))
                if detached
                else incoming
            )
            return
        if builtin and kind == "RLLayer":
            layer = params.get("kind", "dense")
            width = (
                1
                if layer == "critic"
                else params.get("width", 16)
                if layer in ("dense", "linear", "cnn")
                else None
            )
            if type(width) is int and width > 0:
                facts[key, "out"] = _Fact(width=width)
            return
        module = getattr(cls, "FLOWRL_CONTRACT", None)
        if not isinstance(module, ModuleContract):
            return
        for port, signal in module.inputs.items():
            if port in ports and isinstance(signal, Signal):
                for code in _conflicts(facts.get(ports[port], _Fact()), signal):
                    report(code, key, port)
        for port, signal in module.outputs.items():
            if isinstance(signal, Signal):
                facts[key, port] = _Fact(signal, declared=True)

    while order.is_active():
        for key in order.get_ready():
            inspect(key)
            order.done(key)
    return issues
