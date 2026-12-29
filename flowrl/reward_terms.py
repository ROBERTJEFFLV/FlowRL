"""Small declarative reward language shared by the editor, MCP and tensor runtime.

Validation is data-only and uses the standard library. The tensor runtime is
imported only for computing a batch, never to parse or preview a declaration.
"""

from __future__ import annotations

import json
import math
import re

STATIC_SOURCES = frozenset(
    {
        "observation",
        "next_observation",
        "action",
        "env_reward",
        "target",
        "tracking",
        "done",
        "terminated",
        "truncated",
    }
)
DYNAMIC_PREFIXES = frozenset({"state", "next", "info", "next_info", "provider"})
OPERATIONS = frozenset({"identity", "tanh", "abs", "square", "relu"})
_REQUIRED = {"name", "source", "weight"}
_ALLOWED = _REQUIRED | {"op", "index", "offset", "scale", "subtract"}
_RESERVED = {"base", "terminated", "formula"}
_NAME = re.compile(r"[^\W_][\w-]*(?:\.[^\W_][\w-]*)*")
_PRIVATE = re.compile(
    r"password|passwd|secret|token|credential|auth|api[_-]?key|private|session|cookie|"
    r"(?:^|[._-])(?:env|environ|system|key|path|file|config|url|home|user)(?:$|[._-])|密码|密钥"
    r"|(?:^|[^\w])(?:sk-|ghp_|github_pat_)[a-z0-9_-]{8,}",
    re.IGNORECASE,
)


def _identifier(value):
    return (
        type(value) is str
        and len(value) <= 64
        and _NAME.fullmatch(value)
        and not _PRIVATE.search(value)
    )


def _source(value):
    if type(value) is str and len(value) <= 192:
        if value in STATIC_SOURCES:
            return
        prefix, *parts = value.split("/")
        if (
            prefix in DYNAMIC_PREFIXES
            and 1 <= len(parts) <= 8
            and all(_identifier(p) for p in parts)
        ):
            return
    raise ValueError("奖励来源无效，请选择公开的复位前数值字段，不能填写表达式。")


def _number(value):
    if (
        type(value) not in (int, float)
        or (type(value) is int and value.bit_length() > 1023)
        or not math.isfinite(value)
    ):
        raise ValueError("奖励权重、偏移量、缩放和数值扣减项必须是有限数字。")


def validate_terms(items):
    """Validate a complete list and copy each flat term without changing its schema."""
    if type(items) is not list or len(items) > 32:
        raise ValueError("reward_terms 必须是至多 32 项的数组。")
    names = set()
    validated = []
    for term in items:
        if type(term) is not dict or not _REQUIRED <= term.keys() <= _ALLOWED:
            raise ValueError("奖励项需要 name、source 和 weight，且不能包含其他未定义字段。")
        name = term["name"]
        if not _identifier(name) or name in names or name in _RESERVED:
            raise ValueError("奖励项名称无效、重复或与 base、terminated、formula 重名。")
        names.add(name)
        _source(term["source"])
        op = term.get("op", "identity")
        if type(op) is not str or op not in OPERATIONS:
            raise ValueError("奖励运算只支持 identity、tanh、abs、square 和 relu。")
        index = term.get("index")
        if index is not None and (type(index) is not int or not 0 <= index < 2**31):
            raise ValueError("奖励列 index 必须是非负整数或 null。")
        for field in ("weight", "offset", "scale"):
            _number(term.get(field, 1))
        if term.get("scale", 1) <= 0:
            raise ValueError("奖励缩放 scale 必须为正。")
        if "subtract" in term:
            value = term["subtract"]
            if type(value) is str:
                _source(value)
            else:
                _number(value)
        validated.append(term.copy())
    return validated


def _unique(pairs):
    record = {}
    for k, v in pairs:
        if k in record:
            raise ValueError("奖励字段重复。")
        record[k] = v
    return record


def parse_terms(value):
    """Accept the native text field or an already-decoded array. No evaluation."""
    if type(value) is str:
        if len(value) > 65536:
            raise ValueError("奖励 JSON 超出 65536 字符。")
        try:
            value = json.loads(value, object_pairs_hook=_unique)
        except (ValueError, RecursionError):
            raise ValueError("奖励配置需要有效的 JSON 数组，请检查语法和重复字段。") from None
    return validate_terms(value)


def term_sources(items):
    """Include subtraction inputs so capture can subscribe to only the needed fields."""
    sources = set()
    for term in validate_terms(items):
        sources.add(term["source"])
        if isinstance(term.get("subtract"), str):
            sources.add(term["subtract"])
    return sources


def _check_source(name, info):
    if not isinstance(info, dict) or info.get("reward_allowed", True) is not True:
        raise ValueError(f"字段 {name} 不允许用于奖励，请改选可作奖励的数值字段。")
    if info.get("available", True) is not True or info.get("missing_count", 0):
        raise ValueError(f"字段 {name} 在部分环境中缺失，请补齐来源并重新采集。")
    if info.get("nonfinite_count", 0):
        raise ValueError(f"字段 {name} 存在非有限值，请修复来源并重新采集。")


def _column(name, index, shape, *, subtract):
    if len(shape) not in (1, 2) or not shape[0] or (len(shape) == 2 and not shape[1]):
        raise ValueError(f"字段 {name} 必须是 [B] 或 [B,D] 的公开数值张量。")
    width = 1 if len(shape) == 1 else shape[1]
    if width == 1 and (subtract or index is None):
        return 0
    if index is None or index >= width:
        raise ValueError(f"字段 {name} 的 index 未指定或越界，请选择 0 至 {width - 1} 的列。")
    return index


def validate_term_metadata(items, metadata):
    """Check known snapshot fields without reading values. Return unavailable names."""
    unknown = set()
    batch = None
    for term in validate_terms(items):
        for key in ("source", "subtract"):
            name = term.get(key)
            if not isinstance(name, str):
                continue
            if name not in metadata:
                unknown.add(name)
                continue
            info = metadata[name]
            _check_source(name, info)
            shape = info.get("shape")
            if not isinstance(shape, (list, tuple)) or any(
                type(dim) is not int or dim < 1 for dim in shape
            ):
                raise ValueError(f"字段 {name} 缺少可核实的形状。")
            _column(name, term.get("index"), shape, subtract=key == "subtract")
            if batch is not None and shape[0] != batch:
                raise ValueError(f"字段 {name} 的批量与其他来源不一致。")
            batch = shape[0]
    return unknown


def compute_terms(items, ctx, metadata=None):
    """Return each transformed [B,1] tensor and its separate scalar weight."""
    terms = validate_terms(items)
    if not terms:
        return {}
    import torch

    base = ctx.get("reward")
    if (
        not torch.is_tensor(base)
        or base.ndim != 2
        or base.shape[1] != 1
        or not base.shape[0]
        or not base.is_floating_point()
    ):
        raise ValueError("奖励上下文需要 [B,1] 的浮点 reward。")

    def column(name, index, *, subtract=False):
        info = {} if metadata is None else metadata.get(name, {})
        _check_source(name, info)
        mask = info.get("mask")
        if mask is not None and (
            not torch.is_tensor(mask)
            or mask.dtype != torch.bool
            or mask.shape != (base.shape[0],)
            or not bool(mask.all())
        ):
            raise ValueError(f"字段 {name} 缺少有效环境数据，请补齐并重新采集。")
        source = ctx.get(name)
        if not torch.is_tensor(source) or source.is_complex() or source.layout != torch.strided:
            raise ValueError(f"缺少奖励数值字段 {name}，请使用包含该来源的完整批次重新采集。")
        col = _column(name, index, source.shape, subtract=subtract)
        if source.shape[0] != base.shape[0]:
            raise ValueError(f"字段 {name} 的批量与 reward 不符，请按原环境划分重新采集。")
        part = source.unsqueeze(-1) if source.ndim == 1 else source[:, col : col + 1]
        value = part.to(device=base.device, dtype=base.dtype)
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"字段 {name} 含非有限值，请修复来源并重新采集。")
        return value

    ops = {
        "identity": lambda x: x,
        "tanh": torch.tanh,
        "abs": torch.abs,
        "square": torch.square,
        "relu": torch.relu,
    }
    result = {}
    for term in terms:
        name = term["name"]
        index = term.get("index")
        value = column(term["source"], index)
        other = term.get("subtract", 0)
        if isinstance(other, str):
            other = column(other, index, subtract=True)
        else:
            other = float(other)
        normalized = (value - other - float(term.get("offset", 0))) / float(term.get("scale", 1))
        raw = ops[term.get("op", "identity")](normalized)
        weight = float(term["weight"])
        if not bool(
            (torch.isfinite(normalized) & torch.isfinite(raw) & torch.isfinite(raw * weight)).all()
        ):
            raise ValueError(f"奖励项 {name} 的算术结果非有限，请检查偏移、缩放和权重。")
        result[name] = (raw, weight)
    return result
