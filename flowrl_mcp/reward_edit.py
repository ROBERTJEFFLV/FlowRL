"""Strict data-only edits shared by exported graphs and live canvas proposals."""

import json

from flowrl.env_snapshot import _label
from flowrl.reward_terms import (
    STATIC_SOURCES,
    _number,
    parse_terms,
    term_sources,
    validate_term_metadata,
    validate_terms,
)


def _unit(value):
    try:
        unit = _label(value, unit=True)
    except ValueError:
        unit = None
    if (
        not unit
        or unit.casefold() in {"unknown", "none", "null", "未知", "不明", "n/a", "na"}
        or not any(c.isalnum() or c in "%°" for c in unit)
    ):
        raise ValueError("请先向用户确认单位 unit，不能猜测单位。")
    return unit


# A known field name does not imply that its columns have a known unit.
_UNIT_OPTIONAL = {"env_reward", "tracking", "done", "terminated", "truncated"}


def check_sources(terms, metadata, mappings, units):
    sources = term_sources(terms)
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("请先读取环境变量目录。")
        missing = validate_term_metadata(terms, metadata)
        if missing:
            raise ValueError(f"快照缺少字段 {min(missing)}，请核对运行与变量目录。")
        for name in sorted(sources):
            if metadata[name].get("reward_allowed") is not True:
                raise ValueError(f"字段 {name} 需要明确允许用于奖励。")

    for term in terms:
        known = set()
        hint = units.get(term["name"])
        if hint:
            known.add(hint)
        for name in sorted(term_sources([term])):
            recorded = metadata[name].get("unit") if metadata is not None else None
            if recorded not in (None, "", "unknown"):
                known.add(_unit(recorded))
            elif name not in _UNIT_OPTIONAL and term["name"] in mappings and not hint:
                raise ValueError(f"字段 {name} 单位不明，请向用户确认后提供 unit。")
        if len(known) > 1:
            raise ValueError("来源、扣减字段与 unit 的单位不一致，请核对后再编辑。")

    return [
        f"动态字段 {name} 未经快照验证，请核实形状、索引、单位和奖励权限。"
        for name in sorted(sources - STATIC_SOURCES)
        if metadata is None
    ]


def edit_terms(current, edits, metadata=None):
    """Edit a copy. Unit hints scope to this check and never enter the reward JSON."""
    if type(edits) is not list or not 1 <= len(edits) <= 32:
        raise ValueError("请提供 1 至 32 个奖励编辑操作。")
    by_name = {term["name"]: term for term in parse_terms(current)}
    seen, mappings, units = set(), set(), {}
    for edit in edits:
        if type(edit) is not dict or type(edit.get("name")) is not str:
            raise ValueError("每项编辑需要指定奖励名称 name。")
        name, action = edit["name"], edit.get("action")
        if name in seen:
            raise ValueError("同一批内不能重复编辑同名奖励。")
        seen.add(name)
        if action not in ("add", "set", "multiply", "remove"):
            raise ValueError("action 仅支持 add、set、multiply、remove。")
        if action == "add" and name in by_name:
            raise ValueError("奖励名重复，请更换名称或使用 set。")
        if action != "add" and name not in by_name:
            raise ValueError("奖励项不存在，请核对名称。")

        fields = {k: v for k, v in edit.items() if k not in ("action", "name", "unit")}
        if "unit" in edit:
            units[name] = _unit(edit["unit"])
        if action == "remove":
            if fields or name in units:
                raise ValueError("remove 只接受 action 和 name。")
            del by_name[name]
        elif action == "multiply":
            if fields.keys() != {"factor"}:
                raise ValueError("multiply 需要明确的倍数 factor。")
            _number(fields["factor"])
            by_name[name]["weight"] *= fields["factor"]
        else:
            if action == "add":
                if not {"source", "weight"} <= fields.keys():
                    raise ValueError(
                        "请向用户确认奖励来源 source 和权重 weight，不能猜测。"
                    )
                by_name[name] = {"name": name}
            if not fields:
                raise ValueError("set 至少需要一个要修改的奖励字段。")
            if fields.keys() - {"weight"}:
                mappings.add(name)
            by_name[name].update(fields)

    terms = validate_terms(list(by_name.values()))
    check_canvas_values(terms)
    return terms, check_sources(terms, metadata, mappings, units)


def check_canvas_values(terms):
    """Match the editor’s public JSON range before offering any operation."""
    for term in terms:
        for value in term.values():
            if type(value) in (int, float) and abs(value) >= 2**53:
                raise ValueError("数值超过画布安全整数的范围。")
    if len(json.dumps(terms, ensure_ascii=False, separators=(",", ":"))) > 65536:
        raise ValueError("奖励 JSON 超出 65536 字符。")
