"""Explicit publication of public numeric environment data, never state inspection.

A trusted adapter may register a reader for one exact environment type:

    def read(env, prefix, selected):
        return ({"clearance": env.clearance_m},
                {"clearance": {"unit": "m", "reward_allowed": True}})

    unregister = register_provider(MyEnvironment, read)

The reader supplies its own public fields. The framework never enumerates the
environment, unwraps wrappers or exposes strings or arbitrary object payloads.
"""

from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDictBase

from .env_data import _NUMERIC, public_key
from .env_snapshot import _label, _name

_READERS = {}
_MAX_BYTES = 64 << 20
_MAX_FIELDS = 256


def register_provider(env_type, reader):
    """Install an exact-type reader. The returned handle removes this registration."""
    if not isinstance(env_type, type) or not callable(reader):
        raise TypeError("请显式指定环境类型与公开数值读取函数。")
    if env_type in _READERS:
        raise ValueError("该环境类型已注册公开数据读取函数。")
    token = object()
    _READERS[env_type] = (token, reader)

    def unregister():
        if _READERS.get(env_type, (None,))[0] is token:
            del _READERS[env_type]

    return unregister


def _selection(prefix, selected):
    _name(prefix)
    if not all(public_key(k) for k in prefix.split("/")):
        raise ValueError("环境数据前缀无效。")
    if selected is None:
        return None
    return frozenset(
        path
        for path in selected
        if isinstance(path, str) and path.startswith(prefix + "/")
    )


def publish_provider(transition, prefix, env, *, selected=None, reader=None):
    """Ask only an opt-in adapter, with the set of requested full field paths."""
    wanted = _selection(prefix, selected)
    if wanted is not None and not wanted:
        return False
    if reader is None:
        registered = _READERS.get(type(env))
        if registered is None:
            return False
        reader = registered[1]
    values, metadata = reader(env, prefix, wanted)
    publish(transition, prefix, values, metadata, selected=wanted)
    return True


def _numeric_sequence(value, depth=0, budget=None):
    if budget is None:
        budget = [65536]
    if budget[0] < 0:
        raise ValueError("数值列表过大，请改用批量张量。")
    if type(value) in (int, float, bool):
        return True
    if type(value) not in (list, tuple) or not value:
        return False
    if depth >= 8 or len(value) > 65536:
        raise ValueError("数值列表过大，请改用批量张量。")
    budget[0] -= len(value)
    return all(_numeric_sequence(v, depth + 1, budget) for v in value)


def _tensor(value):
    if type(value) is torch.Tensor:
        if (
            value.is_meta
            or value.layout != torch.strided
            or value.dtype not in _NUMERIC
        ):
            return None
        result = value
    elif type(value) is np.ndarray or issubclass(type(value), np.generic):
        if (
            value.dtype.kind not in "biuf"
            or value.dtype.itemsize > 8
            or (value.dtype.kind == "u" and value.dtype.itemsize > 1)
        ):
            return None
        if value.nbytes > _MAX_BYTES:
            raise ValueError("公开数值数组超过快照容量。")
        result = torch.as_tensor(np.array(value, copy=True))
    elif _numeric_sequence(value):
        result = torch.tensor(value)
    else:
        return None
    if result.numel() * result.element_size() > _MAX_BYTES or result.ndim > 16:
        raise ValueError("公开数值字段的体积或维度超出限制。")
    return result if result.numel() else None


def _mask(value, batch):
    if value is None:
        return None
    mask = _tensor(value)
    if (
        mask is None
        or mask.dtype != torch.bool
        or mask.shape not in ((batch,), (batch, 1), ())
    ):
        raise ValueError("环境字段存在掩码须为按环境排列的布尔量。")
    return mask.reshape(-1).expand(batch)


def _intersect(a, b):
    if a is None:
        return b
    return a if b is None else a & b.to(a.device)


def _tree(value):
    return type(value) is dict or issubclass(type(value), TensorDictBase)


def _flatten(values, prefix, selected, batch):
    result = {}
    seen = 0
    nbytes = 0

    def visit(tree, path, depth, present):
        nonlocal seen, nbytes
        if depth > 7:
            raise ValueError("环境数值树嵌套过深。")
        for key in tree.keys():  # noqa: SIM118 - TensorDict iteration is over batch rows.
            seen += 1
            if seen > 2048:
                raise ValueError("环境数值树过大，请精简公开字段。")
            if type(key) is not str or not public_key(key):
                continue
            relative = path + key
            full = prefix + "/" + relative
            if (
                selected is not None
                and full not in selected
                and not any(p.startswith(full + "/") for p in selected)
            ):
                continue
            _name(full)
            v = tree.get(key)
            # Gym vector-info uses _key as key's presence bits. They are
            # never themselves exported or added to the policy observation.
            m = _intersect(present, _mask(tree.get("_" + key, None), batch))
            if _tree(v):
                visit(v, relative + "/", depth + 1, m)
            elif selected is None or full in selected:
                tensor = _tensor(v)
                if tensor is not None:
                    nbytes += tensor.numel() * tensor.element_size()
                    if nbytes > _MAX_BYTES:
                        raise ValueError("环境公开字段超过快照容量。")
                    result[relative] = (tensor, m)
                    if len(result) > _MAX_FIELDS:
                        raise ValueError("环境公开字段数超过限制。")

    visit(values, "", 0, None)
    return result


def _rows(values, prefix, selected, batch):
    """Stack per-lane shapes without dropping lanes or confusing absence with zero."""
    if len(values) != batch or not all(_tree(row) for row in values):
        raise ValueError("逐环境数据条数与批次不符。")
    rows = []
    keys = set()
    total = 0
    for lane in values:
        row = _flatten(lane, prefix, selected, 1)
        total += sum(t.numel() * t.element_size() for t, _ in row.values())
        keys.update(row)
        if (
            total > _MAX_BYTES
            or len(keys) > _MAX_FIELDS
            or len(keys) * batch > 1_048_576
        ):
            raise ValueError("逐环境公开字段过多或合并后超过快照容量。")
        rows.append(row)
    for key in sorted(keys):
        first = next(row[key][0] for row in rows if key in row)
        if batch * first.numel() * first.element_size() > _MAX_BYTES:
            raise ValueError("字段合并后超出快照容量。")
        parts = []
        flags = []
        for row in rows:
            if key not in row:
                parts.append(torch.zeros_like(first))
                flags.append(False)
                continue
            tensor, m = row[key]
            if tensor.shape != first.shape or tensor.device != first.device:
                raise ValueError("同名环境字段在各环境中的形状或设备不一致。")
            parts.append(tensor)
            flags.append(m is None or bool(m[0]))
        mask = (
            None
            if all(flags)
            else torch.tensor(flags, dtype=torch.bool, device=first.device)
        )
        yield key, torch.stack(parts), mask


def _batched(values, prefix, selected, batch):
    for key, (tensor, mask) in _flatten(values, prefix, selected, batch).items():
        if tensor.ndim == 0:
            tensor = tensor.expand(batch)
        elif batch == 1 and (
            tensor.shape[0] != 1
            or (isinstance(values, TensorDictBase) and not values.batch_size)
        ):
            tensor = tensor.unsqueeze(0)
        if tensor.shape[0] != batch:
            raise ValueError("环境字段首维与批次不符，请提供逐环境列表或批量张量。")
        yield key, tensor, mask


def publish(transition, prefix, values, metadata=None, *, selected=None):
    """Merge batched trees or one dict per environment into one Transition.

    Metadata is keyed by relative slash paths. Selected paths are absolute
    within the catalogue, e.g. provider/sensors/clearance. Distinct sources
    must use distinct prefixes, as duplicate writes are refused.
    """
    wanted = _selection(prefix, selected)
    if wanted is not None and not wanted:
        return
    batch = transition.batch
    if type(batch) is not int or not 1 <= batch <= 65536:
        raise ValueError("环境批量超出支持范围。")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise TypeError("环境字段元数据应以相对路径为键。")
    if _tree(values):
        columns = _batched(values, prefix, wanted, batch)
    elif type(values) in (list, tuple):
        columns = _rows(values, prefix, wanted, batch)
    else:
        raise ValueError("只能发布显式公开的数值树或逐环境列表。")
    staged = []
    size = transition.nbytes
    for key, tensor, mask in columns:
        name = prefix + "/" + key
        meta = metadata.get(key, {})
        if (
            not isinstance(meta, dict)
            or type(meta.get("reward_allowed", True)) is not bool
        ):
            raise ValueError("环境变量元数据无效。")
        mask = _intersect(mask, _mask(meta.get("mask"), batch))
        if mask is not None:
            mask = mask.to(tensor.device)
        size += tensor.numel() * tensor.element_size() + (
            batch if mask is not None else 0
        )
        if (
            name in transition.metadata
            or len(transition.metadata) + len(staged) >= _MAX_FIELDS
            or size > _MAX_BYTES
        ):
            raise ValueError("环境字段重复或容量超限，请检查来源前缀和公开范围。")
        staged.append(
            (
                name,
                tensor,
                _name(meta.get("source", prefix)),
                {
                    "unit": _label(meta.get("unit"), unit=True),
                    "frame": _label(meta.get("frame")),
                    "allowed": meta.get("reward_allowed", True),
                    "mask": mask,
                },
            )
        )
    for name, tensor, source, fields in staged:
        transition.add(name, tensor, source, **fields)
