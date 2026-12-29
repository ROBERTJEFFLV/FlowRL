"""First-step public numeric data. The reader needs only the standard library.

The bounded JSON catalogue describes contiguous little-endian arrays. A
per-environment presence mask, when needed, follows its array. A null preview
or page element with a true presence bit denotes a non-finite value.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
from contextlib import contextmanager
from pathlib import Path

_CATALOG = "environment.json"
_DATA = "environment.bin"
_MAX_CATALOG = 1 << 20
_MAX_DATA = 64 << 20
_MAX_FIELDS = 256
_MAX_PAGE = 1024
_FORMAT = {
    "bool": "?",
    "uint8": "B",
    "int8": "b",
    "int16": "h",
    "int32": "i",
    "int64": "q",
    "float16": "e",
    "bfloat16": "H",
    "float32": "f",
    "float64": "d",
}
_PRIVATE = re.compile(
    r"password|passwd|secret|token|authorization|api[_-]?key|credential|private|session|cookie|密码|密钥|(?:^|[.:/_-])(?:environ|system|config|path|file|user|home|auth)(?:$|[.:/_-])"
    r"|(?:^|[^\w])(?:sk-|ghp_|github_pat_)[a-z0-9_-]{8,}",
    re.IGNORECASE,
)
_FIELDS = {
    "name",
    "shape",
    "dtype",
    "unit",
    "frame",
    "source",
    "available",
    "reward_allowed",
    "count",
    "finite_count",
    "nonfinite_count",
    "missing_count",
    "min",
    "max",
    "mean",
    "preview",
    "preview_valid",
    "offset",
    "mask_count",
}


def _require(ok):
    if not ok:
        raise ValueError("环境快照结构、字段或数据校验失败，请检查来源或重新采集。")


def _name(name):
    _require(isinstance(name, str) and 1 <= len(name) <= 192 and not _PRIVATE.search(name))
    _require(all(re.fullmatch(r"[^\W_][\w-]{0,63}", part) for part in re.split("[.:/]", name)))
    return name


def _label(text, *, unit=False):
    _require(text is None or isinstance(text, str))
    if text in (None, "", "unknown"):
        return None
    pattern = r"[\w%°·^*+.-]+(?:/[\w%°·^*+.-]+)*" if unit else r"[\w.:-]+"
    _require(
        isinstance(text, str)
        and len(text) <= 64
        and re.fullmatch(pattern, text)
        and ".." not in text
        and not _PRIVATE.search(text)
    )
    return text


def _json(data):
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def _unique(pairs):
    record = {}
    for k, v in pairs:
        _require(k not in record)
        record[k] = v
    return record


@contextmanager
def _directory(directory):
    # Open each path component without following a directory symlink, pinning
    # the run while both fixed files are read. No catalogue-provided paths.
    path = Path(directory)
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    fd = None
    try:
        fd = os.open(path.anchor or ".", flags)
        for part in path.parts[1 if path.anchor else 0 :]:
            _require(part != "..")
            nxt = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd
    except OSError:
        raise ValueError("环境快照不存在、不可访问、已存在或包含不安全链接。") from None
    finally:
        if fd is not None:
            os.close(fd)


def _read(fd, name, limit):
    with os.fdopen(
        os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd), "rb"
    ) as f:
        info = os.fstat(f.fileno())
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= limit)
        raw = f.read(info.st_size + 1)
        _require(len(raw) == info.st_size)
        return raw


def _size(shape, dtype):
    _require(
        isinstance(dtype, str) and dtype in _FORMAT and isinstance(shape, list) and len(shape) <= 16
    )
    _require(all(type(v) is int and 1 <= v <= _MAX_DATA for v in shape))
    size = math.prod(shape) * struct.calcsize("<" + _FORMAT[dtype])
    _require(size <= _MAX_DATA)
    return size


def _page(row, raw, offset, limit):
    end = min(row["count"], offset + limit)
    values, valid = [], []
    if end > offset:
        dtype = row["dtype"]
        fmt = struct.Struct("<" + _FORMAT[dtype])
        start = row["offset"]
        mask = start + row["count"] * fmt.size
        for i in range(offset, end):
            present = not row["mask_count"] or bool(
                raw[mask + i * row["mask_count"] // row["count"]]
            )
            val = fmt.unpack_from(raw, start + i * fmt.size)[0]
            if dtype == "bfloat16":
                val = struct.unpack("<f", struct.pack("<I", val << 16))[0]
            valid.append(present)
            values.append(val if present and math.isfinite(val) else None)
    return values, valid


def _public(row):
    return {k: v for k, v in row.items() if k not in ("offset", "mask_count")}


def _validate(row, raw, start):
    _require(isinstance(row, dict) and row.keys() == _FIELDS)
    _name(row["name"])
    _name(row["source"])
    _label(row["unit"], unit=True)
    _label(row["frame"])
    _require(type(row["available"]) is bool and type(row["reward_allowed"]) is bool)
    for k in ("offset", "count", "finite_count", "nonfinite_count", "missing_count", "mask_count"):
        _require(type(row[k]) is int and 0 <= row[k] <= _MAX_DATA)
    n = row["count"]
    _require(
        start == row["offset"]
        and n == row["finite_count"] + row["nonfinite_count"] + row["missing_count"]
    )
    if n:
        start += _size(row["shape"], row["dtype"])
        _require(n == math.prod(row["shape"]))
    else:
        _require(row["dtype"] is None and row["shape"] == [])
    m = row["mask_count"]
    _require(start + m <= len(raw))
    if m:
        _require(bool(row["shape"]) and m == row["shape"][0])
        mask = raw[start : start + m]
        _require(
            mask.count(0) + mask.count(1) == m and row["missing_count"] == mask.count(0) * (n // m)
        )
    else:
        _require(row["missing_count"] == 0)
    _require(row["available"] == (n > row["missing_count"]))
    _require(not row["reward_allowed"] or (n and n == row["finite_count"]))
    for k in ("min", "max", "mean"):
        val = row[k]
        _require(
            (type(val) in (int, float) and math.isfinite(val))
            if row["finite_count"]
            else val is None
        )
    preview, valid = _page(row, raw, 0, 8)
    _require(
        _json(row["preview"]) == _json(preview) and _json(row["preview_valid"]) == _json(valid)
    )
    return start + m


def _load(directory):
    with _directory(directory) as fd:
        manifest = _read(fd, _CATALOG, _MAX_CATALOG)
        raw = _read(fd, _DATA, _MAX_DATA)
    try:
        doc = json.loads(manifest.decode(), object_pairs_hook=_unique)
        _require(
            isinstance(doc, dict)
            and set(doc) == {"schema", "variables", "sha256", "catalog_sha256"}
        )
        digest = doc.pop("catalog_sha256")
        _require(
            type(doc["schema"]) is int
            and doc["schema"] == 1
            and hashlib.sha256(_json(doc)).hexdigest() == digest
        )
        _require(hashlib.sha256(raw).hexdigest() == doc["sha256"])
        rows = doc["variables"]
        _require(isinstance(rows, list) and 1 <= len(rows) <= _MAX_FIELDS)
        cursor = 0
        names = set()
        for row in rows:
            cursor = _validate(row, raw, cursor)
            _require(row["name"] not in names)
            names.add(row["name"])
        _require(cursor == len(raw))
    except (ValueError, TypeError, RecursionError, OverflowError, IndexError, struct.error):
        raise ValueError("环境快照已损坏或版本不兼容，请重新采集。") from None
    return rows, raw


def list_variables(directory):
    """Verify both files before returning the bounded variable directory."""
    rows, _ = _load(directory)
    return [_public(row) for row in rows]


def read_variable(directory, name, offset=0, limit=100):
    """A bounded slice of the row-major flattened array. Never unpickle data."""
    _name(name)
    if (
        type(offset) is not int
        or offset < 0
        or type(limit) is not int
        or not 1 <= limit <= _MAX_PAGE
    ):
        raise ValueError("offset 须为非负整数，limit 须为 1 至 1024 的整数。")
    rows, raw = _load(directory)
    row = next((r for r in rows if r["name"] == name), None)
    if row is None or offset > row["count"]:
        raise ValueError("未找到该环境字段或分页起点越界，请先查询变量目录。")
    values, valid = _page(row, raw, offset, limit)
    end = offset + len(values)
    return {
        **_public(row),
        "offset": offset,
        "limit": limit,
        "values": values,
        "valid": valid,
        "next_offset": end if end < row["count"] else None,
    }


def _append(raw, name, tensor, meta, torch):
    _require(isinstance(meta, dict))
    allowed = meta.get("reward_allowed", False)
    available = meta.get("available", tensor is not None)
    _require(type(allowed) is bool and type(available) is bool)
    row = {
        "name": _name(name),
        "unit": _label(meta.get("unit"), unit=True),
        "frame": _label(meta.get("frame")),
        "source": _name(meta.get("source", name)),
        "offset": len(raw),
        "dtype": None,
        "shape": [],
        "mask_count": 0,
        "count": 0,
        "missing_count": 0,
        "finite_count": 0,
        "nonfinite_count": 0,
        "available": False,
        "reward_allowed": False,
        "min": None,
        "max": None,
        "mean": None,
        "preview": [],
        "preview_valid": [],
    }
    if not available:
        return row
    _require(
        isinstance(tensor, torch.Tensor) and tensor.layout == torch.strided and not tensor.is_meta
    )
    shape, dtype = list(tensor.shape), str(tensor.dtype).removeprefix("torch.")
    size = _size(shape, dtype)
    mask = meta.get("mask")
    if mask is not None:
        _require(
            isinstance(mask, torch.Tensor)
            and mask.dtype == torch.bool
            and shape
            and list(mask.shape) == shape[:1]
        )
    _require(len(raw) + size + (shape[0] if mask is not None else 0) <= _MAX_DATA)
    x = tensor.detach().cpu().contiguous().resolve_neg()
    n = x.numel()
    row.update(shape=shape, dtype=dtype, count=n, available=True)
    if mask is not None:
        mask = mask.detach().cpu().contiguous()
        row["mask_count"] = len(mask)
        row["missing_count"] = (len(mask) - int(mask.sum())) * (n // len(mask))
        row["available"] = n > row["missing_count"]
        x = x.masked_fill(~mask.view(-1, *([1] * (x.ndim - 1))), 0)
    raw.extend(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    if mask is not None:
        raw.extend(mask.numpy().tobytes())
        x = x[mask]
    finite = x[torch.isfinite(x)] if x.is_floating_point() else x
    count = finite.numel()
    row["finite_count"] = count
    row["nonfinite_count"] = n - row["missing_count"] - count
    row["reward_allowed"] = allowed and count == n
    if count:
        lo, hi = finite.min().item(), finite.max().item()
        if dtype == "bool":
            lo, hi = int(lo), int(hi)
        mean = finite.mean(dtype=torch.float64).item()
        if not math.isfinite(mean):
            # A vector of finite float64 maxima still has a finite mean.
            scale = max(abs(lo), abs(hi))
            mean = (finite / scale).mean().item() * scale
        row.update(min=lo, max=hi, mean=mean)
    row["preview"], row["preview_valid"] = _page(row, raw, 0, 8)
    return row


def write_snapshot(directory, values, metadata):
    """Write once into an existing run. Publish the catalogue after the data."""
    import torch

    _require(sys.byteorder == "little" and isinstance(values, dict) and isinstance(metadata, dict))
    names = values.keys() | metadata.keys()
    _require(1 <= len(names) <= _MAX_FIELDS)
    raw = bytearray()
    rows = []
    for key in sorted(_name(k) for k in names):
        meta = metadata.get(key, {})
        _require(key in values or (isinstance(meta, dict) and meta.get("available") is False))
        rows.append(_append(raw, key, values.get(key), meta, torch))
    doc = {"schema": 1, "variables": rows, "sha256": hashlib.sha256(raw).hexdigest()}
    doc["catalog_sha256"] = hashlib.sha256(_json(doc)).hexdigest()
    manifest = _json(doc)
    _require(len(manifest) <= _MAX_CATALOG)
    with _directory(directory) as fd:
        created = []
        try:
            for name, content in ((_DATA, raw), (_CATALOG, manifest)):
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                with os.fdopen(os.open(name, flags, 0o600, dir_fd=fd), "wb") as stream:
                    created.append(name)
                    stream.write(content)
        except OSError:
            for name in reversed(created):
                os.unlink(name, dir_fd=fd)
            raise
    return {
        "schema": 1,
        "catalog": _CATALOG,
        "data": _DATA,
        "variables": [_public(r) for r in rows],
    }
