"""Bounded Gymnasium info transport for single environments and TorchRL workers.

The workers share fixed tensor specs. Dynamic dict keys cannot be added to that
spec mid-episode. Only public numeric leaves cross this channel, never a pickled
environment, an object array or the original info dictionary.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import torch
from torchrl.data import Unbounded
from torchrl.envs.gym_like import BaseInfoDictReader

from .env_data import _NUMERIC, public_key

GYM_INFO_KEY = "_flowrl_gym_info"
_PACKET_BYTES = 16384
_DTYPES = {str(t): t for t in _NUMERIC}


def _plain(value, budget, depth=0):
    # Do not ask arbitrary Python objects to implement array conversion.
    if type(value) in (bool, int, float) or isinstance(value, (np.number, np.bool_)):
        budget[0] -= 1
        if budget[0] < 0:
            raise ValueError("Gym info 列表超过 2048 个数值。")
        return True
    return (
        depth < 6
        and type(value) in (list, tuple)
        and 0 < len(value) <= 2048
        and all(_plain(v, budget, depth + 1) for v in value)
    )


def _numeric(value):
    if type(value) is torch.Tensor:
        if value.is_meta or value.layout != torch.strided:
            return None
    elif type(value) is np.ndarray:
        if value.dtype.kind not in "biuf":
            return None
    elif not _plain(value, [2048]):
        return None
    try:
        tensor = torch.as_tensor(value)
    except (ValueError, RuntimeError, TypeError, OverflowError):
        return None
    if str(tensor.dtype) not in _DTYPES or not tensor.numel():
        return None
    if tensor.numel() > 2048 or tensor.ndim > 8:
        raise ValueError("Gym info 字段超过 2048 个数值或 8 维，请缩小公开字段。")
    return tensor


def _encode(info, selected):
    payload = bytearray()

    count = 0

    def walk(row, prefix):
        nonlocal count
        if len(prefix) >= 7:
            return
        for key, value in dict.items(row):
            count += 1
            if count > 2048:
                raise ValueError("Gym info 字段数超过限制，请精简公开字段。")
            if type(key) is not str or not public_key(key):
                continue
            # Gym uses _key for an optional presence bit. A missing value
            # must not turn into a measured zero in the worker transport.
            mask = dict.get(row, "_" + key)
            if type(mask) in (bool, np.bool_) and not mask:
                continue
            path = (*prefix, key)
            full = "/".join(path)
            if isinstance(value, dict):
                if selected is None or any(k.startswith(full + "/") for k in selected):
                    walk(value, path)
                continue
            if selected is not None and full not in selected:
                continue
            tensor = _numeric(value)
            if tensor is None:
                continue
            line = json.dumps(
                (path, str(tensor.dtype), tensor.detach().tolist()),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            if len(payload) + len(line) + 5 > _PACKET_BYTES:
                raise ValueError("Gym info 超过每环境每步 16 KiB，请减少公开字段。")
            payload.extend(line)
            payload.append(10)

    if isinstance(info, dict):
        walk(info, ())
    return payload


class _InfoReader(BaseInfoDictReader):
    def __init__(self, device, selected):
        self.device = device
        self.selected = None if selected is None else frozenset(selected)
        self.first = True
        self.first_reset = False
        self.empty = torch.zeros(_PACKET_BYTES, dtype=torch.uint8, device=device)

    @property
    def info_spec(self):
        # Explicit spec prevents TorchRL from probing an environment with a
        # random action to infer info keys before the first real step.
        return {
            GYM_INFO_KEY: Unbounded(shape=(_PACKET_BYTES,), dtype=torch.uint8, device=self.device)
        }

    def __call__(self, info_dict, tensordict):
        step = "reward" in tensordict
        selected = None if self.first or (not step and self.first_reset) else self.selected
        self.first_reset = self.first and step and bool(tensordict["done"].any())
        if step:
            self.first = False
        packet = self.empty
        if selected is None or selected:
            data = _encode(info_dict, selected)
            if data:
                packet = torch.zeros(_PACKET_BYTES, dtype=torch.uint8, device="cpu")
                struct.pack_into("<I", packet.numpy(), 0, len(data))
                packet[4 : 4 + len(data)] = torch.frombuffer(data, dtype=torch.uint8)
                packet = packet.to(self.device)
        tensordict.set(GYM_INFO_KEY, packet)
        return tensordict


def attach_gym_info(single, *, selected=()):
    """Call in each unbatched GymEnv/GymWrapper factory before wrapping workers.

    The first transition includes reset, terminal and immediate auto-reset info.
    Later transitions keep only selected slash paths, or all paths for None.
    """
    if single.batch_size or GYM_INFO_KEY in single.observation_spec:
        raise ValueError("Gym info 需要每个工作进程单独安装，且不能覆盖已有字段。")
    single.set_info_dict_reader(_InfoReader(single.device, selected))
    return single


def read_gym_info(td):
    """Decode per-lane dicts so a missing key stays distinct from a measured zero."""
    packed = td.get(GYM_INFO_KEY, None)
    if packed is None:
        return None
    if packed.dtype != torch.uint8 or packed.shape != (*td.batch_size, _PACKET_BYTES):
        raise ValueError("Gym info 封包形状或类型无效。")
    rows = []
    for raw in packed.reshape(-1, _PACKET_BYTES).cpu().numpy():
        (size,) = struct.unpack_from("<I", raw)
        if size > _PACKET_BYTES - 4:
            raise ValueError("Gym info 封包长度无效。")
        row = {}
        for line in raw[4 : 4 + size].tobytes().splitlines():
            path, dtype, values = json.loads(line)
            if not path or not all(public_key(k) for k in path) or dtype not in _DTYPES:
                raise ValueError("Gym info 封包字段无效。")
            target = row
            for key in path[:-1]:
                target = target.setdefault(key, {})
            target[path[-1]] = torch.tensor(values, dtype=_DTYPES[dtype])
        rows.append(row)
    return rows
