"""Read only public numeric transition fields. Never inspect an environment object."""

import re

import torch
from tensordict import TensorDictBase

_NAME = re.compile(r"[^\W_][\w-]*(?:\.[^\W_][\w-]*)*")
_PRIVATE = re.compile(
    r"password|passwd|secret|token|credential|auth|api[_-]?key|private|session|cookie|"
    r"(?:^|[._-])(?:env|environ|system|key|path|file|config|url|home|user)(?:$|[._-])|密码|密钥"
    r"|(?:^|[^\w])(?:sk-|ghp_|github_pat_)[a-z0-9_-]{8,}",
    re.IGNORECASE,
)
_NUMERIC = {
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


def public_key(key):
    return (
        isinstance(key, str)
        and len(key) <= 64
        and _NAME.fullmatch(key) is not None
        and not _PRIVATE.search(key)
    )


class Transition:
    """One environment step. Capture pre-step data before an in-place env can reuse its buffers."""

    def __init__(self, batch, selected=None):
        self.selected = selected
        self.batch = batch
        self.nbytes = 0
        self.values = {}
        self.metadata = {}

    def add(
        self, name, value, source, *, allowed=True, unit=None, frame=None, mask=None
    ):
        if self.selected is not None and name not in self.selected:
            return
        if name in self.metadata:
            raise ValueError(f"重复环境变量 {name}")
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or value.dtype not in _NUMERIC
        ):
            return
        if value.ndim == 0 or value.shape[0] != self.batch or not value.numel():
            return
        if len(name) > 192 or len(self.metadata) >= 256:
            raise ValueError("环境快照字段过多或路径过长，请缩小公开数据范围。")
        self.nbytes += value.numel() * value.element_size()
        if self.nbytes > 64 * 1024 * 1024:
            raise ValueError("环境快照超过 64 MiB，请减少环境数或传感器分辨率。")
        self.values[name] = value.detach().clone()
        self.metadata[name] = {
            "source": source,
            "unit": unit,
            "frame": frame,
            "available": True,
            "reward_allowed": bool(allowed and value.ndim <= 2),
        }
        if mask is not None:
            self.metadata[name]["mask"] = mask.detach().clone()

    def tree(self, data, prefix, mask=None):
        if not isinstance(data, TensorDictBase):
            return
        unbatched = not data.batch_size

        def visit(td, path, depth):
            if depth > 7:
                return
            for key in td.keys():  # noqa: SIM118 - TensorDict iteration is over batch rows.
                if not public_key(key) or (
                    depth == 0
                    and key
                    in (
                        "info",
                        "next",
                        "action",
                        "reward",
                        "done",
                        "terminated",
                        "truncated",
                    )
                ):
                    continue
                name = f"{path}/{key}"
                if self.selected is not None and not any(
                    p == name or p.startswith(name + "/") for p in self.selected
                ):
                    continue
                value = td.get(key)
                if isinstance(value, TensorDictBase):
                    visit(value, name, depth + 1)
                elif isinstance(value, torch.Tensor):
                    self.add(
                        name,
                        value.unsqueeze(0) if unbatched else value,
                        prefix,
                        mask=mask,
                        allowed=mask is None,
                    )

        visit(data, prefix, 0)

    def before(self, state, observation, action):
        self.add("observation", observation, "policy")
        self.add("action", action, "policy")
        self.tree(state, "state")
        self.info(state, "info")

    def info(self, data, prefix, reset=None):
        from .gym_info import read_gym_info
        from .providers import publish

        if self.selected is not None and not any(
            p.startswith(prefix + "/") for p in self.selected
        ):
            return
        rows = read_gym_info(data) if isinstance(data, TensorDictBase) else None
        raw = data.get("info", None) if isinstance(data, TensorDictBase) else None
        if rows is not None and raw is not None:
            raise ValueError("多个环境 info 来源，须为自定义字段另取名称。")
        values = rows if rows is not None else raw
        if values is None:
            return
        if isinstance(values, TensorDictBase) and not values.batch_size:
            values = [values]
        publish(self, prefix, values, selected=self.selected)
        if reset is not None:
            for key, meta in self.metadata.items():
                if key.startswith(prefix + "/"):
                    meta["reward_allowed"] = False
                    mask = reset.to(self.values[key].device)
                    meta["mask"] = meta.get("mask", mask) & mask

    def reset(self, data, done):
        mask = done.reshape(self.batch)
        if mask.any():
            self.tree(data, "reset", mask)
            self.info(data, "reset_info", mask)

    def after(self, end, observation, base, done, terminated, truncated):
        self.add("next_observation", observation, "transition")
        self.add("env_reward", base, "transition")
        self.add("done", done, "transition")
        self.add("terminated", terminated, "transition")
        self.add("truncated", truncated, "transition")
        self.tree(end, "next")
        self.info(end, "next_info")

    def public_sources(self):
        from .reward_terms import DYNAMIC_PREFIXES

        return sorted(
            key
            for key in self.metadata
            if key.partition("/")[0] in DYNAMIC_PREFIXES and self._usable(key)
        )

    def _usable(self, key):
        meta = self.metadata.get(key, {})
        mask = meta.get("mask")
        return (
            meta.get("reward_allowed", False)
            and (mask is None or bool(mask.all()))
            and bool(torch.isfinite(self.values[key]).all())
        )

    def required(self, selected, device):
        # A missing lane is never a zero reward. Fail before calling any formula.
        fields = {}
        for key in sorted(selected):
            if not self._usable(key):
                raise ValueError(
                    f"奖励字段 {key} 缺失、非有限或不能用作奖励，请核对来源并重新采集。"
                )
            fields[key] = self.values[key].to(device)
        return fields

    def complete(self, reward):
        self.add("reward", reward, "reward", allowed=False)
        return self.values, self.metadata
