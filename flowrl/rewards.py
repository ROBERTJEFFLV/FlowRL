"""Composable reward terms on the pre-reset transition, independent of the task."""

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class WeightedReward:
    base_weight: float = 1.0
    index: int = 0
    operation: str = "next"
    feature_weight: float = 0.0
    end_weight: float = 0.0
    custom_weight: float = 1.0
    formula: Callable | None = None

    def __call__(self, ctx, *, terms=None):
        after = ctx["next_observation"]
        if not 0 <= self.index < after.size(-1):
            raise ValueError(
                f"观测 index {self.index} 越界，可用 0..{after.size(-1) - 1}，请检查测量区域"
            )
        i = slice(self.index, self.index + 1)
        value = after[:, i]
        if self.operation in ("delta", "abs_delta"):
            value = value - ctx["observation"][:, i]
            if self.operation == "abs_delta":
                value = value.abs()
        elif self.operation == "square_error":
            value = (value - ctx["target"]).square()
        elif self.operation != "next":
            raise ValueError("请选择有效的奖励运算")
        base = ctx["reward"]
        parts = {
            "base": (base, self.base_weight),
            f"{self.operation}[{self.index}]": (value, self.feature_weight),
            "terminated": (ctx["terminated"].float(), self.end_weight),
        }
        if self.formula is not None:
            if not callable(self.formula):
                raise ValueError("formula 应连接返回函数的 PythonScript")
            extra = self.formula({k: v.clone() for k, v in ctx.items()})
            parts["formula"] = (extra, self.custom_weight)
        reward = torch.zeros_like(base)
        for name, (raw, weight) in parts.items():
            if (
                not torch.is_tensor(raw)
                or raw.shape != base.shape
                or raw.device != base.device
                or not raw.is_floating_point()
                or not torch.isfinite(raw).all()
            ):
                raise ValueError(
                    f"{name} 需要 {base.device} 上的有限浮点张量 {list(base.shape)}"
                )
            raw = raw.float()
            contribution = raw * weight
            reward += contribution
            if terms is not None:
                terms[name] = torch.cat(
                    (raw, torch.full_like(base, weight), contribution), -1
                )
        return reward


def breakdown(terms):
    return {
        k: dict(zip(("raw", "weight", "value"), v.flatten().tolist(), strict=True))
        for k, v in terms.items()
    }
