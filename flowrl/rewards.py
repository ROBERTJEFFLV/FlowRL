"""Composable reward terms on the pre-reset transition, independent of the task."""

from dataclasses import dataclass, field, replace
from typing import Callable

import torch

from .reward_terms import STATIC_SOURCES, compute_terms, term_sources, validate_terms


@dataclass(frozen=True)
class WeightedReward:
    base_weight: float = 1.0
    index: int = 0
    operation: str = "next"
    feature_weight: float = 0.0
    end_weight: float = 0.0
    custom_weight: float = 1.0
    formula: Callable | None = None
    reward_terms: list[dict] = field(default_factory=list)
    reward_context: bool = False

    def __post_init__(self):
        if type(self.reward_context) is not bool:
            raise ValueError("reward_context 必须是布尔值")
        object.__setattr__(self, "reward_terms", validate_terms(self.reward_terms))

    def __call__(self, ctx, *, terms=None, metadata=None):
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
            extra = self.formula(script_inputs(ctx, self.reward_context))
            parts["formula"] = (extra, self.custom_weight)
        if self.reward_terms:
            parts.update(compute_terms(self.reward_terms, ctx, metadata))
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
            if self.reward_terms and not torch.isfinite(contribution).all():
                raise ValueError(f"{name} 的加权奖励非有限，请检查权重和范围")
            reward += contribution
            if terms is not None:
                terms[name] = torch.cat(
                    (raw, torch.full_like(base, weight), contribution), -1
                )
        if self.reward_terms and not torch.isfinite(reward).all():
            raise ValueError("总奖励非有限，请检查权重和范围")
        return reward


def breakdown(terms):
    return {
        k: dict(zip(("raw", "weight", "value"), v.flatten().tolist(), strict=True))
        for k, v in terms.items()
    }


def script_inputs(ctx, enabled):
    """Legacy scripts get exactly the old keys. Only opt-in scripts see extension data."""
    return {
        k: v.clone()
        for k, v in ctx.items()
        if enabled or ("/" not in k and k != "done")
    }


def requested_sources(cfg):
    return term_sources(cfg.reward_terms) - STATIC_SOURCES


def resolve_reward(cfg, reward_fn):
    """Normalize the CLI and node declarations before constructing any environment."""
    items = validate_terms(cfg.reward_terms)
    context = cfg.reward_context
    if type(context) is not bool:
        raise ValueError("reward_context 必须是布尔值")
    if isinstance(reward_fn, WeightedReward):
        if items and reward_fn.reward_terms and items != reward_fn.reward_terms:
            raise ValueError("配置与奖励节点的 reward_terms 不一致，请保留同一份声明。")
        items = items or reward_fn.reward_terms
        context = context or reward_fn.reward_context
        if reward_fn.reward_terms != items or context != reward_fn.reward_context:
            reward_fn = replace(reward_fn, reward_terms=items, reward_context=context)
    elif items:
        if reward_fn is not None:
            raise ValueError("请将脚本接到 FlowRLReward.formula 后再组合声明式奖励。")
        reward_fn = WeightedReward(reward_terms=items, reward_context=context)
    if items or context:
        cfg = replace(
            cfg, reward_terms=items, reward_context=context, capture_env_data=True
        )
    return cfg, reward_fn
