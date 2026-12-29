from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


def example_csv():
    return str(Path(__file__).resolve().parents[1] / "examples" / "targets.csv")


@dataclass
class Config:
    backend: str = "gym"
    env_id: str = "InvertedPendulum-v5"
    num_envs: int = 1
    device: str = "cpu"
    obs_key: str = "observation"
    critic_key: str = ""
    dt: float = 0.0
    seed: int = 7
    steps: int = 128
    updates: int = 3
    epochs: int = 3
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.0
    value_coef: float = 0.5
    grad_clip: float = 1.0
    hidden: int = 64
    model: str = "mlp"
    include_target: bool = True
    source: str = "constant"
    target: float = 0.0
    csv_path: str = ""
    udp_port: int = 9876
    timeout: float = 2.0
    index: int = 0
    weight: float = 0.0
    scale: float = 1.0
    reward_mode: str = "add"
    aux_weight: float = 0.0
    output: str = "runs"
    checkpoint: str = ""
    eval_steps: int = 32
    eval_one_episode: bool = False
    eval_score_goal: float = 0.0
    # Optional image branch, actor only. Accepts HWC or CHW.
    image_key: str = ""
    # Per-episode step limit for Gym. Zero uses the task default.
    max_steps: int = 0
    freeze_actor: bool = False
    freeze_critic: bool = False
    window: str = ""
    shared_visual: bool = False
    inspect_updates: bool = False
    capture_env_data: bool = False
    ale_frameskip: int = 4
    ale_sticky: float = 0.25
    workers: str = "serial"
    reward_terms: list[dict] = field(default_factory=list)
    reward_context: bool = False

    @property
    def arcade(self):
        return self.backend == "gym" and self.env_id.startswith("ALE/")

    def validate(self, *, offline=False):
        from .reward_terms import validate_terms

        validate_terms(self.reward_terms)
        for k, default in vars(Config()).items():
            val = getattr(self, k)
            if isinstance(default, float):
                if type(val) not in (float, int) or not math.isfinite(val):
                    raise ValueError(f"{k} must be finite")
            elif type(val) is not type(default):
                raise TypeError(
                    f"{k} should be {type(default).__name__}, got {type(val).__name__}"
                )
        for k, choices in [
            ("backend", ("gym", "isaac", "window")),
            ("workers", ("serial", "process")),
            ("source", ("csv", "constant", "udp")),
            ("model", ("mlp", "gru")),
            ("reward_mode", ("metric", "add", "replace")),
        ]:
            if getattr(self, k) not in choices:
                raise ValueError(f"{k} must be one of {choices}")
        for k in [
            "steps",
            "updates",
            "epochs",
            "hidden",
            "num_envs",
            "lr",
            "grad_clip",
            "scale",
            "timeout",
        ]:
            if getattr(self, k) <= 0:
                raise ValueError(f"{k} must be positive")
        for k in [
            "index",
            "eval_steps",
            "eval_score_goal",
            "dt",
            "weight",
            "entropy",
            "aux_weight",
            "value_coef",
            "max_steps",
            "seed",
        ]:
            if getattr(self, k) < 0:
                raise ValueError(f"{k} must be nonnegative")
        if self.arcade and (self.ale_frameskip < 1 or not 0 <= self.ale_sticky <= 1):
            raise ValueError("ALE 每步帧数至少为 1，动作重复概率须在 [0, 1] 内")
        if (
            self.eval_steps
            and (self.eval_one_episode or self.eval_score_goal)
            and self.num_envs != 1
        ):
            raise ValueError("单回合或目标分数评估需要 num_envs=1")
        if not (
            0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip < 1
        ):
            raise ValueError("gamma/lambda must be in [0,1], clip in (0,1)")
        if self.source == "udp" and self.num_envs != 1:
            raise ValueError(
                "UDP is single-environment. Use a recorded CSV for parallel runs."
            )
        if self.seed + 10000 >= 2**63:
            raise ValueError("seed is too large")
        if self.backend == "isaac" and self.max_steps:
            raise ValueError("Configure episode length inside the Isaac task.")
        if self.workers == "process" and self.backend != "gym":
            raise ValueError(
                "workers=process 仅支持 Gym。Isaac 使用原生向量环境，外部窗口需要单独授权。"
            )
        if self.shared_visual and not self.image_key:
            raise ValueError("共享视觉输入需要 image_key")
        if self.backend == "window":
            if not self.window or (not offline and self.num_envs != 1):
                raise ValueError("请在 FlowRLEnv 选择一个外部窗口并应用设置")
            if (
                not self.shared_visual
                or self.image_key != "pixels"
                or self.obs_key != "signals"
            ):
                raise ValueError("外部窗口使用共享 pixels，signals 只用于奖励")
        if self.reward_mode == "replace" and not self.weight:
            raise ValueError(
                "reward_mode=replace requires weight > 0 to avoid a zero reward."
            )
        if (
            not offline
            and self.source == "csv"
            and not Path(self.csv_path).expanduser().is_file()
        ):
            raise FileNotFoundError(
                f"csv_path: {self.csv_path!r}. Supply a readable targets CSV file."
            )
        if not self.obs_key or not self.env_id:
            raise ValueError("env_id and obs_key are required")
