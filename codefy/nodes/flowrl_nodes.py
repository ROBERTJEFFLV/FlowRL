"""Trusted CodefyUI custom nodes for FlowRL. Nothing is stepped on a browser wire."""

from __future__ import annotations

import json
import math
import os
import base64
from pathlib import Path

from app.core.loop_control import interrupted_result, stop_checker
from app.core.node_base import (
    BaseNode,
    DataType as D,
    MEDIA_CHART,
    MEDIA_IMAGE,
    ParamDefinition as Param,
    ParamType as T,
    PortDefinition as Port,
)
from flowrl.config import Config, example_csv


def field(name, label, *, choices=None, **kwargs):
    """Use runtime defaults and types in the editor as well."""
    value = getattr(Config, name)
    kind = {str: T.STRING, int: T.INT, float: T.FLOAT, bool: T.BOOL}[type(value)]
    return Param(
        name,
        T.SELECT if choices else kind,
        value,
        label,
        options=choices or [],
        **kwargs,
    )


def values(cls, params):
    return {p.name: params.get(p.name, p.default) for p in cls.define_params()}


class _Settings(BaseNode):
    CATEGORY = "FlowRL"
    cacheable = False

    @classmethod
    def define_inputs(cls):
        return []

    @classmethod
    def define_outputs(cls):
        return [Port(cls.port, D.ANY, cls.DESCRIPTION)]

    def execute(self, inputs, params):
        # ANY is CodefyUI's port type for a dict. Refuse an accidental swap at the sink.
        return {self.port: {self.port: values(self, params)}}


class FlowRLEnv(_Settings):
    NODE_NAME = "FlowRLEnv"
    port = "env"
    DESCRIPTION = (
        "环境输入 · Window Capture、Gymnasium / MuJoCo、Atari ALE、Isaac Lab。"
    )
    DETAILS = (
        "Gym 的 workers 选 serial 同进程逐个执行，短任务启动快。选 process 每环境独立进程，策略仍批量推理。"
        "Gym 可填 ALE/Breakout-v5。Atari 默认为共享 RGB 视觉策略，控制周期按每秒 60 帧估算。"
        "Isaac Lab 需单独安装并指定解释器。"
        "时间步按每个动作对应的控制周期计算。选 window 后打开窗口与画面，检查输入和控制。"
    )

    @classmethod
    def define_params(cls):
        native = {"backend": ["gym", "isaac"]}
        return [
            field("backend", "环境入口", choices=["gym", "isaac", "window"]),
            field(
                "window",
                "选择本机 X11 窗口、画面与控制",
                visible_when={"backend": "window"},
            ),
            field(
                "env_id",
                "任务 ID，如 CartPole-v1、ALE/Breakout-v5。TorchRL-Pendulum-v0 支持 CPU/GPU 张量并行，workers 选 serial。",
                visible_when=native,
            ),
            field("num_envs", "并行环境数", min_value=1, visible_when=native),
            field(
                "workers",
                "serial 同进程，适合短任务。process 每环境一个 CPU 子进程，启动较慢。",
                choices=["serial", "process"],
                visible_when={"backend": "gym"},
            ),
            field("obs_key", "决策时可用的向量观测键", visible_when=native),
            field(
                "critic_key",
                "Critic 专用观测键，留空沿用 obs_key",
                advanced=True,
                visible_when=native,
            ),
            field(
                "image_key",
                "可选图像键。CNN 默认供 Actor 使用，启用 shared_visual 后与 Critic 共享。"
                "输入按 CHW 转为 float32，uint8 除以 255，浮点图像保留原范围。",
                advanced=True,
                visible_when=native,
            ),
            field(
                "shared_visual",
                "共享 CNN 与可选 GRU，原始向量仅用于奖励",
                advanced=True,
                visible_when={"backend": "gym"},
            ),
            field(
                "dt",
                "控制周期（秒），0 表示自动读取",
                min_value=0,
                advanced=True,
                visible_when=native,
            ),
            field(
                "max_steps",
                "回合步数上限，0 沿用任务默认",
                min_value=0,
                advanced=True,
                visible_when={"backend": ["gym", "window"]},
            ),
            field(
                "ale_frameskip",
                "ALE 每次决策推进的帧数（v5 默认 4）",
                min_value=1,
                advanced=True,
                visible_when={"backend": "gym"},
            ),
            field(
                "ale_sticky",
                "ALE 继续执行上一动作的概率（v5 默认 0.25）",
                min_value=0,
                max_value=1,
                advanced=True,
                visible_when={"backend": "gym"},
            ),
        ]

    def execute(self, inputs, params):
        result = super().execute(inputs, params)
        env = result[self.port][self.port]
        if env["backend"] != "gym":
            env["workers"] = "serial"
        if env["backend"] == "window":
            env.update(
                env_id="X11",
                num_envs=1,
                obs_key="signals",
                critic_key="",
                image_key="pixels",
                dt=0.0,
                shared_visual=True,
            )
        else:
            env["window"] = ""
        if env["backend"] == "isaac":
            env["max_steps"] = 0
            env["shared_visual"] = False
        return result


class FlowRLEnvData(_Settings):
    NODE_NAME = "FlowRLEnvData"
    port = "env"
    DESCRIPTION = "环境数据。按需记录首次环境步的公开数值，不向策略添加输入。"
    DETAILS = (
        "env 接在 FlowRLEnv.env 和 FlowRLRun.env 之间，数据仅在实际采样后产生。"
        "可将 signal 接到 FlowRLReward.signal，指定公开字段与计算方式。"
        "先选列并扣减，再减偏移、除以尺度、应用变换，最后乘权重。"
    )

    @classmethod
    def define_inputs(cls):
        return [Port("env", D.ANY, "FlowRLEnv 的环境配置")]

    @classmethod
    def define_outputs(cls):
        return [
            Port("env", D.ANY, "环境配置 → FlowRLRun.env"),
            Port("signal", D.ANY, "单项奖励声明 → FlowRLReward.signal"),
        ]

    @classmethod
    def define_params(cls):
        return [
            field("capture_env_data", "记录首步前后的环境变量、动作、奖励和终止标志。"),
            Param("name", T.STRING, "signal", "分项奖励名称"),
            Param("source", T.STRING, "env_reward", "可作奖励的环境字段完整路径"),
            Param("weight", T.FLOAT, 1.0, "变换后的乘数，负数表示惩罚"),
            Param("index", T.INT, -1, "标量填 -1，向量按 0 起算选列", min_value=-1),
            Param(
                "op", T.SELECT, "identity", "归一化后应用的变换",
                options=["identity", "tanh", "abs", "square", "relu"],
            ),
            Param("offset", T.FLOAT, 0.0, "归一化前减去的偏移"),
            Param("scale", T.FLOAT, 1.0, "归一化时除以的正数"),
            Param("subtract", T.STRING, "", "先扣减的数值或另一个字段路径，可留空"),
        ]

    def execute(self, inputs, params):
        from flowrl.reward_inputs import signal_term

        source = inputs.get("env")
        if (
            not isinstance(source, dict)
            or list(source) != ["env"]
            or not isinstance(source["env"], dict)
            or set(source["env"]) != {p.name for p in FlowRLEnv.define_params()}
        ):
            raise ValueError("FlowRLEnvData.env 请连接 FlowRLEnv.env")
        enabled = params.get("capture_env_data", False)
        if type(enabled) is not bool:
            raise ValueError("capture_env_data 必须是布尔值")
        # Keep every sibling consumer of the original configuration unchanged.
        if enabled:
            source = {"env": {**source["env"], "capture_env_data": True}}
        return {"env": source, "signal": signal_term(params)}


class FlowRLTarget(_Settings):
    NODE_NAME = "FlowRLTarget"
    port = "reference"
    DESCRIPTION = "外部目标。动作前锁定，供策略输入、奖励及指标使用。"
    DETAILS = (
        "CSV 按仿真时间读取，列为 time_s、target 或 target_x_m。"
        "UDP 只接收本机单环境流。显式图请从 RLInput.goal 分别连到需要目标的分支，"
        "改变奖励请到 FlowRLTracking。"
    )

    @classmethod
    def define_params(cls):
        return [
            field("source", "目标来源", choices=["constant", "csv", "udp"]),
            field("include_target", "仅旧版模式自动追加目标。显式图请连接 RLInput.goal"),
            field("target", "常量值", visible_when={"source": "constant"}),
            Param(
                "csv_path",
                T.DATA_FILE,
                "",
                "上传 CSV 或留空使用 examples/targets.csv",
                visible_when={"source": "csv"},
            ),
            field(
                "udp_port",
                "本机监听端口",
                min_value=1,
                max_value=65535,
                visible_when={"source": "udp"},
            ),
            field(
                "timeout",
                "超时即停（秒）",
                min_value=0.001,
                visible_when={"source": "udp"},
            ),
        ]

    def execute(self, inputs, params):
        result = super().execute(inputs, params)
        ref = result[self.port][self.port]
        if ref["source"] == "csv":
            from app.config import settings

            path = Path(ref["csv_path"] or example_csv()).expanduser()
            if path.name == str(path):
                path = settings.DATA_FILES_DIR / path.name
            ref["csv_path"] = str(path.resolve())
        else:
            ref["csv_path"] = ""
        return result


class FlowRLTracking(_Settings):
    NODE_NAME = "FlowRLTracking"
    port = "tracking"
    DESCRIPTION = "比较本步目标与动作后的观测，选择计分、奖励或辅助损失。"

    @classmethod
    def define_params(cls):
        return [
            field("index", "从 0 开始的观测分量下标", min_value=0),
            field(
                "reward_mode",
                "add 叠加 / replace 替换 / metric 只记录",
                choices=["add", "replace", "metric"],
            ),
            field(
                "weight",
                "跟踪奖励权重",
                min_value=0,
                visible_when={"reward_mode": ["add", "replace"]},
            ),
            field("scale", "误差归一化尺度，必须大于 0", min_value=1e-12),
            field("aux_weight", "辅助预测损失权重，0 关闭", min_value=0),
        ]


class FlowRLReward(BaseNode):
    NODE_NAME = "FlowRLReward"
    CATEGORY = "FlowRL"
    DESCRIPTION = "Reward 奖励分解 · 观测运算、结束标志和可选 Python 函数加权求和。"
    DETAILS = (
        "接到 FlowRLRun.reward_fn。在运行结果的样本与奖励中核对原始值、权重和加权值。"
        "附加奖励可接 FlowRLEnvData.signal 或填写 reward_terms 数组，两者选一。"
        "window 的 index 为 0 画面变化、1 亮度、2 秒、3 可选测量区亮度。"
        "delta 为动作后减动作前，square_error 为动作后与目标的平方误差。"
        "可选 formula 接 PythonScript 返回的函数，使用 ctx['next_observation'] 等张量，返回 [B,1] 浮点值。"
        "仅在你开启 reward_context 时，formula 才能额外读取公开的环境数值。声明式奖励项无需此权限。"
    )
    cacheable = False

    @classmethod
    def define_inputs(cls):
        return [
            Port("formula", D.ANY, "附加项，函数 ctx → [B,1]", optional=True),
            Port("signal", D.ANY, "来自 FlowRLEnvData 的单项奖励声明", optional=True),
        ]

    @classmethod
    def define_outputs(cls):
        return [Port("reward_fn", D.ANY, "加权奖励 → FlowRLRun.reward_fn")]

    @classmethod
    def define_params(cls):
        return [
            Param("base_weight", T.FLOAT, 1.0, "基础奖励权重（含跟踪设置）"),
            field("index", "观测列，从 0 开始。窗口测量区为 3", min_value=0),
            Param(
                "operation",
                T.SELECT,
                "next",
                "下一值、差、差的绝对值、目标平方误差",
                options=["next", "delta", "abs_delta", "square_error"],
            ),
            Param("feature_weight", T.FLOAT, 0.0, "观测运算权重"),
            Param("end_weight", T.FLOAT, 0.0, "结束项权重（不含时间截断）"),
            Param("custom_weight", T.FLOAT, 1.0, "formula 函数权重"),
            field("reward_context", "允许 formula 脚本读取扩展环境字段。默认关闭，开启时逐步采集公开数值。"),
            Param(
                "reward_terms", T.STRING, "[]",
                '最多 32 项，例如 [{"name":"gain","source":"env_reward","weight":0.5}]',
            ),
        ]

    def execute(self, inputs, params):
        from flowrl.reward_inputs import resolve_terms
        from flowrl.rewards import WeightedReward

        settings = values(type(self), params)
        settings["reward_terms"] = resolve_terms(settings["reward_terms"], inputs.get("signal"))
        return {"reward_fn": WeightedReward(**settings, formula=inputs.get("formula"))}


class FlowRLAuxLoss(BaseNode):
    NODE_NAME = "FlowRLAuxLoss"
    CATEGORY = "FlowRL"
    DESCRIPTION = (
        "辅助 Loss · 动作条件下预测下一特征，支持 Stop Gradient 和参数组选择。"
    )
    DETAILS = (
        "source 和 target 都接当前共享 CNN，分别计算动作前、动作后复位前的特征。"
        "predictor 接独立网络，输入为特征与动作拼接（离散动作用 one-hot），输出与特征同宽。"
        "criterion 接 Loss 的 MSELoss 等回归损失。加权后与 PPO 一起更新。"
        "关闭 learn_encoder 切断此项到 CNN 的两条路径，保留 PPO 自身的梯度。"
    )
    cacheable = False

    @classmethod
    def define_inputs(cls):
        return [
            Port("source", D.MODEL, "动作前特征，连接 FlowRLRun.encoder 使用的 CNN"),
            Port("target", D.MODEL, "复位前的下一特征，连接同一个 CNN"),
            Port("predictor", D.MODEL, "预测头 [特征宽度 + 动作数] → [特征宽度]"),
            Port("criterion", D.LOSS_FN, "Loss，选择 MSELoss 等回归准则"),
        ]

    @classmethod
    def define_outputs(cls):
        return [Port("auxiliary", D.ANY, "接入 FlowRLRun.auxiliary")]

    @classmethod
    def define_params(cls):
        return [
            Param("weight", T.FLOAT, 0.1, "辅助损失系数", min_value=1e-12),
            Param("stop_gradient", T.BOOL, True, "Stop Gradient · 对下一特征停止反传"),
            Param("learn_encoder", T.BOOL, True, "允许此损失训练共享编码器"),
            Param("learn_predictor", T.BOOL, True, "训练预测头，关闭时冻结该组参数"),
        ]

    def execute(self, inputs, params):
        from flowrl.models import FeaturePrediction

        modules = {p.name: inputs[p.name] for p in self.define_inputs()}
        return {"auxiliary": FeaturePrediction(**modules, **values(type(self), params))}


class FlowRLPPO(_Settings):
    NODE_NAME = "FlowRLPPO"
    port = "ppo"
    DESCRIPTION = "TorchRL PPO。选择网络、采样长度、更新方式和梯度控制。"
    DETAILS = (
        "一次 update 先收集每个环境连续 steps 步，再更新 epochs 遍。"
        "gru 在 Actor 输出网络之前插入 GRUCell，保留回合边界，按采样窗口反传。"
    )

    @classmethod
    def define_params(cls):
        return [
            field("model", "内置 Actor 特征处理", choices=["mlp", "gru"]),
            field("hidden", "默认网络和 GRU 隐层宽度", min_value=1),
            field("steps", "每个环境每批步数", min_value=1),
            field("updates", "收集与学习的轮数", min_value=1),
            field("epochs", "每批更新遍数", min_value=1),
            field("lr", "学习率", min_value=1e-12),
            field("gamma", "折扣系数", min_value=0, max_value=1, advanced=True),
            field("gae_lambda", "GAE 系数", min_value=0, max_value=1, advanced=True),
            field(
                "clip",
                "PPO 裁剪范围",
                min_value=1e-9,
                max_value=0.999999,
                advanced=True,
            ),
            field("entropy", "熵正则系数", min_value=0, advanced=True),
            field("value_coef", "价值损失权重", min_value=0, advanced=True),
            field("grad_clip", "梯度范数上限", min_value=1e-9, advanced=True),
            field("freeze_actor", "冻结 Actor", advanced=True),
            field("freeze_critic", "冻结 Critic", advanced=True),
            Param(
                "inspect_updates",
                T.BOOL,
                True,
                "逐批检查序列、梯度路径与参数变化（额外计算）",
                advanced=True,
            ),
        ]


def _environment_summary(catalog):
    """Bound the event payload independently of the on-disk catalog."""
    fields = (
        "name", "shape", "dtype", "unit", "frame", "source", "available",
        "reward_allowed", "finite_count", "nonfinite_count", "missing_count",
        "count", "min", "max", "mean",
    )
    variables = catalog["variables"]
    result = {
        "schema": catalog["schema"],
        "catalog": "environment.json",
        "data": "environment.bin",
        "variables": [],
    }
    budget = 32000
    for item in variables:
        row = {k: item[k] for k in fields if k in item}
        row["preview"] = item.get("preview", [])[:8]
        if "preview_valid" in item:
            row["preview_valid"] = item["preview_valid"][:8]
        budget -= len(json.dumps(row, ensure_ascii=False)) + 1
        if budget < 0:
            result.update(partial=True, variable_count=len(variables))
            break
        result["variables"].append(row)
    return result


def summarize(report):
    history = report.get("history", [])
    summary = {
        k: report.get(k)
        for k in (
            "run_dir",
            "canvas",
            "checkpoint",
            "mode",
            "hardware",
            "physics",
            "process_peak_cuda_mib",
            "control_dt",
            "source",
            "actor_inputs",
            "bindings",
            "trainable_groups",
            "process_peak_rss_mib",
            "critic_inputs",
            "image_channels",
            "distribution",
            "raw_actor_outputs",
            "restore",
            "engine",
            "restored_update",
            "trainable",
        )
    }
    if report.get("environment"):
        summary["environment"] = _environment_summary(report["environment"])
    summary["last_update"] = history[-1] if history else None
    summary["evaluation"] = report.get("evaluation")
    if (report.get("evaluation") or {}).get("last_frame"):
        frame = Path(report["run_dir"]) / "evaluation.png"
        summary["evaluation_image"] = base64.b64encode(frame.read_bytes()).decode(
            "ascii"
        )
    summary["transitions"] = report.get("transitions", [])[:16]
    if summary["physics"] and "resets" in summary["physics"]:
        summary["physics"] = {
            **summary["physics"],
            "resets": summary["physics"]["resets"][:16],
        }

    # The native output inspector caps strings at 65536 characters. Preserve
    # complete JSON records and leave the full trace in the run directory.
    def encode():
        return json.dumps(summary, ensure_ascii=False, separators=(",", ":"))

    if "environment" in summary and len(encode()) > 65000:
        catalog = summary["environment"]
        catalog.update(partial=True, variable_count=len(report["environment"]["variables"]))
        while catalog["variables"] and len(encode()) > 65000:
            catalog["variables"] = catalog["variables"][: len(catalog["variables"]) // 2]

    if summary.get("canvas"):
        summary["canvas"] = dict(summary["canvas"])
        # Retain records from every category in the inspector. The complete
        # execution file stays on disk for selecting a step or comparing runs.
        canvas = summary["canvas"]
        while len(encode()) > 65000:
            key = max(
                ("reads", "trace", "counts", "plan"),
                key=lambda k: (
                    len(json.dumps(canvas.get(k, [])))
                    if len(canvas.get(k, [])) > 1
                    else 0
                ),
            )
            rows = canvas.get(key, [])
            if len(rows) < 2:
                break
            canvas["partial"] = True
            canvas[key] = rows[::2]
        if len(encode()) > 65000 and summary["last_update"]:
            summary["last_update"] = dict(summary["last_update"])
            summary["last_update"]["steps"] = summary["last_update"].get("steps", [])[
                -1:
            ]
        if len(encode()) > 65000 and summary["last_update"]:
            canvas["partial"] = True
            steps = [dict(step) for step in summary["last_update"]["steps"]]
            summary["last_update"]["steps"] = steps
            for step in steps:
                while len(encode()) > 65000 and step.get("edge_gradients"):
                    step["edge_gradients"] = step["edge_gradients"][:len(step["edge_gradients"]) // 2]
                    step["edge_gradients_partial"] = True
        if len(encode()) > 65000:
            canvas["partial"] = True
            summary.pop("evaluation_image", None)
            summary["transitions"] = []
            if len(encode()) > 65000:
                summary["last_update"] = None
                for key in ("trace", "plan", "reads", "counts"):
                    canvas[key] = []
    result = {
        "summary": encode(),
        "sample": json.dumps(report.get("sample"), ensure_ascii=False, indent=2),
        "checkpoint": report.get("checkpoint") or "",
        # CodefyUI records an empty port as 'no value this run'. Omitting it
        # would make the inspector report an expired run for a fresh preview.
        "camera": None,
        "curves": None,
        "__log__": str(report.get("run_dir", "")),
    }
    if report.get("first_frame"):
        frame = Path(report["run_dir"]) / "first_frame.png"
        result["camera"] = base64.b64encode(frame.read_bytes()).decode("ascii")
    if history:
        # Keep persisted events bounded and retain the final update in the chart.
        rows = history[:: -max(1, (len(history) + 249) // 250)][::-1]
        result["curves"] = {
            "kind": "line",
            "title": "FlowRL · " + str(report.get("engine") or report.get("mode") or "训练"),
            "x_label": "update",
            "series": [
                {
                    "name": name,
                    "points": [
                        [r["update"], r[name]] for r in rows if r.get(name) is not None
                    ],
                }
                for name in (
                    "env_reward",
                    "tracking",
                    "reward",
                    "loss",
                    "custom_loss",
                    "aux_loss",
                )
                if any(r.get(name) is not None for r in rows)
            ],
        }
    return result


def selected_optimizer(parameters, kind, lr):
    """Delegate validation and defaults to CodefyUI after lazy module binding."""
    from torch.nn import ParameterList
    from app.nodes.training.optimizer_node import OptimizerNode

    return OptimizerNode().execute(
        {"model": ParameterList(parameters)}, {"type": kind, "lr": lr}
    )["optimizer"]


class FlowRLRun(BaseNode):
    NODE_NAME = "FlowRLRun"
    CATEGORY = "FlowRL"
    DESCRIPTION = "真实单步预览、PPO 训练或评估。只交换摘要和路径。"
    DETAILS = (
        "先 preview 检查样本。actor / critic 接 SequentialModel，空着会自动建网。"
        "reward_fn 在采样时替换最终奖励，loss_fn 在学习时附加可微标量。"
        "设备和随机种子在图设置里配置。"
    )
    cacheable = False
    align_inputs = False

    @classmethod
    def define_inputs(cls):
        return [
            Port("env", D.ANY, "FlowRLEnv 或 FlowRLEnvData 的配置"),
            Port("reference", D.ANY, "FlowRLTarget 的配置", optional=True),
            Port("tracking", D.ANY, "FlowRLTracking 的配置", optional=True),
            Port("ppo", D.ANY, "FlowRLPPO 的配置", optional=True),
            Port("actor", D.MODEL, "连续动作输出 2A，离散动作输出 A", optional=True),
            Port(
                "critic",
                D.MODEL,
                "输入 critic_features，输出一列状态价值",
                optional=True,
            ),
            Port(
                "encoder",
                D.MODEL,
                "图像 CNN 输入 [N,C,H,W]，输出 [N,F]。接 GRU 或直接并入策略。",
                optional=True,
            ),
            Port(
                "rollout",
                D.ANY,
                "显式采样图 RLSample.batch 或 RLReplay.batch",
                optional=True,
            ),
            Port(
                "optimize",
                D.ANY,
                "显式目标与顺序 RLOptimize.step，替代默认 PPO",
                optional=True,
            ),
            Port("reward_fn", D.ANY, "函数 ctx → [B,1]，覆盖最终奖励", optional=True),
            Port(
                "observation_fn",
                D.ANY,
                "Gym 图像 → 向量。PythonScript 返回函数 (当前帧, 前帧) → 一维数组。"
                "接入后替代默认 CNN，复位时两帧相同。需支持全零图像。",
                optional=True,
            ),
            Port("auxiliary", D.ANY, "FlowRLAuxLoss 特征预测", optional=True),
            Port(
                "loss_fn", D.ANY, "函数 ctx → 可微标量，额外加入总损失", optional=True
            ),
            Port(
                "load_from",
                D.STRING,
                "上游训练的检查点路径，要求相同模型结构",
                optional=True,
            ),
        ]

    @classmethod
    def define_outputs(cls):
        return [
            Port("sample", D.STRING, "一条实际采样记录 JSON"),
            Port("summary", D.STRING, "结果目录、末次更新和评估 JSON"),
            Port("checkpoint", D.STRING, "检查点路径，预览时为空"),
            Port(
                "camera",
                D.STRING,
                "环境 0 的第一帧图像",
                optional=True,
                media=MEDIA_IMAGE,
            ),
            Port("curves", D.ANY, "训练统计", optional=True, media=MEDIA_CHART),
        ]

    @classmethod
    def define_params(cls):
        return [
            Param(
                "mode",
                T.SELECT,
                "preview",
                "预览 / 训练 / 评估",
                options=["preview", "train", "eval"],
            ),
            field(
                "eval_steps",
                "评估步数",
                min_value=0,
                visible_when={"mode": ["train", "eval"]},
            ),
            field(
                "eval_one_episode",
                "评估至第一个回合结束，eval_steps 为上限，单环境",
                visible_when={"mode": ["train", "eval"]},
            ),
            field(
                "eval_score_goal",
                "单局原始环境奖励目标，0 关闭。达标后在本批结束时停止评估（最多 64 步）。",
                min_value=0,
                visible_when={"mode": ["train", "eval"]},
            ),
            field("checkpoint", "与当前网络匹配的检查点路径"),
            field("output", "输出根目录", advanced=True),
            Param(
                "engine",
                T.SELECT,
                "auto",
                "auto 按画布识别，explicit 必须接 rollout 和 optimize，legacy 为旧版 PPO",
                options=["auto", "explicit", "legacy"],
            ),
            Param(
                "audit",
                T.SELECT,
                "summary",
                "详细诊断 full 记录初值、批次与逐参数梯度。summary 为摘要，off 不采集。",
                options=["summary", "full", "off"],
            ),
            Param(
                "limit",
                T.INT,
                8,
                "最多记录前几次详细优化，超过后仅摘要",
                min_value=1,
                max_value=128,
                advanced=True,
            ),
            Param(
                "restore_mode",
                T.SELECT,
                "strict",
                "严格续训或评估。迁移请先预览差异，再选择 transfer 仅使用匹配权重。",
                options=["strict", "transfer_preview", "transfer"],
                advanced=True,
            ),
            Param(
                "compare_policy",
                T.BOOL,
                False,
                "只读对比旧样本的概率与损失。允许策略变化，不反传、不更新、不保存训练检查点",
                advanced=True,
            ),
            Param(
                "forward_only",
                T.BOOL,
                False,
                "固定批仅计算前向，不反传或写入参数",
                advanced=True,
            ),
            Param(
                "fixed_batch",
                T.STRING,
                "",
                "显式图训练复用 batch.pt 和相邻 initial.pt，不走环境步骤",
                advanced=True,
            ),
            Param(
                "backward_only", T.BOOL, False, "仅反向检查，需要固定批", advanced=True
            ),
            Param(
                "trace_graph",
                T.BOOL,
                True,
                "记录显式图分项梯度和实测张量",
                advanced=True,
            ),
        ]

    def execute(self, inputs, params, progress_callback=None, *, context=None):
        opts = values(type(self), params)
        mode = opts.pop("mode")
        fixed = opts.pop("fixed_batch")
        backward = opts.pop("backward_only")
        inspect = opts.pop("trace_graph")
        engine = opts.pop("engine")
        diagnostics = {
            k: opts.pop(k) for k in ("audit", "limit", "restore_mode", "compare_policy")
        }
        diagnostics["forward"] = opts.pop("forward_only")
        if inputs.get("load_from") is not None:
            if fixed:
                raise ValueError("固定批已配套 initial.pt，请断开 load_from")
            if not inputs["load_from"]:
                raise ValueError("load_from 路径为空，预览不产生检查点。")
            if opts["checkpoint"] and opts["checkpoint"] != inputs["load_from"]:
                raise ValueError("load_from 与 checkpoint 同时指定了不同的文件。")
            opts["checkpoint"] = inputs["load_from"]
        for cls in (FlowRLEnv, FlowRLTarget, FlowRLTracking, FlowRLPPO):
            v = inputs.get(cls.port)
            if v is None and cls is not FlowRLEnv:
                continue
            if (
                not isinstance(v, dict)
                or list(v) != [cls.port]
                or not isinstance(v[cls.port], dict)
            ):
                raise ValueError(
                    f"FlowRLRun.{cls.port} 请连接 {cls.NODE_NAME}.{cls.port}"
                )
            expected = {p.name for p in cls.define_params()}
            if cls is FlowRLEnv and "capture_env_data" in v[cls.port]:
                expected.add("capture_env_data")
            if expected != set(v[cls.port]):
                raise ValueError(
                    f"FlowRLRun.{cls.port} 配置项有误，请检查 {cls.NODE_NAME}"
                )
            opts.update(v[cls.port])
        if (
            opts["shared_visual"] or inputs.get("observation_fn") is not None
        ) and inputs.get("reference") is None:
            opts["include_target"] = False
        # CodefyUI can substitute CPU or the current GPU before a node is called.
        # Check that the editor selected the card requested at launch.
        import torch

        requested = os.environ.get("FLOWRL_DEVICE")
        active = str(getattr(context, "device", "cpu"))
        if requested:

            def canonical(device):
                if device == "cuda" and torch.cuda.is_available():
                    return torch.device("cuda", torch.cuda.current_device())
                return torch.device(device)

            if canonical(requested) != canonical(active):
                raise RuntimeError(
                    f"FlowRL 要求 {requested}，画布实际选择 {active}，已阻止设备替换。"
                    "请在编辑器选择相同设备，或重启时设置 FLOWRL_DEVICE。"
                )
        from flowrl.rewards import WeightedReward

        reward = inputs.get("reward_fn")
        if isinstance(reward, WeightedReward):
            opts["reward_terms"] = [dict(term) for term in reward.reward_terms]
            opts["reward_context"] = reward.reward_context
        seed = getattr(context, "seed", None)
        cfg = Config(
            device=str(getattr(context, "device", "cpu")),
            seed=Config.seed if seed is None else seed,
            **opts,
        )
        cfg.validate(offline=bool(fixed))
        callbacks = {k: inputs.get(k) for k in ("reward_fn", "loss_fn")}
        if inputs.get("observation_fn") is not None:
            if cfg.backend != "gym":
                raise ValueError("observation_fn 仅适用于 Gym 图像环境")
            callbacks["observation_fn"] = inputs["observation_fn"]
        for key, fn in callbacks.items():
            if fn is not None and not callable(fn):
                raise ValueError(
                    f"{key} 应接收函数。PythonScript 的 run 须返回函数本身。"
                )
        modules = dict(
            actor_net=inputs.get("actor"),
            critic_net=inputs.get("critic"),
            encoder_net=inputs.get("encoder"),
            **callbacks,
        )
        if inputs.get("auxiliary") is not None:
            if cfg.backend == "isaac":
                raise ValueError("Isaac 跨进程接口暂不支持 FlowRLAuxLoss")
            modules["prediction"] = inputs["auxiliary"]
        explicit = (
            inputs.get("rollout") is not None or inputs.get("optimize") is not None
        )
        if engine == "legacy" and explicit:
            raise ValueError("legacy 不能混接 rollout / optimize，请选择 explicit")
        explicit = (
            explicit
            or engine == "explicit"
            or (engine == "auto" and getattr(context, "flowrl_explicit", False))
        )
        if explicit:
            missing = [
                "FlowRLRun." + k
                for k in ("rollout", "optimize")
                if inputs.get(k) is None
            ]
            if missing:
                raise ValueError("显式画布缺线，请重新连接 " + " 和 ".join(missing))
            from flowrl.canvas import Graph

            for key in ("actor", "critic", "encoder", "ppo", "auxiliary", "loss_fn"):
                if inputs.get(key) is not None:
                    raise ValueError(
                        f"显式图请移除旧 {key} 连线，使用 RLSample 和 RLOptimize"
                    )
            modules["graph"] = Graph(
                inputs.get("rollout"),
                inputs.get("optimize"),
                fixed,
                backward,
                inspect,
                optimizer_factory=selected_optimizer,
                **diagnostics,
            )
        elif (
            fixed
            or backward
            or diagnostics["forward"]
            or diagnostics["compare_policy"]
            or diagnostics["restore_mode"] != "strict"
        ):
            raise ValueError("固定批需要显式 rollout / optimize")
        activity = (
            "只读对比" if diagnostics["compare_policy"] else
            "仅前向" if diagnostics["forward"] else
            "仅反向检查" if backward else
            "固定批更新" if fixed else "采集与更新"
        )
        stop = stop_checker(context)
        last = 0
        completed = 0

        def progress(row):
            nonlocal last, completed
            if progress_callback and row.get("environment"):
                progress_callback({
                    "event": "flowrl_environment",
                    "environment": _environment_summary(row["environment"]),
                })
            if "eval_step" in row and progress_callback:
                progress_callback(
                    {
                        "text": f"评估 {row['eval_step']}/{cfg.eval_steps} · 原始得分 {row['score']:g}"
                    }
                )
            if "update" not in row:
                return
            last = int(row["update"])
            completed += 1
            if context is not None:
                for k in ("reward", "grad_norm", "ratio_error"):
                    if row.get(k) is not None:
                        context.log_metric(k, row[k], last)
            if progress_callback:
                if row.get("loss") is None:
                    synced = any("target" in step for step in row.get("steps", []))
                    note = "仅同步目标网络" if synced else "按调度跳过优化"
                    progress_callback({"text": f"第 {last} 批 · {note}"})
                    return
                progress_callback(
                    {
                        "event": "epoch",
                        "epoch": completed,
                        "total_epochs": modules["graph"].sample.params["updates"]
                        if explicit
                        else cfg.updates,
                        "loss": row.get("loss"),
                        "text": f"{activity} {completed}/{modules['graph'].sample.params['updates']}"
                        if explicit
                        else f"PPO {completed}/{cfg.updates}",
                    }
                )

        try:
            if cfg.backend == "isaac" and not fixed:
                from codefy.isaac_job import launch

                report = launch(cfg, mode, progress, stop, **modules)
            else:
                from flowrl import run

                report = run(
                    cfg, mode=mode, **modules, progress=progress, cancelled=stop
                )
        except InterruptedError:
            if not stop():
                raise
            return interrupted_result(epoch=last, phase="rollout")
        # Studies rank one node/metric series by its last point. Keep evaluation
        # separate from training and omit unobserved returns (no complete episode).
        if context is not None:
            evaluation = report.get("evaluation") or {}
            for key in (
                "frames", "episodes", "mean_return", "env_reward", "reward",
                "mae", "tracking", "terminated", "truncated",
            ):
                value = evaluation.get(key)
                if type(value) in (int, float) and math.isfinite(value):
                    context.log_metric("eval_" + key, value, last)
        snapshot = getattr(context, "flowrl_snapshot", None)
        if snapshot:
            (Path(report["run_dir"]) / "graph.json").write_text(
                snapshot + "\n", encoding="utf-8"
            )
        return summarize(report)
