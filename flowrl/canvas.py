"""Port expressions built by CodefyUI, evaluated inside one sampler or update."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from itertools import combinations
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value.functional import generalized_advantage_estimate

from .models import encoder_input
from .memory import Memory
from . import checkpoint
from .preflight import unavailable


@dataclass(eq=False, repr=False)
class Op:
    id: str
    kind: str
    inputs: dict
    params: dict

    def __getitem__(self, port):
        return Ref(self, port)


@dataclass(frozen=True, repr=False)
class Ref:
    node: Op
    port: str

    def __repr__(self):
        return self.node.id + "." + self.port


def require(ref, *kinds):
    if not isinstance(ref, Ref) or (kinds and ref.node.kind not in kinds):
        raise ValueError("请连接 " + " / ".join(kinds or ["RL 计算端口"]))
    return ref.node


def model_ref(ref, *, owner=False):
    op = require(ref, "RLNetwork", "RLLayer", "RLTarget", "RLGRU", "RLLSTM")
    if ref.port != "model":
        raise ValueError(f"{ref} 请选择 model 端口")
    if op.kind in ("RLGRU", "RLLSTM"):
        if not owner:
            raise ValueError(
                f"{ref} 含状态，不能用 RLCall。请接同类记忆的 share 或优化器 parameters"
            )
        if "share" in op.inputs:
            return model_ref(op.inputs["share"], owner=True)
    return op


class Graph:
    """One read-only projection of the connected subgraph. No stored second graph."""

    def __init__(
        self,
        root,
        end,
        fixed="",
        backward=False,
        inspect=True,
        *,
        optimizer_factory=None,
        compare_policy=False,
        audit=None,
        forward=False,
        restore_mode="strict",
        limit=8,
    ):
        self.optimizer_factory = optimizer_factory
        if compare_policy and not fixed:
            raise ValueError("对比策略仅用于固定批，请关闭 compare_policy")
        if compare_policy and backward:
            raise ValueError("仅对比不计算梯度，请关闭 compare_policy 或 backward_only")
        self.compare_policy = compare_policy
        forward = forward or compare_policy
        self.intent = (
            "compare" if compare_policy else "forward" if forward else
            "backward" if backward else "sandbox" if fixed else "train"
        )
        self.audit = (audit or "full") if inspect else "off"
        if self.audit not in ("full", "summary", "off") or not 1 <= limit <= 128:
            raise ValueError("audit 请选择 full / summary / off，limit 为 1 到 128")
        self.limit, self.forward, self.restore_mode = limit, forward, restore_mode
        if forward and (not fixed or backward):
            raise ValueError("forward_only 需要固定批，不能同时启用 backward_only")
        if not root:
            raise ValueError("FlowRLRun.rollout 缺少 RLSample.batch 或 RLReplay.batch")
        if not end:
            raise ValueError(
                "FlowRLRun.optimize 需要 RLOptimize.step，不能猜测训练目标"
            )
        self.root, self.end, self.fixed, self.backward, self.inspect = (
            root,
            end,
            fixed,
            backward,
            inspect,
        )
        self.replay = None
        sample = require(root, "RLSample", "RLReplay")
        if sample.kind == "RLReplay":
            self.replay = sample
            sample = require(sample.inputs["batch"], "RLSample")
            p = self.replay.params
            length = p.get("sequence", 1)
            if any(type(v) is not int or v < 1 for v in (length, p.get("capacity"), p.get("size"))):
                raise ValueError("RLReplay 的 sequence、capacity 和 size 需为正整数")
            if length > min(p["capacity"], sample.params.get("steps", length)):
                raise ValueError("RLReplay.sequence 不能超过容量或每个环境的采样步数")
        self.sample = sample
        self.precision = sample.params.get("precision", "fp32")
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("RLSample.precision 请选择 fp32 / bf16")
        if sample.params.get("padding", "reject") not in ("reject", "right"):
            raise ValueError("RLSample.padding 请选择 reject 或 right")
        self.steps = []
        while end:
            op = require(end, "RLOptimize", "RLSoftUpdate")
            if op in self.steps:
                raise ValueError("优化器顺序存在环")
            if op.kind == "RLOptimize" and not op.inputs.get("loss"):
                raise ValueError(f"{op.id}.loss 缺少标量目标")
            for key, default in (("every", 1), ("start_at", 1), ("minibatch_envs", 0), ("repeats", 1)):
                value = op.params.get(key, default)
                if type(value) is not int or value < default:
                    raise ValueError(f"{op.id}.{key} 应为不小于 {default} 的整数")
            self.steps.insert(0, op)
            end = op.inputs.get("previous")
        self.nodes = {}
        self.online = set()
        self.states = {}
        visiting = set()
        weights_only = set()

        def visit(ref, online):
            op = require(ref)
            # RLCall supplies its own x. Reading RLLayer.model registers the
            # weights, but does not evaluate that layer's out expression.
            model = op.kind == "RLLayer" and ref.port == "model"
            if op in visiting:
                raise ValueError(f"{ref} 瞬时环，请使用记忆端口")
            if online and unavailable(op.kind, ref.port):
                raise ValueError(f"{ref} 决策时不可见，禁止使用未来信息")
            if op.kind == "RLSample" and op is not sample:
                raise ValueError("只允许一个采样来源")
            if op.id in self.nodes:
                if self.nodes[op.id] is not op:
                    raise ValueError("节点实例 ID 冲突 " + op.id)
                if model or op not in weights_only:
                    return
                # A later data use still needs a full visit in its own phase.
                weights_only.remove(op)
            if online:
                self.online.add(op)
            if model:
                weights_only.add(op)
                self.nodes[op.id] = op
                return
            visiting.add(op)
            for key, v in op.inputs.items():
                if isinstance(v, Ref):
                    visit(v, online)
                elif key not in ("fn", "cell", "network"):
                    raise ValueError(f"{op.id}.{key} 需要 RL 端口")
            visiting.remove(op)
            self.nodes[op.id] = op

        visit(sample["batch"], True)
        self.online_weights_only = weights_only.copy()

        def goal_input(head):
            # Sharing parameters does not execute the owner's input expression.
            # Follow each data port separately, even for shared graph ancestors.
            pending = [sample.inputs[head]] if head in sample.inputs else []
            seen = set()
            uses_goal = False
            while pending:
                ref = pending.pop()
                if ref in seen:
                    continue
                seen.add(ref)
                node = require(ref)
                if node.kind == "RLInput":
                    if unavailable(node.kind, ref.port, head) == "privileged":
                        raise ValueError(f"不可读取 {ref}，Actor 请使用 vector，critic 仅供价值头")
                    uses_goal |= ref.port == "goal"
                pending.extend(value for value in node.inputs.values()
                               if isinstance(value, Ref) and value.port != "model")
            return uses_goal

        self.actor_goal = goal_input("actor")
        self.critic_goal = goal_input("critic")
        if self.replay:
            visit(root, False)
        visit(self.end, False)
        # Old action probabilities and optimizer inputs must refer to the
        # same policy. Auxiliary-only modules may still opt into train mode.
        if any(n.kind in ("RLClip", "RLProbability") for n in self.nodes.values()):
            for node in self.online:
                if node.kind == "RLNetwork" and node.params.get("train_on_update") and not node.params.get("freeze"):
                    raise ValueError(
                        f"{node.id} 在线 PPO 请关闭 train_on_update，采样和学习必须使用相同模式。"
                        "训练态网络可单独用于辅助损失。"
                    )
        self.width = 0
        bindings = set()
        for op in self.nodes.values():
            if op.kind == "RLLoop":
                from .loops import validate_loop

                validate_loop(op)
            if op.kind in ("RLGRU", "RLLSTM", "RLDelay"):
                if op.kind == "RLLSTM" and (
                    isinstance(op.inputs.get("cell"), Ref) != ("cell_c" in op.inputs)
                ):
                    raise ValueError(f"{op.id} 门子图须同时连接 cell 和 cell_c，脚本只接 cell")
                if op.kind == "RLDelay" and "cell" in op.inputs and not callable(op.inputs["cell"]):
                    raise ValueError(f"{op.id}.cell 需要无参数函数 fn(x_t,h_in)")
                if op not in self.online:
                    raise ValueError("记忆需在采集时实际运行，才能保存初态")
                if self.replay and self.replay.params.get("sequence", 1) < 2:
                    raise ValueError("记忆需要连续策略序列，请将 RLReplay.sequence 设为至少 2")
                for key in ["h", "c"] if op.kind == "RLLSTM" else ["h"]:
                    size = op.params["hidden"] * op.params.get("layers", 1)
                    self.states[op, key] = slice(self.width, self.width + size)
                    self.width += size
                    state = op.inputs.get(key + "_in")
                    if state:
                        require(state, "RLState")
                        if state in bindings:
                            raise ValueError(f"{state} 同一状态禁止多写")
                        bindings.add(state)
            if op.kind in ("RLClip", "RLGAE", "RLProbability"):
                if self.replay:
                    raise ValueError("回放批不能作为 on-policy 连续轨迹")
                require(op.inputs.get("batch"), "RLSample")
                if "critic" not in sample.inputs:
                    raise ValueError("请连接 RLSample.critic")
            if op.kind == "RLOptimize" and (
                op.params.get("repeats", 1) < 1
                or op.params.get("lr", 0.001) <= 0
                or op.params.get("clip", 1) <= 0
            ):
                raise ValueError(f"{op.id} repeats、lr、clip 须为正")
        if not any(n.kind == "RLOptimize" for n in self.steps):
            raise ValueError("请先连接 RLOptimize.step 到 previous")
        if backward and not fixed:
            raise ValueError("仅反向检查需要 fixed_batch 文件")
        self.plan = [
            dict(
                id=n.id,
                op=n.kind,
                params=n.params,
                inputs={
                    k: repr(v) if isinstance(v, Ref) else type(v).__name__
                    for k, v in n.inputs.items() if n not in weights_only
                },
            )
            for n in self.nodes.values()
        ]


def norm(ts):
    values = [t.detach().float().norm() for t in ts if t is not None]
    return torch.stack(values).norm().item() if values else None


def elapsed_discount(td, gamma):
    """A transition of duration dt obeys gamma ** (dt / reference_dt)."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma 和 lam 需在 [0,1]")
    if "elapsed_ratio" not in td:
        if "discount" in td or "trace_lambda" in td:
            raise ValueError("缺少原始时间比 elapsed_ratio，无法重算折扣，请重新采集")
        return gamma
    ratio = td["elapsed_ratio"]
    if ratio.shape != (*td.batch_size, 1):
        raise ValueError("elapsed_ratio 应为每个样本一个时间比")
    if "_flowrl_valid" in td:
        ratio = ratio.masked_fill(~td["_flowrl_valid"].unsqueeze(-1), 1)
    if not (torch.isfinite(ratio) & (ratio > 0)).all():
        raise ValueError("实际时间与参考间隔的比值必须有限且为正")
    return gamma**ratio


def rsample_and_log_prob(dist):
    # TanhNormal must score the pre-tanh draw. Inverting a rounded, saturated
    # action changes both the entropy and its gradient. Plain torch distributions
    # may only expose the separate methods.
    if hasattr(dist, "rsample_and_log_prob"):
        return dist.rsample_and_log_prob()
    action = dist.rsample()
    return action, dist.log_prob(action)


def gae(td, p):
    gamma = elapsed_discount(td, p.get("gamma", 0.99))
    lam = elapsed_discount(td, p.get("lam", 0.95))
    valid = td.get("_flowrl_valid", None)
    done = td["next", "done"]
    if valid is not None:
        # End the trace, but still bootstrap the last valid transition.
        done = done.clone()
        done[:, :-1] |= ~valid[:, 1:, None]
    return generalized_advantage_estimate(
        gamma,
        lam,
        td["state_value"],
        td["next", "state_value"],
        td["next", "reward"],
        done,
        terminated=td["next", "terminated"],
        time_dim=1,
    )


class Split(nn.Module):
    def forward(self, raw):
        loc, s = raw.chunk(2, -1)
        return loc, F.softplus(s) + 1e-4


class PortError(ValueError):
    """Keep the failing port first for editor navigation, then its consumers."""


class _PureDiagnostics(torch.overrides.TorchFunctionMode):
    """Catch hooks even on intermediates a user script never returns."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.Tensor.register_hook, torch.Tensor.register_post_accumulate_grad_hook):
            raise ValueError("分项诊断会重复触发张量 hook，请关闭 hook 或使用 summary")
        return func(*args, **(kwargs or {}))


class _EdgeViews(list):
    """One retention budget shared by the outer update and all gate frames."""

    max_count = 512
    max_bytes = 64 * 1024 * 1024

    def __init__(self):
        super().__init__()
        self.bytes = self.dropped = 0

    def capture(self, ref, consumer, key, value, meta):
        # Charge both the logical value and its retained gradient, even if the
        # input is shared. Never allocate a new autograd view past the budget.
        size = value.numel() * value.element_size() * (2 if value.requires_grad else 1)
        if len(self) >= self.max_count or self.bytes + size > self.max_bytes:
            self.dropped += 1
            return value
        self.bytes += size
        if value.requires_grad:
            # Isolate fan-out instead of attributing the sum to every edge.
            value = value.view_as(value)
            value.retain_grad()
        self.append((str(ref), f"{consumer.id}.{key}", value, meta))
        return value


class Frame:
    """A fresh memo per phase. The same port cannot resample on fan-out."""

    def __init__(self, learner, td, phase):
        self.learner = learner
        self.td = td
        self.phase = phase
        self.cache = {}
        # A shared output may be consumed long after it was computed. Keep its
        # call number with the cached value, not the latest global counter.
        self.call_ids = {}
        self.time = self.layer = None
        self.edge_views = None
        self.state = {}
        self.dist_cache = None
        self.ratio_error = None
        self.parts = {}
        self.components = []
        self.actions = []
        self.gates = None
        self.loop_fields = None

    def gate_formula(self, ref, cell_c=None, *, owner=None):
        index = 0

        def apply(a, b, h, c=None):
            nonlocal index
            # Each layer and time index gets its own output cache.
            frame = Frame(self.learner, self.td, self.phase)
            frame.edge_views = self.edge_views
            if owner is not None:
                frame.time, frame.layer = divmod(index, owner.params.get("layers", 1))
                if self.td.ndim == 1:
                    frame.time = self.learner.calls[self.phase, owner.id]
                index += 1
            if c is not None:
                frame.gates = dict(
                    zip(
                        ("xi", "xf", "xg", "xo", "hi", "hf", "hg", "ho", "prev", "prev_c"),
                        (*a.chunk(4, -1), *b.chunk(4, -1), h, c),
                        strict=True,
                    )
                )
                return frame.get(ref, owner, "cell"), frame.get(cell_c, owner, "cell_c")
            frame.gates = dict(
                zip(
                    ("ir", "iz", "inn", "hr", "hz", "hn", "prev"),
                    (*a.chunk(3, -1), *b.chunk(3, -1), h),
                )
            )
            return frame.get(ref, owner, "cell")

        return apply

    def get(self, ref, consumer=None, key=None):
        node = require(ref)
        if node not in self.cache:
            try:
                graph = getattr(self.learner, "graph", None)
                user_code = node.kind in ("RLFunction", "RLCall", "RLImagine") or (
                    node.kind in ("RLGRU", "RLLSTM", "RLDelay") and "cell" in node.inputs
                )
                guard = (user_code and getattr(graph, "audit", None) == "full"
                         and not getattr(graph, "forward", False)
                         and (self.edge_views is not None or self.phase == "shape"))
                with _PureDiagnostics() if guard else nullcontext():
                    outputs = self.compute(node)
                self.call_ids[node] = self.learner.record(
                    node, outputs, self.phase, self.td if self.gates is None else None,
                    **({"time": self.time, "layer": self.layer} if self.time is not None else {}),
                )
                self.cache[node] = outputs
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                RuntimeError,
                FloatingPointError,
            ) as e:
                if isinstance(e, PortError):
                    raise PortError(f"{e} → {node.kind} {ref}") from e
                raise PortError(
                    f"{node.kind} {ref} 计算失败，检查来源和形状。{e}"
                ) from e
        if ref.port not in self.cache[node]:
            raise ValueError(f"{ref} 无此输出，请检查输入或返回端口")
        if consumer is not None and hasattr(self.learner, "read_port"):
            self.call_ids[consumer] = self.learner.read_port(
                ref, consumer, key, self.phase, self.call_ids[node],
                self.call_ids.get(consumer),
            )
        result = self.cache[node][ref.port]
        if self.edge_views is not None and consumer is not None and torch.is_tensor(result):
            meta = dict(call=self.call_ids.get(consumer), source_call=self.call_ids[node])
            if self.time is not None:
                meta.update(time=self.time, layer=self.layer)
            return self.edge_views.capture(ref, consumer, key, result, meta)
        return result

    def policy(self):
        if self.dist_cache is None:
            raw = self.get(
                self.learner.graph.sample.inputs["actor"],
                self.learner.graph.sample,
                "actor",
            )
            self.dist_cache = self.learner.distribution(
                raw, sampling=self.phase in ("collect", "evaluate")
            )
        return self.dist_cache

    def value(self):
        ref = self.learner.graph.sample.inputs.get("critic")
        v = (
            self.get(ref, self.learner.graph.sample, "critic")
            if ref
            else torch.zeros_like(self.td["goal"])
        )
        if v.shape != self.td["goal"].shape:
            raise ValueError(f"{ref} 价值必须是单列，收到 {v.shape}")
        return v

    def probe_rng(self):
        # Distribution samples used only to check shapes (including Monte
        # Carlo entropy inside ClipPPOLoss) must not advance the sampler.
        # Keep lazy parameter initialization outside this context.
        if self.phase != "shape":
            return nullcontext()
        device = self.td["observation"].device
        return torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])

    def measure_ratio(self, dist):
        # Inspect the exact policy inputs in the differentiable loss frame.
        # A second eval() pass cannot establish what the optimizer actually saw.
        if self.phase != "learn":
            return
        with torch.no_grad():
            td = self.td
            err = dist.log_prob(td["action"]) - td["action_log_prob"]
            if "_flowrl_valid" in td:
                err = err[td["_flowrl_valid"]]
            gap = err.expm1().abs().amax()
            if not torch.isfinite(gap):
                raise ValueError("训练前向的动作概率比非有限")
            self.ratio_error = max(self.ratio_error or 0.0, gap.item())
            learner = self.learner
            if (not learner.graph.compare_policy
                    and learner.version == getattr(learner, "rollout_version", None)
                    and self.ratio_error > 2e-3):
                raise ValueError(f"真实损失输入的旧动作概率比偏差 {self.ratio_error}，已阻止更新。请检查随机层或跨环境运算")

    def compute(self, n):
        learner, td = self.learner, self.td
        p, i, k = n.params, n.inputs, n.kind
        if self.gates is not None and k not in (
            "RLGRUFields",
            "RLLSTMFields",
            "RLMath",
            "RLDetach",
            "RLFunction",
        ):
            raise ValueError(
                "cell 内请使用同类门字段、RLMath、RLFunction、RLDetach"
            )
        if k in ("RLGRUFields", "RLLSTMFields"):
            if self.gates is None or ("prev_c" in self.gates) != (k == "RLLSTMFields"):
                raise ValueError(f"{k} 门投影只能在 {k.removesuffix('Fields')}.cell 内使用")
            return self.gates

        def get(key):
            return self.get(i[key], n, key)

        if k == "RLPendulum":
            from .pendulum import Dynamics

            state, action = get("state"), get("action")
            if not hasattr(learner, "pendulum"):
                learner.pendulum = Dynamics(state.device)
            nxt, reward = learner.pendulum(state, action)
            return dict(next_state=nxt, reward=reward)
        if k == "RLLoop":
            from .loops import unroll

            return unroll(self, n)
        if k == "RLLoopFields":
            if self.loop_fields is None:
                raise ValueError("RLLoopFields 只能用于 RLLoop 的循环体")
            return self.loop_fields
        if k == "RLInput":
            out = dict(
                vector=td["observation"],
                critic=td["critic_features"],
                goal=td["goal"],
                reset=td["is_init"],
            )
            if "pixels" in td:
                out["pixels"] = encoder_input(td["pixels"])
            if "next" in td:
                a = td["action"]
                out.update(
                    action=a.unsqueeze(-1).float() if learner.discrete else a,
                    next=td["next", "observation"],
                    reward=td["next", "reward"],
                    terminated=td["next", "terminated"],
                    done=td["next", "done"],
                )
                if ("next", "pixels") in td.keys(True):
                    out["next_pixels"] = encoder_input(td["next", "pixels"])
            return out
        if k in ("RLLayer", "RLCall"):
            x = get("x")
            owner = n if k == "RLLayer" else model_ref(i["model"])
            source = f"{i['x']} → {n.id}.x {list(x.shape)}"
            b = td.ndim
            if x.shape[:b] != td.batch_size or x.ndim <= b:
                raise ValueError(
                    f"{source} 缺少批次 {list(td.batch_size)} 后的特征轴，请检查上游 Reshape"
                )
            if owner.kind == "RLLayer":
                kind = owner.params.get("kind", "dense")
                if kind == "cnn" and x.ndim != b + 3:
                    raise ValueError(
                        f"{source} CNN 需要 [C,H,W] 特征，请检查图像来源和 Permute"
                    )
                if kind in ("actor", "critic") and x.ndim != b + 1:
                    raise ValueError(
                        f"{source} {kind} 需要 [F] 特征，请先池化或 Flatten"
                    )
            model = learner.model(owner, x)
            learner.widths[n] = (
                x.size(-1) if x.ndim == td.ndim + 1 else list(x.shape[td.ndim :])
            )
            learn_mode = (owner.kind == "RLNetwork" and owner.params.get("train_on_update")
                          and not owner.params.get("freeze") and self.phase == "learn"
                          and not learner.graph.forward and not learner.graph.backward
                          and any(p.requires_grad for p in model.parameters()))
            try:
                if learn_mode:
                    model.train()
                try:
                    # eval() does not imply sample independence. BatchNorm
                    # without running stats and custom modules may mix examples.
                    if owner.kind == "RLNetwork" and b == 2 and n in learner.graph.online:
                        # Keep the policy causal. BatchNorm sees B, never B*T.
                        y = torch.stack([model(step.clone()) for step in x.unbind(1)], 1)
                        if y.shape[:2] != td.batch_size:
                            raise ValueError("在线模型必须保留批次和时间轴")
                        y = y.flatten(0, 1)
                    else:
                        # Only autocast built-in feature projections. Restore
                        # FP32 before recurrent state, distributions and losses.
                        xflat = x.flatten(0, b - 1).clone()
                        if (owner.kind == "RLLayer" and kind in ("cnn", "dense", "linear")
                                and getattr(learner, "use_bf16", False)):
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                y = model(xflat).float()
                        else:
                            y = model(xflat)
                finally:
                    if learn_mode:
                        model.eval()
            except (RuntimeError, ValueError) as error:
                raise ValueError(
                    f"{source} 请检查 {owner.id} 输入宽度、通道和 Flatten。{error}"
                ) from error
            if not torch.is_tensor(y) or y.ndim < 2 or y.shape[0] != td.numel():
                raise ValueError(
                    f"{source} 模型输出应为 [N,*特征]，N={td.numel()}，请检查 Reshape"
                )
            return dict(out=y.reshape(*td.batch_size, *y.shape[1:]))
        if k == "RLCrop":
            x = get("x")
            if x.ndim < td.ndim + 2 or x.shape[: td.ndim] != td.batch_size:
                raise ValueError(
                    f"裁剪需要批次 {list(td.batch_size)} 后至少两个空间轴，收到 {list(x.shape)}，请改接 pixels 或特征图"
                )
            a, b = p["top"], p["left"]
            c = a + p["height"] if p["height"] else x.size(-2)
            d = b + p["width"] if p["width"] else x.size(-1)
            if not (0 <= a < c <= x.size(-2) and 0 <= b < d <= x.size(-1)):
                raise ValueError("裁剪超出画面 " + str(x.shape))
            return dict(out=x[..., a:c, b:d])
        if k == "RLJoin":
            a, other = get("a"), get("b")
            dim = td.ndim if p.get("axis") == "channel" else a.ndim - 1
            if (
                a.ndim <= td.ndim
                or a.ndim != other.ndim
                or a.shape[: td.ndim] != td.batch_size
                or a.shape[:dim] + a.shape[dim + 1 :]
                != other.shape[:dim] + other.shape[dim + 1 :]
                or a.dtype != other.dtype
                or a.device != other.device
            ):
                raise ValueError(
                    f"{i['a']} → {n.id}.a {list(a.shape)} {a.dtype}，"
                    f"{i['b']} → {n.id}.b {list(other.shape)} {other.dtype}。"
                    f"除拼接轴 {dim} 外需同形状、类型、设备，请调整 axis、裁剪或 Flatten"
                )
            return dict(out=torch.cat([a, other], dim))
        if k == "RLDetach":
            x = get("x")
            return dict(
                out=x.detach()
                if p.get("mode", "detach") == "detach"
                else x.detach() + p["factor"] * (x - x.detach())
            )
        if k == "RLFunction":
            fn = i["fn"]
            if not callable(fn):
                raise ValueError("请在 PythonScript 返回局部函数 fn(a[, b]) 并连接 fn")
            tensors = [get(key).clone() for key in ("a", "b") if key in i]
            try:
                online = n in getattr(getattr(learner, "graph", None), "online", ())
                if online and self.gates is None and td.ndim == 2:
                    # Match collection's [B,*features] contract. In particular,
                    # even a user-defined mean must not see future time steps.
                    columns = []
                    for step in range(td.shape[1]):
                        value = fn(*(x[:, step] for x in tensors))
                        parts = value if isinstance(value, (tuple, list)) else (value,)
                        if (len(parts) not in (1, 2) or (columns and len(parts) != len(columns))
                                or any(not torch.is_tensor(t) or t.shape[:1] != td.shape[:1]
                                       for t in parts)):
                            raise ValueError("在线函数每步须保留环境批次轴与相同数量的输出")
                        if not columns:
                            columns = [[] for _ in parts]
                        for col, t in zip(columns, parts):
                            col.append(t)
                    result = tuple(torch.stack(col, 1) for col in columns)
                else:
                    result = fn(*tensors)
            except Exception as exc:
                raise ValueError(
                    f"{n.id}.fn 输入 {[list(x.shape) for x in tensors]}，请检查函数和 a/b 连线。{exc}"
                ) from exc
            items = result if isinstance(result, (tuple, list)) else (result,)
            if not 1 <= len(items) <= 2 or any(
                not torch.is_tensor(t)
                or t.device != tensors[0].device
                or t.dtype not in (tensors[0].dtype, torch.bool)
                for t in items
            ):
                raise ValueError(
                    f"函数须返回同设备的一个或两个 {tensors[0].dtype} 张量或 bool 掩码，检查 return"
                )
            batch = td.batch_size if self.gates is None else tensors[0].shape[:1]
            for t in items:
                if t.ndim and t.shape[: len(batch)] != batch:
                    raise ValueError(
                        f"函数输出 {list(t.shape)} 必须保留批次轴 {list(batch)}，仅整体损失可归约为标量"
                    )
            return dict(zip(["out", "second"], items))
        if k in ("RLGRU", "RLLSTM", "RLDelay"):
            x = get("x")
            if x.ndim != td.ndim + 1 or x.shape[:-1] != td.batch_size:
                raise ValueError(
                    f"{i['x']} → {n.id}.x {list(x.shape)}，需要 [*批次,F]，请先池化或 Flatten"
                )
            memory = learner.model(n, x)
            reset = td["is_init"]
            if "reset" in i:
                custom = get("reset")
                if custom.shape != reset.shape or custom.dtype != torch.bool:
                    raise ValueError(
                        f"{i['reset']} → {n.id}.reset 需 bool {list(reset.shape)}，收到 {custom.dtype} {list(custom.shape)}"
                    )
                reset = reset | custom
            args = {}
            if "_flowrl_valid" in td:
                args["valid"] = td["_flowrl_valid"].unsqueeze(-1)
            for name in ("h", "c"):
                if (n, name) not in learner.graph.states:
                    continue
                part = learner.graph.states[n, name]
                value = td["memory"][..., part]
                state = i.get(name + "_in")
                mask = reset
                if state and not state.node.params["carry"] and "boundary" in td:
                    mask = reset | td["boundary"]
                args["reset" if name == "h" else "reset_c"] = mask
                args[name] = value
                args["initial_" + name] = (
                    state.node.params["initial"] if state else p["initial"]
                )
            if isinstance(i.get("cell"), Ref):
                args["cell_fn"] = self.gate_formula(i["cell"], i.get("cell_c"), owner=n)
            elif "cell" in i:
                args["cell_fn"] = i["cell"]
            y, h, c = memory(x, **args, bptt=p["bptt"], sequence=p["sequence"])
            self.state[n, "h"] = h
            if c is not None:
                self.state[n, "c"] = c
            return dict(y=y, h_out=h, **({"c_out": c} if c is not None else {}))
        if k in ("RLClip", "RLGAE"):
            learner.read_port(i["batch"], n, "batch", self.phase)
            adv, target = gae(td, p)
            if k == "RLGAE":
                return dict(advantage=adv, target=target)
            raw = self.get(
                learner.graph.sample.inputs["actor"], learner.graph.sample, "actor"
            )
            data = TensorDict(
                dict(
                    raw=raw,
                    v=self.value(),
                    action=td["action"],
                    action_log_prob=td["action_log_prob"],
                    advantage=adv,
                    value_target=target,
                ),
                batch_size=td.batch_size,
                device=td.device,
            )
            if "_flowrl_valid" in td:
                data = data[td["_flowrl_valid"]]
                adv = data["advantage"]
            data["advantage"] = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-6)
            if self.phase == "learn":
                self.measure_ratio(learner.distribution(raw.detach()))
            with self.probe_rng():
                losses = learner.clip(n)(data)
            return dict(
                policy=losses["loss_objective"],
                value=losses["loss_critic"],
                entropy=losses["loss_entropy"],
            )
        if k == "RLProbability":
            learner.read_port(i["batch"], n, "batch", self.phase)
            dist = self.policy()
            self.measure_ratio(dist)
            logp = dist.log_prob(td["action"])
            with self.probe_rng():
                ent = dist.entropy() if learner.discrete else -rsample_and_log_prob(dist)[1]
            return dict(
                logp=logp.unsqueeze(-1),
                old=td["action_log_prob"].unsqueeze(-1),
                value=self.value(),
                entropy=ent.unsqueeze(-1),
            )
        if k == "RLMath":
            a = get("a")
            op = p["op"]
            if op in ("add", "subtract", "multiply", "minimum", "smooth_l1", "mse"):
                b = get("b")
                if a.shape != b.shape:
                    raise ValueError(f"需要同形状，收到 {a.shape}, {b.shape}")
                y = {
                    "add": torch.add,
                    "subtract": torch.sub,
                    "multiply": torch.mul,
                    "minimum": torch.minimum,
                    "smooth_l1": F.smooth_l1_loss,
                    "mse": F.mse_loss,
                }[op](a, b)
            else:
                if "b" in i:
                    raise ValueError(f"{op} 只接受输入 a，请断开 b 或选择二元运算")
                y = {
                    "mean": a.mean,
                    "normalize": lambda: (
                        (a - a.mean(-1, keepdim=True))
                        / a.std(-1, correction=0, keepdim=True).clamp_min(1e-6)
                        if n in learner.graph.online
                        else (a - a.mean()) / a.std(correction=0).clamp_min(1e-6)
                    ),
                    "square": a.square,
                    "exp": a.exp,
                    "clip": lambda: a.clamp(1 - p["k"], 1 + p["k"]),
                    "negative": a.neg,
                    "scale": lambda: a * p["k"],
                    "tanh": a.tanh,
                    "sigmoid": a.sigmoid,
                }[op]()
            return dict(out=y)
        if k == "RLSum":
            result = 0
            for key, ref in i.items():
                term = get(key)
                if term.numel() != 1:
                    raise ValueError(f"{ref} 需要先用 mean 归约")
                weight = p.get(key, dict(a=1, b=0.5, c=0.01, d=1)[key])
                target = n.id + "." + key
                label = (
                    str(ref)
                    if list(i.values()).count(ref) == 1 and str(ref) not in self.parts
                    else f"{ref} → {target}"
                )
                self.parts[label] = term
                self.components.append(
                    dict(label=label, group=n.id, source=str(ref), target=target, weight=weight)
                )
                result = result + term * weight
            return dict(out=result)
        if k == "RLAction":
            dist = learner.distribution(get("x"))
            if learner.discrete:
                raise ValueError("重参数化需要连续动作空间")
            with self.probe_rng():
                if p["deterministic"]:
                    a = dist.deterministic_sample
                    logp = dist.log_prob(a)
                else:
                    a, logp = rsample_and_log_prob(dist)
            if self.phase == "learn" and a.requires_grad:
                a.retain_grad()
                self.actions.append(a)
            return dict(action=a, logp=logp.unsqueeze(-1))
        if k == "RLReturn":
            r, terminal, value = get("reward"), get("terminated"), get("next")
            if terminal.dtype != torch.bool or not (
                r.shape == value.shape == terminal.shape
            ):
                raise ValueError(
                    f"reward、terminated 和 next 需同形，terminated 需 bool，收到 {r.shape}、{terminal.shape} {terminal.dtype}、{value.shape}"
                )
            return dict(out=(r + elapsed_discount(td, p["gamma"]) * (~terminal).float() * value).detach())
        if k == "RLImagine":
            x = get("state")
            ys, actions = [], []
            if p["horizon"] < 1 or p["bptt"] < 0:
                raise ValueError("检查 horizon 和 bptt")
            if learner.discrete:
                raise ValueError("想象动作需要连续分布")
            for t in range(p["horizon"]):
                if t and p["bptt"] and t % p["bptt"] == 0:
                    x = x.detach()
                actor = learner.model(model_ref(i["actor"]), x)
                a = learner.distribution(actor(x)).deterministic_sample
                xa = torch.cat([x, a], -1)
                world = learner.model(model_ref(i["world"]), xa)
                x = world(xa)
                if x.shape != get("state").shape:
                    raise ValueError("世界模型的输出应与状态同形状")
                ys.append(x)
                actions.append(a)
                if a.requires_grad:
                    a.retain_grad()
            self.actions.extend(actions)
            return dict(states=torch.stack(ys, -2), actions=torch.stack(actions, -2))
        raise ValueError(f"{k} 不可作为数值输入")


def check_diagnostic_backward(loss):
    """Only run multiple VJPs through known PyTorch/TorchRL implementations."""
    seen = set()
    stack = [loss.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        fn = getattr(node, "_forward_cls", None)
        if fn and fn.__module__.split(".")[0] not in ("torch", "torchrl", "tensordict"):
            raise ValueError(
                f"自定义 backward {fn.__name__} 可能有副作用，请切换为 summary"
            )
        stack.extend(parent for parent, _ in node.next_functions)


def gradient_conflicts(nets, gradients):
    """Cosines of raw term gradients over identical parameter coordinates.

    A missing branch contributes zero on its unused parameters. The direction
    of an entirely zero gradient is undefined and must not be displayed.
    """
    if len(gradients) < 2:
        return []
    out = []
    for name, module in nets.items():
        params = tuple(module.parameters())
        norms = {}
        for key, terms in gradients.items():
            sq = [terms[p].float().square().sum() for p in params if terms.get(p) is not None]
            if sq:
                norms[key] = torch.stack(sq).sum().sqrt()
        for a, b in combinations(norms, 2):
            denominator = norms[a] * norms[b]
            if not denominator.isfinite() or denominator <= 0:
                continue
            x, y = gradients[a], gradients[b]
            dots = [(x[p].float() * y[p].float()).sum()
                    for p in params if x.get(p) is not None and y.get(p) is not None]
            cosine = (torch.stack(dots).sum() / denominator).clamp(-1, 1).item() if dots else 0.
            out.append(dict(module=name, left=a, right=b, cosine=cosine))
    return out


class CanvasLearner:
    """Adapter to the existing sampler, environment lifecycle and report writer."""

    def __init__(self, graph, cfg, sim, dest):
        self.graph, self.cfg, self.dest = graph, cfg, dest
        self.batch_index = 0
        self.use_bf16 = graph.precision == "bf16"
        if self.use_bf16:
            if not cfg.device.startswith("cuda") or not torch.cuda.is_available():
                raise ValueError("bf16 需要原生支持 BF16 的 CUDA 设备，请改用 fp32")
            with torch.cuda.device(cfg.device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise ValueError("所选 GPU 不支持原生 BF16，请选择 fp32")
        self.nets = {}
        self.names = {}
        self.clips = {}
        self.optimizers = {}
        self.calls = Counter()
        self.sample_calls = Counter()
        self.trace = []
        self.reads = []
        self.dropped = self.invocation = 0
        self.identity = {}
        self.restoration = {"mode": "new", "differences": []}
        self.audit_bytes = 0
        self.seen = set()
        self.widths = {}
        self.version = 0
        self.real_steps = 0
        self.buffer = None
        self.prediction = None
        self.loss_device = None
        spec = sim.action_spec if graph.fixed else sim.env.action_spec
        self.discrete = spec.domain == "discrete"
        self._sampling_dist = None
        self.n = spec.space.n if self.discrete else spec.shape[-1]
        self.head = SimpleNamespace(
            width=self.n if self.discrete else 2 * self.n, feature_dim=sim.actor_dim
        )
        if self.discrete:
            self.dist_cls, self.kwargs = Categorical, {}
        else:
            lo, hi = [
                t.to(cfg.device).reshape(-1, self.n) for t in (spec.low, spec.high)
            ]
            if not (
                torch.isfinite(lo).all()
                and torch.isfinite(hi).all()
                and (lo < hi).all()
                and (lo == lo[0]).all()
                and (hi == hi[0]).all()
            ):
                raise ValueError("需要一致的有界 Box 动作")
            self.dist_cls, self.kwargs = (
                TanhNormal,
                dict(low=lo[0], high=hi[0], event_dims=1),
            )
        for node in graph.online - graph.online_weights_only:
            if cfg.backend == "window" and any(
                isinstance(ref, Ref)
                and ref.node.kind == "RLInput"
                and ref.port in ("critic", "vector")
                for ref in node.inputs.values()
            ):
                raise ValueError("窗口 signals 仅供奖励，策略请连接 RLInput.pixels")
        self.build(sim)
        self.spec = checkpoint.describe(self, sim)
        self.semantics = checkpoint.semantics(self, sim.reward_fn)
        self.graph_id = hashlib.sha256(
            json.dumps(self.semantics, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()

    def build(self, sim):
        # Resolve sizes from real reset inputs (a spec on protected windows).
        # Do not send an action, reset again, or sample a policy here.
        obs = sim.obs
        td = TensorDict(
            dict(
                observation=obs,
                critic_features=sim.critic,
                goal=sim.goal,
                memory=obs.new_zeros(len(obs), max(self.graph.width, 1)),
                is_init=torch.ones_like(sim.goal, dtype=torch.bool),
            ),
            batch_size=[len(obs)],
            device=self.cfg.device,
        )
        if sim.image is not None:
            td["pixels"] = sim.image
        with torch.no_grad():
            frame = Frame(self, td, "shape")
            frame.policy()
            frame.value()
            if self.graph.states.keys() - frame.state.keys():
                raise ValueError(
                    "共享记忆的权重源也应在策略中实际调用，请连接其 y 端口"
                )
        # One tiny synthetic transition is used solely for shape validation.
        # A two-step example avoids a singleton standard deviation.
        td["action"] = (
            torch.zeros(len(obs), device=obs.device, dtype=torch.long)
            if self.discrete
            else obs.new_zeros(len(obs), self.n)
        )
        td["action_log_prob"] = obs.new_zeros(len(obs))
        td["state_value"] = torch.zeros_like(sim.goal)
        td["next"] = TensorDict(
            dict(
                observation=obs,
                state_value=td["state_value"],
                reward=sim.goal,
                terminated=~td["is_init"],
                done=~td["is_init"],
            ),
            td.batch_size,
        )
        if sim.image is not None:
            td["next", "pixels"] = sim.image
        objectives = {}
        for op in self.graph.steps:
            if op.kind == "RLSoftUpdate":
                if (
                    not 0 <= op.params["tau"] <= 1
                    or op.inputs.get("second") == op.inputs["target"]
                ):
                    raise ValueError(f"{op.id} 需要不同的目标网络且 tau 在 [0,1] 内")
                for key in ("target", "second"):
                    if key in op.inputs:
                        require(op.inputs[key], "RLTarget")
                continue
            # Respect the actual per-objective batch bound even before the first
            # step. In particular, do not allocate B*T*H on an imagined rollout.
            example = td[: op.params.get("minibatch_envs") or len(td)]
            f = Frame(self, torch.stack([example, example], 1), "shape")
            with torch.set_grad_enabled(not self.graph.forward):
                loss = f.get(op.inputs["loss"])
            objectives[op] = loss
            if (loss.numel() != 1 or not torch.isfinite(loss)
                    or (not self.graph.forward and not loss.requires_grad)):
                raise ValueError(
                    f"{op.id}.loss 需要连接到可训练参数的标量，请检查 Detach 和归约"
                )
        for op in self.graph.steps:
            if op.kind == "RLSoftUpdate":
                for key in ("target", "second"):
                    if key in op.inputs and op.inputs[key].node.id not in self.nets:
                        raise ValueError(
                            f"{op.id}.{key} 的 {op.inputs[key]} 未参与前向，请连接 RLCall 后再软更新"
                        )
        self.params = list(
            dict.fromkeys(
                p for m in self.nets.values() for p in m.parameters() if p.requires_grad
            )
        )
        for op in self.graph.steps:
            if op.kind != "RLOptimize":
                continue
            lr = op.params.get("lr", 0.001)
            groups = [(lr, self.params)]
            if "parameters" in op.inputs:
                ref = op.inputs["parameters"]
                grouped = ref.node.kind == "RLParameters"
                owners = ref.node.inputs if grouped else {"first": ref}
                rates = ref.node.params if grouped else {}
                groups, seen, explicit = [], {}, set()
                for key, item in owners.items():
                    rate = rates.get("lr_" + key, -1)
                    if rate == -1:
                        rate = lr
                    if not 0 < rate < float("inf"):
                        raise ValueError(
                            f"{ref.node.id}.lr_{key} 应为正数，或 -1 继承优化器学习率"
                        )
                    if item.node in explicit:
                        raise ValueError(f"{op.id} 参数重复选择：{item}")
                    explicit.add(item.node)
                    owner = model_ref(item, owner=True)
                    if owner.kind == "RLNetwork":
                        owner = next(
                            (
                                n
                                for n in self.names
                                if n.inputs["network"] is owner.inputs["network"]
                            ),
                            owner,
                        )
                    net = self.nets.get(owner.id)
                    if net is None:
                        raise ValueError(f"{item} 没有连接到计算路径")
                    params = []
                    for param in net.parameters():
                        if not param.requires_grad:
                            continue
                        if param in seen:
                            if rate != seen[param]:
                                raise ValueError(
                                    f"{item} 同一共享参数不能设置两种学习率"
                                )
                            continue
                        seen[param] = rate
                        params.append(param)
                    if params:
                        groups.append((rate, params))
                # Preserve the single-group optimizer state for legacy owners.
                if groups and all(rate == lr for rate, _ in groups):
                    groups = [(lr, list(seen))]
            selected = [p for _, group in groups for p in group]
            if not selected:
                raise ValueError(f"{op.id}.parameters 没有可训练参数")
            # Never run a user-defined backward during a forward-only preflight.
            objective = objectives.pop(op)
            if not self.graph.forward:
                if self.graph.inspect and self.graph.audit == "full":
                    check_diagnostic_backward(objective)
                reachable = torch.autograd.grad(objective, selected, allow_unused=True)
                if not any(x is not None for x in reachable):
                    raise ValueError(
                        f"{op.id}.loss 到所选参数没有梯度路径，请检查 parameters 或 Detach"
                    )
            kind = op.params.get("optimizer", "Adam")
            first_lr, first = groups[0]
            if self.graph.optimizer_factory is not None:
                self.optimizers[op.id] = self.graph.optimizer_factory(
                    first, kind, first_lr
                )
            else:
                self.optimizers[op.id] = {
                    "Adam": torch.optim.Adam,
                    "SGD": torch.optim.SGD,
                }[kind](first, lr=first_lr)
            for rate, group in groups[1:]:
                self.optimizers[op.id].add_param_group({"params": group, "lr": rate})
        if self.graph.replay:
            self.buffer = self._new_replay()
        self.calls.clear()
        self.trace.clear()

    def read_port(self, ref, node, key, phase, source_call=None, call=None):
        if phase == "shape" or not self.graph.inspect or self.graph.audit == "off":
            return
        target_phase = phase
        if node.kind == "RLOptimize":
            target_phase = "forward" if self.graph.forward else "update"
        if call is None:
            if node.kind == "RLSample" and phase not in ("collect", "evaluate"):
                # There is no sample *output* in bootstrap, check, or learn.
                # Its actor/critic reads still belong to a distinct frame.
                self.sample_calls[phase] += 1
                call = self.sample_calls[phase]
            else:
                call = self.calls[target_phase, node.id] + 1
        if (
            len(self.reads) >= 4096
            or self.invocation > self.graph.limit
            or (self.graph.audit == "summary" and call > 1)
        ):
            self.dropped += 1
            return call
        self.reads.append(
            dict(
                source=ref.node.id,
                port=ref.port,
                source_call=source_call,  # None denotes the whole rollout batch.
                target=node.id,
                target_phase=target_phase,
                input=key,
                phase=phase,
                version=self.version,
                call=call,
            )
        )
        return call

    def record(self, node, outputs, phase, td=None, *, version_before=None, time=None, layer=None):
        if phase == "shape":
            return
        self.calls[(phase, node.id)] += 1
        call = self.calls[phase, node.id]
        if not self.graph.inspect or self.graph.audit == "off":
            return call
        if (
            (self.graph.audit == "summary" and (phase, node.id) in self.seen)
            or self.invocation > self.graph.limit
            or len(self.trace) >= 2048
            or (phase in ("collect", "bootstrap", "evaluate") and call > 16)
        ):
            self.dropped += 1
            return call
        self.seen.add((phase, node.id))
        for port, x in outputs.items():
            if not torch.is_tensor(x):
                continue
            a = x.detach().float()
            metadata = {}
            if time is not None:
                metadata.update(time=time, layer=layer)
            if version_before is not None:
                metadata["version_before"] = version_before
            if (
                td is not None
                and x.ndim >= td.ndim
                and x.shape[: td.ndim] == td.batch_size
            ):
                replay = self.graph.replay is not None and phase == "learn"
                metadata["batch_axes"] = (
                    ["environment", "time"][: td.ndim]
                    if not replay
                    else ["replay_index", "time" if td.shape[1] > 1 else "singleton"]
                )
                valid = td.get("_flowrl_valid", None)
                count = td.numel()
                if valid is not None:
                    a = a[valid]
                    count = metadata["valid_steps"] = len(a)

                def column(key):
                    value = td[key]
                    return (value if valid is None else value[valid]).flatten()

                if self.graph.audit == "full" and td.ndim in (1, 2) and td.numel():
                    # Bound the preview independently of the feature dimension.
                    vals = a.reshape(count, -1)[:16, :8].tolist()
                    indices = (range(len(vals)) if valid is None
                               else valid.flatten().nonzero()[:16, 0].tolist())
                    stamps = {
                        k: column(k)[:16].tolist()
                        for k in ("step_id", "episode_id", "env_id", "behavior_version", "replay_index")
                        if k in td
                    }
                    times = td.shape[1] if td.ndim == 2 else 1
                    def stamp(k, j):
                        value = stamps[k][j] if k in stamps else None
                        return value if value is not None and value >= 0 else None

                    metadata["samples"] = []
                    for j, v in enumerate(vals):
                        pos = indices[j]
                        sample = dict(
                            env=stamp("env_id", j) if "env_id" in stamps else pos // times,
                            time=pos % times if td.ndim == 2 else call - 1,
                            step=stamp("step_id", j),
                            episode=stamp("episode_id", j),
                            behavior_version=stamp("behavior_version", j),
                            values=v,
                        )
                        if replay:
                            sample.update(sample_index=j // times, replay_index=stamp("replay_index", j))
                        metadata["samples"].append(sample)
                if node.kind == "RLInput":
                    field = {
                        "vector": "observation",
                        "critic": "critic_features",
                        "reset": "is_init",
                        "next": "next.observation",
                        "next_pixels": "next.pixels",
                        "reward": "next.reward",
                        "terminated": "next.terminated",
                        "done": "next.done",
                    }.get(port, port)
                    metadata.update(
                        key=field,
                        position="before_reset" if field.startswith("next.") else "t",
                    )
                    for k in ("step_id", "episode_id"):
                        if k in td:
                            metadata[k] = column(k)[:6].tolist()
            if not torch.isfinite(a).all():
                raise FloatingPointError(f"{node.id}.{port} 非有限值")
            self.trace.append(
                dict(
                    **metadata,
                    call=call,
                    node=node.id,
                    op=node.kind,
                    port=port,
                    phase=phase,
                    version=self.version,
                    shape=list(x.shape),
                    dtype=str(x.dtype),
                    device=str(x.device),
                    grad=x.requires_grad,
                    min=a.min().item(),
                    max=a.max().item(),
                    mean=a.mean().item(),
                    values=a.flatten()[:6].tolist(),
                )
            )
        return call

    def model(self, n, x):
        if n.id not in self.nets:
            p = n.params
            kind = p.get("kind", "dense")
            width = p.get("width", 16)
            frozen = p.get("freeze", False)
            if n.kind in ("RLGRU", "RLLSTM") and "share" in n.inputs:
                owner = model_ref(n.inputs["share"], owner=True)
                if owner.kind != n.kind or any(
                    owner.params.get(k, False) != p.get(k, False)
                    for k in ("hidden", "layers", "freeze")
                ):
                    raise ValueError(
                        f"{owner.id}.model → {n.id}.share 需要相同记忆类型、hidden、layers、freeze"
                    )
                return self.model(owner, x)
            if n.kind == "RLNetwork":
                for other in self.names:
                    if other.inputs["network"] is n.inputs["network"]:
                        if other.params != n.params:
                            raise ValueError("同一模型不能设置两种冻结规则")
                        return self.nets[other.id]
                net = deepcopy(n.inputs["network"])
                if any(
                    isinstance(layer, (nn.RNNBase, nn.MultiheadAttention))
                    for layer in net.modules()
                ):
                    raise ValueError(
                        f"{n.id} RLCall 按样本合并批次，不能隐式处理时间轴。记忆请使用 RLGRU/RLLSTM"
                    )
                self.names[n] = True
            elif n.kind == "RLTarget":
                net = deepcopy(self.model(model_ref(n.inputs["model"]), x))
                frozen = True
            elif n.kind in ("RLGRU", "RLLSTM", "RLDelay"):
                cell = n.inputs.get("cell")
                net = Memory(
                    n.kind[2:].lower(),
                    x.size(-1),
                    p["hidden"],
                    p.get("layers", 1),
                    None if isinstance(cell, Ref) or n.kind == "RLLSTM" else cell,
                )
                net.initial = p["initial"]
                for key in ("h", "c"):
                    state = n.inputs.get(key + "_in")
                    if state:
                        setattr(net, key + "_initial", state.node.params["initial"])
            elif kind == "cnn":
                net = nn.Sequential(
                    nn.Conv2d(x.shape[-3], width, 3, 2, 1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                )
            elif kind == "dense":
                net = nn.Sequential(nn.Linear(x.size(-1), width), nn.Tanh())
            else:
                net = nn.Linear(
                    x.size(-1),
                    {"actor": self.head.width, "critic": 1, "linear": width}[kind],
                )
            if frozen:
                net.requires_grad_(False)
            self.nets[n.id] = net.to(self.cfg.device).eval()
        return self.nets[n.id]

    def distribution(self, raw, *, sampling=False):
        if raw.size(-1) != self.head.width:
            raise ValueError(
                f"RLSample.actor 需要 {self.head.width} 列，实测 {raw.shape}"
            )
        if self.discrete:
            return Categorical(logits=raw)
        params = Split()(raw)
        # The collector has fixed bounds. TorchRL can refresh loc and scale
        # without reading those CUDA bounds back to the host on every step.
        # Never mutate a distribution held by a differentiable loss frame.
        if sampling and not torch.is_grad_enabled():
            if self._sampling_dist is None:
                self._sampling_dist = TanhNormal(*params, **self.kwargs)
            else:
                self._sampling_dist.update(*params)
            return self._sampling_dist
        return TanhNormal(*params, **self.kwargs)

    def clip(self, n):
        if n.id not in self.clips:
            keys = ["logits"] if self.discrete else ["loc", "scale"]
            actor = ProbabilisticActor(
                module=TensorDictModule(
                    nn.Identity() if self.discrete else Split(),
                    in_keys=["raw"],
                    out_keys=keys,
                ),
                in_keys=keys,
                out_keys=["action"],
                distribution_class=self.dist_cls,
                distribution_kwargs=self.kwargs,
                return_log_prob=True,
                log_prob_key="action_log_prob",
            )
            value = ValueOperator(
                nn.Identity(), in_keys=["v"], out_keys=["state_value"]
            )
            self.clips[n.id] = ClipPPOLoss(
                actor,
                value,
                functional=False,
                clip_epsilon=n.params.get("clip", 0.2),
                critic_coeff=1.0,
                entropy_coeff=1.0,
                normalize_advantage=False,
            ).to(self.cfg.device)
        return self.clips[n.id]

    def decide(self, td, evaluation):
        frame = Frame(self, td, "evaluate" if evaluation else "collect")
        dist = frame.policy()
        action = (
            (dist.mode if self.discrete else dist.deterministic_sample)
            if evaluation
            else dist.sample()
        )
        td["action"] = action
        td["action_log_prob"] = dist.log_prob(action)
        td["state_value"] = frame.value()
        td["memory_out"] = (
            torch.cat([frame.state[key] for key in self.graph.states], -1)
            if self.graph.states
            else td["memory"]
        )
        self.record(
            self.graph.sample,
            {
                "action": action,
                "logp": td["action_log_prob"],
                "value": td["state_value"],
            },
            frame.phase,
            td,
        )

    def bootstrap(self, td, obs, critic, image, goal):
        nxt = TensorDict(
            dict(
                observation=obs,
                critic_features=critic,
                goal=goal,
                memory=td["memory_out"],
                is_init=torch.zeros_like(td["is_init"]),
                boundary=td.get("next_boundary", torch.zeros_like(td["is_init"])),
            ),
            batch_size=td.batch_size,
            device=self.cfg.device,
        )
        if image is not None:
            nxt["pixels"] = image
        for key in ("step_id", "episode_id", "env_id", "behavior_version"):
            if key in td:
                nxt[key] = td[key] + 1 if key == "step_id" else td[key]
        return Frame(self, nxt, "bootstrap").value()

    def groups(self):
        return {
            key: sum(p.numel() for p in m.parameters() if p.requires_grad)
            for key, m in self.nets.items()
        }

    def _new_replay(self):
        from torchrl.data import ReplayBuffer, LazyTensorStorage, SliceSampler

        p = self.graph.replay.params
        storage = LazyTensorStorage(p["capacity"], device=self.cfg.device)
        length = p.get("sequence", 1)
        if length == 1:
            return ReplayBuffer(storage=storage)
        # Keep the original reset and terminal flags. Starting a sampled
        # window mid-episode must preserve the recorded hidden/cell state.
        sampler = SliceSampler(
            slice_len=length, strict_length=True, end_key="replay_end",
            init_key=None, truncated_key=None,
        )
        return ReplayBuffer(storage=storage, sampler=sampler)

    @staticmethod
    def _sequence_ends(data):
        """Boundary of each contiguous run in an [environment, time] batch."""
        ids = ("env_id", "episode_id", "step_id", "behavior_version")
        flags = ("is_init", "boundary", "next_boundary", ("next", "done"))
        for key in (*ids, *flags):
            if key not in data.keys(True) or data[key].shape != (*data.shape, 1):
                raise ValueError(f"RLReplay 缺少序列来源 {key}，请重新采集")
            if data[key].dtype != (torch.long if key in ids else torch.bool):
                raise ValueError(f"RLReplay 序列来源 {key} 类型不符")
        if any((data[key] < 0).any() for key in ids):
            raise ValueError("RLReplay 序列来源未知，请重新采集")
        end = data["next", "done"] | data["next_boundary"]
        end[:, -1] = True  # Never stitch separate collector calls or environments.
        end[:, :-1] |= data["is_init"][:, 1:] | data["boundary"][:, 1:]
        for key in ids:
            end[:, :-1] |= data[key][:, 1:] != data[key][:, :-1] + int(key == "step_id")
        return end

    def _sample_replay(self, buffer, data):
        p = self.graph.replay.params
        size, length = p["size"], p.get("sequence", 1)
        flat = self._replay_fields(data.reshape(-1))
        if length > 1:
            if self.graph.width and (
                "memory" not in data or data["memory"].shape != (*data.shape, self.graph.width)
            ):
                raise ValueError("RLReplay 缺少匹配的 GRU/LSTM 初态，请重新采集")
            flat["replay_end"] = self._sequence_ends(data).reshape(-1, 1)
            # No duplicate destinations in a single write, including on CUDA.
            for part in flat.detach().split(p["capacity"], 0):
                buffer.extend(part)
            if not buffer.can_sample(size * length):
                raise ValueError(
                    f"RLReplay 没有连续 {length} 步的有效窗口，请减少 sequence 或增加采样步数"
                )
        else:
            buffer.extend(flat)
        selected, info = buffer.sample(size * length, return_info=True)
        slots = info["index"]
        if isinstance(slots, tuple):
            (slots,) = slots
        batch = selected.reshape(size, length)
        batch["replay_index"] = slots.to(self.cfg.device).reshape(size, length, 1)
        if length > 1:
            # Also validate restored rings independently of their cached end mask.
            ends = self._sequence_ends(batch) | batch["replay_end"]
            if ends[:, :-1].any():
                raise ValueError("RLReplay 采样跨越环境、回合、版本或时间断点")
        return batch

    @staticmethod
    def _replay_fields(batch):
        # Archived buffers predate source metadata. Unknown is not a row id.
        for key in ("step_id", "episode_id", "env_id", "behavior_version"):
            if key not in batch:
                batch[key] = torch.full(
                    (*batch.batch_size, 1), -1, dtype=torch.long,
                    device=batch["observation"].device,
                )
        return batch

    def replay_state(self):
        if self.buffer is None or not len(self.buffer):
            return None
        # Preserve physical slot order and the write cursor, without including
        # unused memory or relying on reconstruction of a flattened TensorDict.
        return dict(
            slots=self.buffer[: len(self.buffer)].clone().to_dict(),
            size=len(self.buffer),
            capacity=self.graph.replay.params["capacity"],
            writer=self.buffer.writer.state_dict(),
        )

    def load_replay(self, state, *, into=None):
        buffer = self.buffer if into is None else into
        if buffer is None:
            raise ValueError("checkpoint 需要 RLReplay")
        capacity = self.graph.replay.params["capacity"]
        if state.get("capacity", capacity) != capacity:
            raise ValueError("checkpoint 回放容量不同")
        if "slots" in state:
            valid = TensorDict(
                state["slots"], batch_size=[state["size"]], device=self.cfg.device
            )
            writer = state["writer"]
        else:
            length = state["_storage"]["_len"]
            valid = TensorDict(
                {k: v[:length] for k, v in state["_storage"]["_storage"].items()},
                batch_size=[length],
                device=self.cfg.device,
            ).unflatten_keys(".")
            writer = state["_writer"]
        if self.graph.replay.params.get("sequence", 1) > 1 and "replay_end" not in valid:
            raise ValueError("checkpoint 缺少 RLReplay 序列边界，请重新采集或切回单步")
        buffer.extend(self._replay_fields(valid))
        buffer.writer.load_state_dict(writer)

    def save(self, path, update):
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                format="canvas1",
                semantics=self.semantics,
                **checkpoint.rng_state(),
                update=update,
                version=self.version,
                modules={k: m.state_dict() for k, m in self.nets.items()},
                optim={k: o.state_dict() for k, o in self.optimizers.items()},
                schedule=self.schedule(),
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(self.cfg.device)
                if self.cfg.device.startswith("cuda")
                else None,
                replay=self.replay_state(),
            ),
            tmp,
        )
        tmp.replace(path)

    def schedule(self):
        names = {
            p: (k, name)
            for k, m in self.nets.items()
            for name, p in m.named_parameters()
        }

        def signature(op):
            groups = self.optimizers[op.id].param_groups
            if len(groups) == 1 and groups[0]["lr"] == op.params.get("lr", 0.001):
                return [names[p] for p in groups[0]["params"]]
            return [(g["lr"], [names[p] for p in g["params"]]) for g in groups]

        return [
            (
                op.id,
                op.params,
                signature(op) if op.id in self.optimizers else [],
            )
            for op in self.graph.steps
        ]

    def restore(self, path, train, *, comparison=False):
        self.batch_index = checkpoint.restore(self, path, train, comparison)
        return self.batch_index

    @torch.no_grad()
    def _check_rollout(self, data):
        """Check every row before the first write, keeping whole trajectories."""
        if not any(
            n.kind in ("RLClip", "RLProbability", "RLGAE")
            for n in self.graph.nodes.values()
        ):
            return None, {}
        width = min(
            op.params.get("minibatch_envs") or len(data)
            for op in self.graph.steps if op.kind == "RLOptimize"
        )
        maxima = {}
        for start in range(0, len(data), width):
            batch = data if width >= len(data) else data[start : start + width]
            valid = batch.get("_flowrl_valid", None)

            def observe(key, tensor):
                gap = (tensor if valid is None else tensor[valid]).abs().amax()
                maxima[key] = gap if key not in maxima else torch.maximum(maxima[key], gap)

            check = Frame(self, batch, "check")
            err = check.policy().log_prob(batch["action"]) - batch["action_log_prob"]
            # Negative infinity would give a finite -1 after expm1.
            observe("ratio", torch.where(err.isfinite(), err.expm1(), torch.inf))
            if self.graph.states and self.graph.inspect and not self.graph.compare_policy:
                observe("value", check.value() - batch["state_value"])
                for (node, key), part in self.graph.states.items():
                    observe(node.id + "." + key,
                            check.state[node, key] - batch["memory_out"][..., part])
            del check
        errors = dict(zip(maxima, torch.stack(list(maxima.values())).tolist()))
        ratio = errors.pop("ratio")
        if not ratio < float("inf") or (ratio > 2e-3 and not self.graph.compare_policy):
            raise ValueError(f"RLSample 旧动作概率比偏差 {ratio}，检查状态或随机层")
        for port, error in errors.items():
            if not error <= 1e-5:
                raise ValueError(f"{port} 序列重放偏差 {error}，请检查 reset、子序列初态和非确定性算子")
        return ratio, errors

    def update(self, data, _):
        if data.ndim != 2:
            raise ValueError("请使用 [环境,时间] 批")
        data = checkpoint.prepare_padding(data, self.graph)
        valid = data.get("_flowrl_valid", None)

        if self.buffer is not None:
            buffer = self.buffer
            if self.graph.forward or self.graph.backward or self.graph.compare_policy:
                # Diagnostics sample from a temporary ring, never the live one.
                buffer = self._new_replay()
                state = self.replay_state()
                if state is not None:
                    self.load_replay(state, into=buffer)
            self.read_port(self.graph.replay.inputs["batch"], self.graph.replay, "batch", "learn")
            data = self._sample_replay(buffer, data)
            self.record(self.graph.replay, {"sample": data["observation"]}, "learn", data)
        self.rollout_version = self.version
        ratio, sequence_check = self._check_rollout(data)
        rows = []
        origins = []
        trained_frames = 0
        self.batch_index += 1
        for op in self.graph.steps:
            every = op.params.get("every", 1)
            start = op.params.get("start_at", 1)
            if self.batch_index < start or (self.batch_index - start) % every:
                rows.append(dict(id=op.id, skipped=True, start_at=start, every=every, version=self.version))
                continue
            if op.kind == "RLSoftUpdate":
                tau = op.params["tau"]
                if not 0 <= tau <= 1:
                    raise ValueError("tau 必须在 [0,1]")
                for key in ("target", "second"):
                    if key not in op.inputs:
                        continue
                    node = op.inputs[key].node
                    target = self.nets[node.id]
                    source = self.nets[model_ref(node.inputs["model"]).id]
                    with torch.no_grad():
                        delta = []
                        for dst, src in zip(
                            target.parameters(), source.parameters(), strict=True
                        ):
                            old = dst.clone()
                            if not self.graph.backward and not self.graph.forward:
                                dst.lerp_(src, tau)
                            delta.append(old - dst)
                        # Polyak average floating parameters only. Buffers
                        # describe the latest normalization state, not parameters.
                        if tau and not (self.graph.backward or self.graph.forward):
                            originals = dict(source.named_buffers())
                            for name, buffer in target.named_buffers():
                                buffer.copy_(originals[name])
                    if not delta:
                        raise ValueError(f"{node.id} 软更新需要含参数的模型")
                    self.record(op, {key: delta[0]}, "soft")
                    rows.append(
                        dict(id=op.id, target=node.id, tau=tau, delta=norm(delta))
                    )
                continue
            size = op.params.get("minibatch_envs", 0)
            for epoch in range(1, op.params.get("repeats", 1) + 1):
                if not (self.graph.forward or self.graph.backward):
                    trained_frames += data.numel() if valid is None else int(valid.sum())
                # Index environments on their own device. Never break the
                # time axis, shuffle hidden states separately, or drop a tail.
                if not size or size >= len(data):
                    rows.append(self.optimize(op, data))
                    continue
                order = torch.randperm(len(data), device=data["observation"].device)
                for j, indices in enumerate(order.split(size), 1):
                    if getattr(self, "cancelled", None) and self.cancelled():
                        raise InterruptedError("Cancelled before optimizer minibatch")
                    mini = data[indices]
                    row = self.optimize(op, mini)
                    row.update(epoch=epoch, minibatch=j, environments=len(indices))
                    # Port previews only cover 16 points. Keep the real lane order
                    # for audited, unpadded rollouts, including the short tail.
                    if (self.graph.audit != "off" and self.invocation <= self.graph.limit
                            and self.buffer is None and valid is None
                            and all(k in mini for k in ("env_id", "episode_id", "step_id"))):
                        ids, episodes, steps = mini["env_id"], mini["episode_id"], mini["step_id"]
                        done = mini["next", "done"][:, :-1]
                        ordered = (
                            (ids == ids[:, :1]).all()
                            & (episodes[:, 1:] == episodes[:, :-1] + done).all()
                            & (steps[:, 1:] == (steps[:, :-1] + 1).masked_fill(done, 0)).all()
                        )
                        row["time_steps"] = mini.shape[1]
                        origins.append((row, ids[:, 0].reshape(-1), ordered))
                    rows.append(row)
        if origins:
            # Transfer metadata once per update, never once per environment.
            lanes = torch.cat([ids for _, ids, _ in origins]).tolist()
            checks = torch.stack([ok for _, _, ok in origins]).tolist()
            offset = 0
            for (row, ids, _), ok in zip(origins, checks):
                row.update(env_ids=lanes[offset : offset + len(ids)], ordered=ok)
                offset += len(ids)
        result = next((row for row in reversed(rows) if "loss" in row), {})
        return dict(
            loss=result.get("loss"),
            grad_norm=result.get("norm"),
            grad_clip=result.get("clip"),
            update_frames=trained_frames,
            optimizer_steps=sum("step" in row.get("order", ()) for row in rows),
            precision=self.graph.precision,
            steps=rows,
            ratio_error=ratio,
            comparison_policy=self.graph.compare_policy,
            sequence_check=sequence_check,
            optimizer_unique=all(
                len(params) == len(set(params))
                for params in (
                    [p for group in opt.param_groups for p in group["params"]]
                    for opt in self.optimizers.values()
                )
            ),
        )

    def optimize(self, op, data):
        opt = self.optimizers[op.id]
        self.invocation += 1
        selected = [p for group in opt.param_groups for p in group["params"]]
        if len(set(selected)) != len(selected):
            raise ValueError(f"{op.id} 同一步参数重复选择")
        detailed = (
            self.graph.inspect
            and self.graph.audit == "full"
            and self.invocation <= self.graph.limit
        )
        if self.graph.audit == "full" and not detailed:
            self.dropped += 1
        chosen = set(selected)
        before = {
            p: p.detach().clone() if detailed else None
            for m in self.nets.values()
            for p in m.parameters()
        }
        if not self.graph.forward:
            for p in before:
                p.grad = None
            opt.zero_grad(set_to_none=True)
        order = ["zero_grad"]
        flags = {p: p.requires_grad for p in before}
        try:
            if not self.graph.forward:
                for p in before:
                    p.requires_grad_(p in chosen)
            frame = Frame(self, data, "learn")
            if detailed and not self.graph.forward:
                frame.edge_views = _EdgeViews()
            with torch.set_grad_enabled(not self.graph.forward):
                loss = frame.get(op.inputs["loss"], op, "loss")
            if loss.numel() != 1 or not torch.isfinite(loss):
                raise ValueError(f"{op.id}.loss 需要有限标量")
            self.loss_device = loss.device
            if not self.graph.forward and not loss.requires_grad:
                raise ValueError(f"{op.id}.loss 到所选参数没有梯度路径")
            paths = {}
            parts = frame.parts or {repr(op.inputs["loss"]): loss}
            components = [
                dict(
                    c,
                    final=c["group"] == op.inputs["loss"].node.id,
                    raw=parts[c["label"]].item(),
                    contribution=parts[c["label"]].item() * c["weight"],
                )
                for c in frame.components
            ]
            if self.graph.forward:
                self.record(op, {"loss": loss}, "forward")
                return dict(
                    id=op.id,
                    version=self.version,
                    order=["forward"],
                    ratio_error=frame.ratio_error,
                    loss=loss.item(),
                    norm=None,
                    clip=None,
                    paths={},
                    terms={k: v.item() for k, v in parts.items()},
                    components=components,
                    delta={},
                    real_steps=self.real_steps,
                )
            gradients = {}
            if detailed:
                if any(
                    p._backward_hooks or p._post_accumulate_grad_hooks for p in selected
                ):
                    raise ValueError("分项诊断不能重复调用参数 hook，请使用 summary")
                check_diagnostic_backward(loss)
                for label, y in parts.items():
                    grads = (
                        torch.autograd.grad(
                            y, selected, retain_graph=True, allow_unused=True
                        )
                        if y.requires_grad
                        else [None] * len(selected)
                    )
                    raw = dict(zip(selected, grads))
                    paths[label] = {
                        k: norm(raw.get(p) for p in m.parameters())
                        for k, m in self.nets.items()
                    }
                    gradients[label] = raw
            for a in frame.actions:
                a.grad = None
            for _, _, edge, _meta in frame.edge_views or ():
                if edge.requires_grad:
                    edge.grad = None
            loss.backward()
            order.append("backward")
            if not any(p.grad is not None for p in selected):
                raise ValueError(f"{op.id}.loss 梯度全部断开")
            pre = (
                {p: p.grad.clone() for p in selected if p.grad is not None}
                if detailed
                else {}
            )
            limit = op.params.get("clip", 1.0)
            total = nn.utils.clip_grad_norm_(selected, limit, error_if_nonfinite=True)
            order.append("clip")
            version_before = self.version
            if not self.graph.backward:
                opt.step()
                order.append("step")
                self.version += 1
            changes = {
                k: norm(p - before[p] for p in m.parameters()) if detailed else None
                for k, m in self.nets.items()
            }
            status = {}
            for k, m in self.nets.items():
                ps = list(m.parameters())
                state = (
                    "冻结"
                    if not any(flags[p] for p in ps)
                    else "未选"
                    if not any(p in chosen for p in ps)
                    else "无路径"
                    if not any(p.grad is not None for p in ps)
                    else "未采集"
                    if not detailed
                    else "零梯度"
                    if norm(pre.get(p) for p in ps) == 0
                    else "已求导"
                )
                status[k] = state
            if detailed:
                audit = {}
                for k, m in self.nets.items():
                    for name, p in m.named_parameters():
                        audit[k + "." + name] = dict(
                            selected=p in chosen,
                            frozen=not flags[p],
                            before=before[p],
                            raw=pre.get(p),
                            clipped=p.grad,
                            delta=p.detach() - before[p],
                            paths={label: g.get(p) for label, g in gradients.items()},
                        )
                suffix = f"-call{self.invocation}" if self.graph.backward else ""
                file = (
                    self.dest
                    / f"grad-{self.version}-{op.id.replace('/', '_')}{suffix}.pt"
                )
                torch.save(audit, file)
                self.audit_bytes += file.stat().st_size
            self.record(op, {"loss": loss}, "update", version_before=version_before)
            edge_gradients = []
            for src, dst, value, meta in frame.edge_views or ():
                g = norm([value.grad]) if value.requires_grad else None
                state = ("无需梯度" if not value.requires_grad else "无路径" if g is None
                         else "零梯度" if g == 0 else "已求导")
                edge_gradients.append(dict(source=src, target=dst, norm=g, state=state, **meta))
            return dict(
                conflicts=gradient_conflicts(self.nets, gradients),
                ratio_error=frame.ratio_error,
                edge_gradients=edge_gradients,
                edge_gradients_partial=not detailed or bool(frame.edge_views.dropped),
                edge_gradients_dropped=frame.edge_views.dropped if detailed else None,
                edge_gradients_bytes=frame.edge_views.bytes if detailed else 0,
                id=op.id,
                version=self.version,
                order=order,
                loss=loss.item(),
                norm=total.item(),
                clip=limit,
                clipped=norm(p.grad for p in selected),
                paths=paths,
                status=status,
                components=components,
                invocation=self.invocation,
                learning_rates=[group["lr"] for group in opt.param_groups],
                delta=changes,
                terms={k: v.item() for k, v in parts.items()},
                action_grad=norm(a.grad for a in frame.actions),
                real_steps=self.real_steps,
                parameters=len(selected),
            )
        finally:
            for p, flag in flags.items():
                p.requires_grad_(flag)

    def evidence(self, mode="train"):
        return dict(
            plan=self.graph.plan,
            trace_schema=2,
            graph_id=self.graph_id,
            reads=self.reads,
            identity=self.identity,
            audit=self.graph.audit,
            offline=bool(self.graph.fixed),
            intent=self.graph.intent if mode == "train" else mode,
            actor_goal=self.graph.actor_goal,
            critic_goal=self.graph.critic_goal,
            limit=self.graph.limit,
            dropped=self.dropped,
            bytes=self.audit_bytes,
            estimated_per_update=sum(p.numel() * p.element_size() for p in self.params)
            * 4,
            trace=self.trace,
            counts=[
                dict(phase=k[0], node=k[1], calls=v) for k, v in self.calls.items()
            ],
            environment_steps=self.real_steps,
            version=self.version,
        )
