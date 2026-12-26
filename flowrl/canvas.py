"""Port expressions built by CodefyUI, evaluated inside one sampler or update."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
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
        self.compare_policy = compare_policy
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
        self.sample = sample
        self.steps = []
        while end:
            op = require(end, "RLOptimize", "RLSoftUpdate")
            if op in self.steps:
                raise ValueError("优化器顺序存在环")
            if op.kind == "RLOptimize" and not op.inputs.get("loss"):
                raise ValueError(f"{op.id}.loss 缺少标量目标")
            self.steps.insert(0, op)
            end = op.inputs.get("previous")
        self.nodes = {}
        self.online = set()
        self.states = {}
        visiting = set()

        def visit(ref, online, actor=False):
            op = require(ref)
            if actor and op.kind == "RLInput" and ref.port == "critic":
                raise ValueError(
                    f"不可读取 {ref}，Actor 请使用 vector，critic 仅供价值头"
                )
            if op in visiting:
                raise ValueError(f"{ref} 瞬时环，请使用记忆端口")
            if online and (
                op.kind == "RLInput"
                and ref.port not in ("pixels", "vector", "critic", "reset", "goal")
                or op.kind
                in (
                    "RLClip",
                    "RLGAE",
                    "RLProbability",
                    "RLReplay",
                    "RLImagine",
                    "RLReturn",
                )
            ):
                raise ValueError(f"{ref} 决策时不可见，禁止使用未来信息")
            if op.kind == "RLSample" and op is not sample:
                raise ValueError("只允许一个采样来源")
            if op.id in self.nodes:
                if self.nodes[op.id] is not op:
                    raise ValueError("节点实例 ID 冲突 " + op.id)
                return
            visiting.add(op)
            if online:
                self.online.add(op)
            for key, v in op.inputs.items():
                if isinstance(v, Ref):
                    visit(v, online, actor)
                elif key not in ("fn", "cell", "network"):
                    raise ValueError(f"{op.id}.{key} 需要 RL 端口")
            visiting.remove(op)
            self.nodes[op.id] = op

        # Walk the action branch first, before the two heads merge into the online set.
        visit(sample.inputs["actor"], True, actor=True)
        visit(sample["batch"], True)
        if self.replay:
            visit(root, False)
        visit(self.end, False)
        self.width = 0
        bindings = set()
        for op in self.nodes.values():
            if op.kind in ("RLGRU", "RLLSTM"):
                if self.replay or op not in self.online:
                    raise ValueError("记忆需要连续策略序列")
                for key in ["h", "c"] if op.kind == "RLLSTM" else ["h"]:
                    size = op.params["hidden"] * op.params["layers"]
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
                    for k, v in n.inputs.items()
                },
            )
            for n in self.nodes.values()
        ]


def norm(ts):
    values = [t.detach().float().norm() for t in ts if t is not None]
    return torch.stack(values).norm().item() if values else None


def gae(td, p):
    gamma, lam = p.get("gamma", 0.99), p.get("lam", 0.95)
    if not (0 <= gamma <= 1 and 0 <= lam <= 1):
        raise ValueError("gamma 和 lam 需在 [0,1]")
    if "elapsed_ratio" in td:
        ratio = td["elapsed_ratio"]
        if not (torch.isfinite(ratio) & (ratio > 0)).all():
            raise ValueError("实际时间与参考间隔的比值必须有限且为正")
        gamma, lam = gamma**ratio, lam**ratio
    elif "discount" in td or "trace_lambda" in td:
        raise ValueError("缺少原始时间比 elapsed_ratio，无法重算折扣，请重新采集")
    return generalized_advantage_estimate(
        gamma,
        lam,
        td["state_value"],
        td["next", "state_value"],
        td["next", "reward"],
        td["next", "done"],
        terminated=td["next", "terminated"],
        time_dim=1,
    )


class Split(nn.Module):
    def forward(self, raw):
        loc, s = raw.chunk(2, -1)
        return loc, F.softplus(s) + 1e-4


class PortError(ValueError):
    """Keep the failing port first for editor navigation, then its consumers."""


class Frame:
    """A fresh memo per phase. The same port cannot resample on fan-out."""

    def __init__(self, learner, td, phase):
        self.learner = learner
        self.td = td
        self.phase = phase
        self.cache = {}
        self.state = {}
        self.dist_cache = None
        self.parts = {}
        self.components = []
        self.actions = []
        self.gates = None

    def gate_formula(self, ref):
        def apply(a, b, h):
            # Each layer and time index gets its own output cache.
            frame = Frame(self.learner, self.td, self.phase)
            frame.gates = dict(
                zip(
                    ("ir", "iz", "inn", "hr", "hz", "hn", "prev"),
                    (*a.chunk(3, -1), *b.chunk(3, -1), h),
                )
            )
            return frame.get(ref)

        return apply

    def get(self, ref, consumer=None, key=None):
        node = require(ref)
        if node not in self.cache:
            try:
                outputs = self.compute(node)
                self.learner.record(
                    node, outputs, self.phase, self.td if self.gates is None else None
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
            self.learner.read_port(ref, consumer, key, self.phase)
        return self.cache[node][ref.port]

    def policy(self):
        if self.dist_cache is None:
            raw = self.get(
                self.learner.graph.sample.inputs["actor"],
                self.learner.graph.sample,
                "actor",
            )
            self.dist_cache = self.learner.distribution(raw)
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

    def compute(self, n):
        learner, td = self.learner, self.td
        p, i, k = n.params, n.inputs, n.kind
        if self.gates is not None and k not in (
            "RLGRUFields",
            "RLMath",
            "RLDetach",
            "RLFunction",
        ):
            raise ValueError(
                "GRU cell 内请使用 RLGRUFields、RLMath、RLFunction、RLDetach"
            )
        if k == "RLGRUFields":
            if self.gates is None:
                raise ValueError("门投影只能在 RLGRU.cell 内使用")
            return self.gates

        def get(key):
            return self.get(i[key], n, key)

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
            try:
                y = model(x.flatten(0, b - 1).clone())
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
        if k in ("RLGRU", "RLLSTM"):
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
                args["cell_fn"] = self.gate_formula(i["cell"])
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
                    advantage=(adv - adv.mean())
                    / adv.std(correction=0).clamp_min(1e-6),
                    value_target=target,
                ),
                batch_size=td.batch_size,
                device=td.device,
            )
            losses = learner.clip(n)(data)
            return dict(
                policy=losses["loss_objective"],
                value=losses["loss_critic"],
                entropy=losses["loss_entropy"],
            )
        if k == "RLProbability":
            learner.read_port(i["batch"], n, "batch", self.phase)
            dist = self.policy()
            logp = dist.log_prob(td["action"])
            ent = dist.entropy() if learner.discrete else -dist.log_prob(dist.rsample())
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
                    dict(label=label, source=str(ref), target=target, weight=weight)
                )
                result = result + term * weight
            return dict(out=result)
        if k == "RLAction":
            dist = learner.distribution(get("x"))
            if learner.discrete:
                raise ValueError("重参数化需要连续动作空间")
            a = dist.deterministic_sample if p["deterministic"] else dist.rsample()
            if self.phase == "learn" and a.requires_grad:
                a.retain_grad()
                self.actions.append(a)
            return dict(action=a, logp=dist.log_prob(a).unsqueeze(-1))
        if k == "RLReturn":
            r, terminal, value = get("reward"), get("terminated"), get("next")
            if terminal.dtype != torch.bool or not (
                r.shape == value.shape == terminal.shape
            ):
                raise ValueError(
                    f"reward、terminated 和 next 需同形，terminated 需 bool，收到 {r.shape}、{terminal.shape} {terminal.dtype}、{value.shape}"
                )
            return dict(out=(r + p["gamma"] * (~terminal).float() * value).detach())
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


class CanvasLearner:
    """Adapter to the existing sampler, environment lifecycle and report writer."""

    def __init__(self, graph, cfg, sim, dest):
        self.graph, self.cfg, self.dest = graph, cfg, dest
        self.nets = {}
        self.names = {}
        self.clips = {}
        self.optimizers = {}
        self.calls = Counter()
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
        for node in graph.online:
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
        dummy = torch.stack([td, td], 1)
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
            f = Frame(self, dummy, "shape")
            loss = f.get(op.inputs["loss"])
            objectives[op] = loss
            if loss.numel() != 1 or not loss.requires_grad or not torch.isfinite(loss):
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
            # Check the actual selected parameters before sending the first action.
            if self.graph.inspect and self.graph.audit == "full":
                check_diagnostic_backward(objectives[op])
            reachable = torch.autograd.grad(
                objectives.pop(op), selected, allow_unused=True
            )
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
            from torchrl.data import ReplayBuffer, LazyTensorStorage

            self.buffer = ReplayBuffer(
                storage=LazyTensorStorage(
                    self.graph.replay.params["capacity"], device=self.cfg.device
                )
            )
        self.calls.clear()
        self.trace.clear()

    def read_port(self, ref, node, key, phase):
        if phase == "shape" or not self.graph.inspect or self.graph.audit == "off":
            return
        call = self.calls[phase, node.id] + 1
        if (
            len(self.reads) >= 4096
            or self.invocation > self.graph.limit
            or (self.graph.audit == "summary" and call > 1)
        ):
            self.dropped += 1
            return
        self.reads.append(
            dict(
                source=ref.node.id,
                port=ref.port,
                target=node.id,
                input=key,
                phase=phase,
                version=self.version,
                call=call,
            )
        )

    def record(self, node, outputs, phase, td=None):
        if phase == "shape":
            return
        self.calls[(phase, node.id)] += 1
        if not self.graph.inspect or self.graph.audit == "off":
            return
        call = self.calls[phase, node.id]
        if (
            (self.graph.audit == "summary" and (phase, node.id) in self.seen)
            or self.invocation > self.graph.limit
            or len(self.trace) >= 2048
            or (phase in ("collect", "bootstrap", "evaluate") and call > 16)
        ):
            self.dropped += 1
            return
        self.seen.add((phase, node.id))
        for port, x in outputs.items():
            if not torch.is_tensor(x):
                continue
            a = x.detach().float()
            if not torch.isfinite(a).all():
                raise FloatingPointError(f"{node.id}.{port} 非有限值")
            metadata = {}
            if (
                td is not None
                and x.ndim >= td.ndim
                and x.shape[: td.ndim] == td.batch_size
            ):
                metadata["batch_axes"] = (
                    ["environment", "time"][: td.ndim]
                    if not self.graph.replay or phase != "learn"
                    else ["replay_index", "singleton"]
                )
                if self.graph.audit == "full" and td.ndim in (1, 2) and td.numel():
                    # Bound the preview independently of the feature dimension.
                    vals = a.reshape(td.numel(), -1)[:16, :8].tolist()
                    stamps = {
                        k: td[k].flatten()[:16].tolist()
                        for k in ("step_id", "episode_id")
                        if k in td
                    }
                    times = td.shape[1] if td.ndim == 2 else 1
                    metadata["samples"] = [
                        dict(
                            env=j // times,
                            time=j % times if td.ndim == 2 else call - 1,
                            step=stamps["step_id"][j] if "step_id" in stamps else None,
                            episode=stamps["episode_id"][j]
                            if "episode_id" in stamps
                            else None,
                            values=v,
                        )
                        for j, v in enumerate(vals)
                    ]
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
                            metadata[k] = td[k].flatten()[:6].tolist()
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
            elif n.kind in ("RLGRU", "RLLSTM"):
                cell = n.inputs.get("cell")
                net = Memory(
                    n.kind[2:].lower(),
                    x.size(-1),
                    p["hidden"],
                    p["layers"],
                    None if isinstance(cell, Ref) else cell,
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

    def distribution(self, raw):
        if raw.size(-1) != self.head.width:
            raise ValueError(
                f"RLSample.actor 需要 {self.head.width} 列，实测 {raw.shape}"
            )
        if self.discrete:
            return Categorical(logits=raw)
        return TanhNormal(*Split()(raw), **self.kwargs)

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
        return Frame(self, nxt, "bootstrap").value()

    def groups(self):
        return {
            key: sum(p.numel() for p in m.parameters() if p.requires_grad)
            for key, m in self.nets.items()
        }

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

    def load_replay(self, state):
        if self.buffer is None:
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
        self.buffer.extend(valid)
        self.buffer.writer.load_state_dict(writer)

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
        return checkpoint.restore(self, path, train, comparison)

    def update(self, data, _):
        if data.ndim != 2 or any(
            k in data.keys(True) and not data[k].all()
            for k in ("valid", "mask", ("collector", "mask"))
        ):
            raise ValueError(
                "当前仅支持等长连续的 [环境,时间] 批，不能忽略 padding 或 mask"
            )
        if self.buffer is not None:
            flat = data.reshape(-1)
            self.buffer.extend(flat)
            data = self.buffer.sample(self.graph.replay.params["size"]).unsqueeze(1)
            self.record(self.graph.replay, {"sample": data["observation"]}, "learn")
        ratio = None
        sequence_check = {}
        with torch.no_grad():
            if any(
                n.kind in ("RLClip", "RLProbability", "RLGAE")
                for n in self.graph.nodes.values()
            ):
                check = Frame(self, data, "check")
                err = check.policy().log_prob(data["action"]) - data["action_log_prob"]
                ratio = (err.exp() - 1).abs().max().item()
                if not torch.isfinite(err).all() or (
                    ratio > 2e-3 and not self.graph.compare_policy
                ):
                    raise ValueError(
                        f"RLSample 旧动作概率比偏差 {ratio}，检查状态或随机层"
                    )
                if (
                    self.graph.states
                    and self.graph.inspect
                    and not self.graph.compare_policy
                ):
                    sequence_check["value"] = (
                        (check.value() - data["state_value"]).abs().max().item()
                    )
                    for (node, key), part in self.graph.states.items():
                        actual = check.state[node, key]
                        expected = data["memory_out"][..., part]
                        sequence_check[node.id + "." + key] = (
                            (actual - expected).abs().max().item()
                        )
                    for port, error in sequence_check.items():
                        if not error <= 1e-5:
                            raise ValueError(
                                f"{port} 序列重放偏差 {error}，请检查 reset、子序列初态和非确定性算子"
                            )
        rows = []
        for op in self.graph.steps:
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
                    self.record(op, {key: delta[0]}, "soft")
                    rows.append(
                        dict(id=op.id, target=node.id, tau=tau, delta=norm(delta))
                    )
                continue
            for _ in range(op.params.get("repeats", 1)):
                rows.append(self.optimize(op, data))
        result = next(row for row in reversed(rows) if "loss" in row)
        return dict(
            loss=result["loss"],
            grad_norm=result["norm"],
            grad_clip=result["clip"],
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
        for p in before:
            p.grad = None
        opt.zero_grad(set_to_none=True)
        order = ["zero_grad"]
        flags = {p: p.requires_grad for p in before}
        try:
            for p in before:
                p.requires_grad_(p in chosen)
            frame = Frame(self, data, "learn")
            loss = frame.get(op.inputs["loss"], op, "loss")
            if loss.numel() != 1 or not torch.isfinite(loss):
                raise ValueError(f"{op.id}.loss 需要有限标量")
            self.loss_device = loss.device
            if not loss.requires_grad:
                raise ValueError(f"{op.id}.loss 到所选参数没有梯度路径")
            paths = {}
            parts = frame.parts or {repr(op.inputs["loss"]): loss}
            components = [
                dict(
                    c,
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
            self.record(op, {"loss": loss}, "update")
            return dict(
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

    def evidence(self):
        return dict(
            plan=self.graph.plan,
            reads=self.reads,
            identity=self.identity,
            audit=self.graph.audit,
            offline=bool(self.graph.fixed),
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
