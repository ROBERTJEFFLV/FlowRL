"""One set of live modules for sampling, updates and evaluation."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.distributions import Categorical
from tensordict.nn import TensorDictModule
from torchrl.data import Binary, OneHot
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss


def encoder_input(image):
    """Raw byte cameras need scaling. A float transform has already set the range."""
    pixels = image.float()
    return pixels.div_(255.0) if image.dtype == torch.uint8 else pixels


def action_distribution(spec, device, *, dtype=None):
    """Resolve the same action space for standalone and canvas policies."""
    if spec.domain == "discrete":
        n = getattr(spec.space, "n", None)
        if isinstance(spec, (Binary, OneHot)) or len(spec.shape) > 1 or not isinstance(n, int) or n < 1:
            raise ValueError("Only scalar Discrete actions are supported")
        return n, Categorical, {}
    if not 1 <= len(spec.shape) <= 2 or not all(spec.shape):
        raise ValueError("Only 1D Box actions supported. Flatten via task wrapper.")
    if not hasattr(spec, "low") or not hasattr(spec, "high"):
        raise ValueError("Expected a bounded Box action space. Supply an action transform.")
    n = spec.shape[-1]
    lo, hi = (
        v.reshape(-1, n).to(device=device, dtype=dtype) for v in (spec.low, spec.high)
    )
    if not (
        torch.isfinite(lo) & torch.isfinite(hi) & (hi > lo)
        & (lo == lo[0]) & (hi == hi[0])
    ).all():
        raise ValueError("Expected finite uniform per-env Box bounds. Supply an action transform.")
    return n, TanhNormal, dict(low=lo[0], high=hi[0], event_dims=1)


def normal_params(raw):
    loc, scale = raw.chunk(2, -1)
    return loc, nn.functional.softplus(scale) + 1e-4


def make_actor(module, inputs, dist, kwargs, *extra_outputs):
    keys = ["logits"] if dist is Categorical else ["loc", "scale"]
    return ProbabilisticActor(
        module=TensorDictModule(module, in_keys=inputs, out_keys=[*keys, *extra_outputs]),
        in_keys=keys,
        out_keys=["action"],
        distribution_class=dist,
        distribution_kwargs=kwargs,
        return_log_prob=True,
        log_prob_key="action_log_prob",
    )


def mlp(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, outputs),
    )


def unique_trainable(*modules):
    return list(
        dict.fromkeys(
            p
            for m in modules
            if m is not None
            for p in m.parameters()
            if p.requires_grad
        )
    )


@dataclass(frozen=True)
class FeaturePrediction:
    """The same live encoder at t and t+1, conditioned on the sampled action."""

    source: nn.Module
    target: nn.Module
    predictor: nn.Module
    criterion: nn.Module
    weight: float = 0.1
    stop_gradient: bool = True
    learn_encoder: bool = True
    learn_predictor: bool = True

    def validate(self, cfg, encoder):
        if encoder is None or self.source is not encoder or self.target is not encoder:
            raise ValueError(
                "FlowRLAuxLoss 的 source、target 和 FlowRLRun.encoder 须连接同一个图像 encoder"
            )
        if cfg.aux_weight:
            raise ValueError("请把 FlowRLTracking.aux_weight 设为 0，再启用特征预测")
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("辅助 Loss 权重必须是正数")
        if not isinstance(
            self.criterion, (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss)
        ):
            raise ValueError("请选择 MSELoss、L1Loss、SmoothL1Loss 或 HuberLoss")
        if self.criterion.reduction not in ("mean", "sum"):
            raise ValueError("Loss.reduction 请选择 mean 或 sum")
        if not isinstance(self.predictor, nn.Module):
            raise ValueError("predictor 需连接独立预测网络")
        if set(self.predictor.parameters()).intersection(encoder.parameters()):
            raise ValueError("predictor 不可与 encoder 共享参数")
        if not (
            self.learn_encoder
            and not cfg.freeze_actor
            and unique_trainable(encoder)
            or self.learn_predictor
            and unique_trainable(self.predictor)
        ):
            raise ValueError(
                "No gradient path for auxiliary loss. 请选择可训练的预测头或编码器"
            )

    def predict(self, z, act):
        inputs = torch.cat([z, act], -1)
        width = inputs.size(-1)
        try:
            y = self.predictor(inputs.reshape(-1, width))
        except (RuntimeError, ValueError) as exc:
            raise ValueError(
                f"predictor 输入应为 {width}（特征 {z.size(-1)} + 动作 {act.size(-1)}）: {exc}"
            ) from exc
        if not torch.is_tensor(y) or y.shape != (z.numel() // z.size(-1), z.size(-1)):
            raise ValueError(f"predictor 输出应为 [N,{z.size(-1)}]，与 encoder 一致")
        return y.reshape_as(z)


class PolicyHead(nn.Module):
    """The same state transition is used in a step and in a contiguous [B,T] batch."""

    def __init__(
        self,
        cfg,
        n_in,
        n_out,
        discrete,
        custom=None,
        channels=0,
        encoder_net=None,
        image_sample=None,
    ):
        super().__init__()
        self.discrete = discrete
        self.width = n_out if discrete else 2 * n_out
        self.encoder = None
        if encoder_net is not None:
            if image_sample is None:
                raise ValueError("encoder needs an image_key")
            self.encoder = encoder_net.to(cfg.device).eval()
            with torch.no_grad():
                example = image_sample[:1]
                try:
                    out = self.encoder(encoder_input(example))
                except (ValueError, RuntimeError) as exc:
                    shape = "×".join(map(str, example.shape[1:]))
                    raise ValueError(
                        f"encoder 输入 {shape} 不兼容。打开 CNN 模型架构，用实际输入尺寸检查各层。{exc}"
                    ) from exc
            if not isinstance(out, torch.Tensor) or out.ndim != 2 or out.size(0) != 1:
                raise ValueError("encoder: output must be [N,F]. Add a Flatten layer.")
            n_in += out.shape[-1]
        elif channels:
            self.encoder = nn.Sequential(
                nn.Conv2d(channels, 16, 3, 2, 1),
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, 2, 1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            n_in += 32
        self.cell = nn.GRUCell(n_in, cfg.hidden) if cfg.model == "gru" else None
        if self.cell is not None:
            n_in = cfg.hidden
        self.feature_dim = n_in
        self.net = custom if custom is not None else mlp(n_in, cfg.hidden, self.width)

    def encode(self, raw):
        im = raw.reshape(-1, *raw.shape[-3:])
        z = self.encoder(encoder_input(im))
        return z.reshape(*raw.shape[:-3], z.shape[-1])

    def embed(self, features, memory, is_init, *pixels):
        x = features
        if self.encoder is not None:
            x = torch.cat([x, self.encode(pixels[0])], -1)
        if self.cell is not None:
            if x.ndim == 2:
                x = self.cell(x, memory.masked_fill(is_init, 0.0))
            else:
                # Start at the real rollout boundary, then recompute carry with current weights.
                h = memory[:, 0].detach()
                outputs = []
                for frame, reset in zip(x.unbind(1), is_init.unbind(1)):
                    h = self.cell(frame, h.masked_fill(reset, 0.0))
                    outputs.append(h)
                x = torch.stack(outputs, 1)
        return x

    def forward(self, features, memory, is_init, *pixels):
        x = self.embed(features, memory, is_init, *pixels)
        carry = x if self.cell is not None else memory
        out = self.net(x.reshape(-1, x.shape[-1]))
        if not isinstance(out, torch.Tensor) or out.shape != (
            x.numel() // x.shape[-1],
            self.width,
        ):
            raise ValueError(
                f"actor_net must return tensor [N,{self.width}] for this action space"
            )
        out = out.reshape(*x.shape[:-1], self.width)
        if self.discrete:
            return out, carry
        return (*normal_params(out), carry)


class CriticHead(nn.Module):
    def __init__(self, net, embed=None):
        super().__init__()
        self.net = net
        # A bound method shares the live encoder. Parameters are registered
        # only once, on the policy, including in checkpoints and Adam.
        self.embed = embed

    def forward(self, x, *state):
        if self.embed is not None:
            x = self.embed(x, *state)
        flat = x.reshape(-1, x.shape[-1])
        y = self.net(flat)
        if not isinstance(y, torch.Tensor) or y.shape != (len(flat), 1):
            raise ValueError("critic_net must return tensor [N,1]")
        return y.reshape(*x.shape[:-1], 1)


class Learner:
    def __init__(
        self,
        cfg,
        actor_dim,
        critic_dim,
        action_spec,
        actor_net=None,
        critic_net=None,
        channels=0,
        encoder_net=None,
        image_sample=None,
        prediction=None,
    ):
        self.cfg = cfg
        self.n, dist, kwargs = action_distribution(
            action_spec, cfg.device, dtype=torch.float32
        )
        self.discrete = dist is Categorical
        self.head = PolicyHead(
            cfg,
            actor_dim,
            self.n,
            self.discrete,
            actor_net,
            channels,
            encoder_net,
            image_sample,
        ).to(cfg.device)
        self.inputs = ["features", "memory", "is_init"] + (
            ["pixels"] if channels else []
        )
        self.actor = make_actor(
            self.head, self.inputs, dist, kwargs, "memory_out"
        ).to(cfg.device)
        if cfg.shared_visual:
            critic_dim = self.head.feature_dim
        self.value = ValueOperator(
            CriticHead(
                critic_net
                if critic_net is not None
                else mlp(critic_dim, cfg.hidden, 1),
                self.head.embed if cfg.shared_visual else None,
            ),
            in_keys=self.inputs if cfg.shared_visual else ["critic_features"],
            out_keys=["state_value"],
        ).to(cfg.device)
        self.actor.eval()
        self.value.eval()
        if cfg.freeze_actor:
            self.actor.requires_grad_(False)
        if cfg.freeze_critic:
            self.value.requires_grad_(False)
        self.loss = ClipPPOLoss(
            self.actor,
            self.value,
            functional=False,
            clip_epsilon=cfg.clip,
            critic_coeff=cfg.value_coef,
            entropy_coeff=cfg.entropy,
            entropy_bonus=bool(cfg.entropy),
            normalize_advantage=False,
        ).to(cfg.device)
        self.loss.set_keys(sample_log_prob="action_log_prob")
        self.aux = None
        self.prediction = prediction
        self.aux_weight = prediction.weight if prediction else cfg.aux_weight
        if prediction is not None:
            prediction.validate(cfg, encoder_net)
            self.aux = prediction.predictor.to(cfg.device).eval()
            if set(self.aux.parameters()).intersection(
                (*self.actor.parameters(), *self.value.parameters())
            ):
                raise ValueError("predictor 必须是单独的模型")
            if not prediction.learn_predictor:
                self.aux.requires_grad_(False)
            with torch.no_grad():
                z = self.head.encode(image_sample[:1])
                prediction.predict(z, z.new_zeros(1, self.n))
        elif cfg.aux_weight:
            # Action-conditioned scalar prediction. Gradients also reach the live policy head.
            self.aux = mlp(self.head.width + self.n, cfg.hidden, 1).to(cfg.device)
        self.params = unique_trainable(self.actor, self.value, self.aux)
        self.optim = torch.optim.Adam(self.params, lr=cfg.lr) if self.params else None

    @torch.no_grad()
    def check_visual_heads(self, sim):
        x = sim.bind(sim.obs, sim.goal)
        memory = x.new_zeros(
            sim.B, self.cfg.hidden if self.head.cell is not None else 1
        )
        state = (memory, x.new_ones((sim.B, 1), dtype=torch.bool), sim.image)
        for role, fn, width in (
            ("actor", self.head, self.head.width),
            ("critic", self.value.module, 1),
        ):
            try:
                fn(x, *state)
            except (ValueError, RuntimeError) as exc:
                raise ValueError(
                    f"{role} 需要 {self.head.feature_dim} → {width}。请检查网络和动作数。{exc}"
                ) from exc

    def optimizer_names(self):
        names = {}
        for group, net in (
            ("actor", self.actor),
            ("critic", self.value),
            ("aux", self.aux),
        ):
            if net is not None:
                for name, p in net.named_parameters():
                    names.setdefault(p, f"{group}.{name}")
        return [names[p] for p in self.params]

    def aux_loss(self, batch):
        if self.discrete:
            act = nn.functional.one_hot(batch["action"], self.n).float()
        else:
            act = batch["action"]
        spec = self.prediction
        if spec is not None:
            with torch.set_grad_enabled(spec.learn_encoder):
                source = self.head.encode(batch["pixels"])
            pred = spec.predict(source, act)
            with torch.set_grad_enabled(spec.learn_encoder and not spec.stop_gradient):
                target = self.head.encode(batch["next", "pixels"])
            if spec.stop_gradient:
                target = target.detach()
            self.aux_info = dict(
                criterion=type(spec.criterion).__name__,
                reduction=spec.criterion.reduction,
                weight=spec.weight,
                target_shape=list(target.shape),
                input_width=source.size(-1) + act.size(-1),
                source_grad=source.requires_grad,
                target_grad=target.requires_grad,
                stop_gradient=spec.stop_gradient,
                predictor_grad=bool(unique_trainable(self.aux)),
            )
            result = spec.criterion(pred, target)
            if not result.requires_grad or not torch.isfinite(result):
                raise ValueError("辅助 Loss 不是有限的可微标量，请检查预测头和梯度选项")
            return result
        raw = self.head(*(batch[k] for k in self.inputs))
        pred = self.aux(torch.cat([*raw[:-1], act], -1))
        mask = batch["valid_next"]
        return (pred - batch["actual"].detach()).masked_fill(
            ~mask, 0
        ).square().sum() / mask.sum().clamp_min(1)

    def check_ratio(self, batch):
        with torch.no_grad():
            replay = batch.select(*self.inputs).clone()
            dist = self.actor.get_dist(replay)
            diff = dist.log_prob(batch["action"]) - batch["action_log_prob"]
            err = (diff.exp() - 1).abs().max().item()
            if self.cfg.inspect_updates and self.head.cell is not None:
                self.sequence = self.compare_sequence(batch, replay["memory_out"])
        if not 0 <= err < 0.002:
            raise ValueError(
                f"PPO initial ratio error {err:.5g}. Check policy state, shapes, and action transforms."
            )
        return err

    def compare_sequence(self, batch, replay):
        # Live step-by-step states vs. the actual batched PPO pass, before Adam.
        memory, carry = batch["memory"], batch["memory_out"]
        init = batch["is_init"]
        done = batch["next", "done"]
        expected = carry[:, :-1].masked_fill(done[:, :-1], 0)
        if not (
            torch.equal(init, batch["step_id"] == 0)
            and torch.equal(init[:, 1:], done[:, :-1])
            and torch.equal(
                batch["step_id"][:, 1:],
                (batch["step_id"][:, :-1] + 1).masked_fill(done[:, :-1], 0),
            )
            and torch.equal(
                batch["episode_id"][:, 1:],
                batch["episode_id"][:, :-1] + done[:, :-1].long(),
            )
        ):
            raise ValueError(
                "GRU sequence is discontinuous at an episode or time boundary"
            )
        error = (
            (memory[:, 1:] - expected).abs().max().item() if memory.size(1) > 1 else 0.0
        )
        if error or memory.masked_select(init).count_nonzero():
            raise ValueError("GRU hidden state was lost or carried across reset")
        zero = self.head.embed(
            batch["features"],
            memory,
            torch.ones_like(init),
            *(batch[k] for k in self.inputs[3:]),
        )
        delta = (zero - carry).abs().amax(-1)
        rows = [
            dict(
                episode=batch["episode_id"][0, i].item(),
                step=batch["step_id"][0, i].item(),
                reset=init[0, i].item(),
                in_norm=memory[0, i].norm().item(),
                out_norm=carry[0, i].norm().item(),
                zero_delta=delta[0, i].item(),
            )
            for i in range(min(memory.size(1), 16))
        ]
        return dict(
            batch_error=(replay - carry).abs().max().item(),
            carry_error=error,
            zero_memory_delta=delta.max().item(),
            rows=rows,
            shape=list(memory.shape),
            detached=not memory.requires_grad,
        )

    def inspect_paths(self, losses):
        groups = {
            "encoder": self.head.encoder,
            "gru": self.head.cell,
            "actor": self.head.net,
            "critic": self.value.module.net,
            "aux": self.aux,
        }
        groups = {k: list(v.parameters()) for k, v in groups.items() if v is not None}
        paths = {name: {} for name in groups}
        for label, loss in losses.items():
            if not loss.requires_grad:
                continue
            grads = torch.autograd.grad(
                loss, self.params, allow_unused=True, retain_graph=True
            )
            route = {p: grad for p, grad in zip(self.params, grads) if grad is not None}
            for name, ps in groups.items():
                norms = [route[p].detach().norm() for p in ps if p in route]
                if norms:
                    paths[name][label] = torch.stack(norms).norm().item()
        return groups, paths

    def update(self, batch, loss_fn=None):
        if self.optim is None:
            raise ValueError("No trainable parameters")
        ratio_error = self.check_ratio(batch)
        advantage = batch["advantage"]
        batch["advantage"] = (advantage - advantage.mean()) / advantage.std(
            correction=0
        ).clamp_min(1e-6)
        for epoch in range(self.cfg.epochs):
            self.optim.zero_grad(set_to_none=True)
            terms = self.loss(batch)
            losses = {k: v for k, v in terms.items() if k.startswith("loss_")}
            total = sum(losses.values())
            if self.aux is not None:
                extra = self.aux_loss(batch)
                losses["aux"] = self.aux_weight * extra
                total = total + losses["aux"]
            if loss_fn is not None:
                custom = loss_fn(
                    dict(
                        batch=batch,
                        terms=terms,
                        actor=self.head.net,
                        critic=self.value.module.net,
                        loss=total,
                        policy=self.head,
                    )
                )
                if (
                    not isinstance(custom, torch.Tensor)
                    or custom.ndim
                    or not custom.requires_grad
                ):
                    raise ValueError(
                        "loss_fn must return a differentiable scalar. Use reward_fn for recorded errors."
                    )
                if custom.device != batch["action"].device:
                    raise ValueError(
                        "loss_fn must return its scalar on the policy device"
                    )
                if not any(
                    g is not None
                    for g in torch.autograd.grad(
                        custom, self.params, allow_unused=True, retain_graph=True
                    )
                ):
                    raise ValueError("Custom loss has no path to trainable parameters")
                total = total + custom
                losses["custom"] = custom
            self.loss_device = total.device
            if total.device != batch["action"].device:
                raise RuntimeError(
                    "PPO loss and sampled actions are on different devices"
                )
            if not total.requires_grad or not torch.isfinite(total):
                raise FloatingPointError("Loss is not differentiable or is not finite")
            last = epoch == self.cfg.epochs - 1
            if last and loss_fn is not None:
                # The callback may return a view into a parameter mutated by Adam.
                custom_value = custom.item()
            inspect = self.cfg.inspect_updates and last
            if inspect:
                groups, paths = self.inspect_paths(losses)
                before = {p: p.detach().clone() for p in self.params}
            total.backward()
            norm = nn.utils.clip_grad_norm_(
                self.params, self.cfg.grad_clip, error_if_nonfinite=True
            )
            self.optim.step()
            if inspect:
                gradients = {}
                for name, ps in groups.items():
                    live = [p for p in ps if p in before]
                    gradients[name] = dict(
                        trainable=sum(p.numel() for p in live),
                        frozen=sum(p.numel() for p in ps if not p.requires_grad),
                        unused=sum(p.numel() for p in live if p.grad is None),
                        paths=paths[name],
                        norm=sum(
                            p.grad.norm().item() ** 2
                            for p in live
                            if p.grad is not None
                        )
                        ** 0.5,
                        change=sum(
                            (p.detach() - before[p]).norm().item() ** 2 for p in live
                        )
                        ** 0.5,
                    )
        stats = {
            "loss": total.detach().item(),
            "grad_norm": norm.item(),
            "ratio_error": ratio_error,
        }
        stats.update(
            {k: v.detach().item() for k, v in terms.items() if k.startswith("loss_")}
        )
        if self.aux is not None:
            stats["aux_loss"] = extra.detach().item()
            if self.prediction is not None:
                stats["auxiliary"] = self.aux_info
                stats["weighted_aux"] = self.aux_weight * stats["aux_loss"]
        if self.cfg.inspect_updates:
            params = [p for g in self.optim.param_groups for p in g["params"]]
            stats.update(
                gradients=gradients,
                optimizer_unique=len(params) == len(set(params)),
                grad_clip=self.cfg.grad_clip,
            )
            if self.head.cell is not None:
                stats["sequence"] = self.sequence
        if loss_fn is not None:
            stats["custom_loss"] = custom_value
        return stats
