"""Single entry point shared by CodefyUI, Python applications and the CLI."""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import random
import resource
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from .config import Config
from .hardware import check_device, cuda_image_precision, verify_placement
from .models import FeaturePrediction, Learner, encoder_input
from .rewards import breakdown
from .rollout import Sampler, make_env
from .signals import TargetSource


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def versions():
    out = {"python": sys.version.split()[0]}
    for name in (
        "torch",
        "torchvision",
        "torchrl",
        "tensordict",
        "numpy",
        "gymnasium",
        "mujoco",
        "isaaclab",
        "newton",
        "warp-lang",
    ):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    return out


def image_binding(image, key, shared):
    if image is None:
        return None
    x = encoder_input(image)
    return dict(
        key=key,
        shape=list(image.shape),
        dtype=str(image.dtype),
        minimum=image.min().item(),
        maximum=image.max().item(),
        mean=image.float().mean().item(),
        consumer="actor+critic" if shared else "actor",
        encoder_transform="÷ 255" if image.dtype == torch.uint8 else "preserve range",
        encoder_dtype=str(x.dtype),
        encoder_minimum=x.min().item(),
        encoder_maximum=x.max().item(),
        encoder_mean=x.mean().item(),
    )


def snapshot(path, learner, config, update):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "format": 1,
            "config": asdict(config),
            "update": update,
            "actor": learner.actor.state_dict(),
            "critic": learner.value.state_dict(),
            "aux": learner.aux.state_dict() if learner.aux is not None else None,
            "optimizer": learner.optim.state_dict() if learner.optim else None,
            "optimizer_names": learner.optimizer_names(),
            "aux_kind": "feature"
            if learner.prediction
            else "scalar"
            if learner.aux
            else None,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(config.device)
            if config.device.startswith("cuda")
            else None,
        },
        tmp,
    )
    tmp.replace(path)


def restore(path, learner, cfg, train):
    # Restore parameters into modules built from code, never deserialize a model object.
    ck = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if ck["format"] != 1:
        raise ValueError("Unsupported FlowRL checkpoint format")
    if cfg.backend == "window" and ck["config"]["backend"] == "window":
        from adapters.window import WindowOptions

        saved = WindowOptions.model_validate_json(ck["config"]["window"])
        active = WindowOptions.model_validate_json(cfg.window)
        if list(saved.actions.items()) != list(active.actions.items()):
            raise ValueError(
                "检查点动作顺序、名称或键位与当前动作映射不匹配，请还原映射或清空 checkpoint"
            )
        for key in ("width", "height", "gray", "divisor", "crop"):
            if getattr(saved, key) != getattr(active, key):
                raise ValueError(
                    f"检查点图像设置 {key} 不匹配，请还原窗口设置或清空 checkpoint"
                )
    for key in (
        "env_id",
        "backend",
        "obs_key",
        "critic_key",
        "image_key",
        "include_target",
        "model",
        "hidden",
    ):
        if ck["config"][key] != getattr(cfg, key):
            raise ValueError(
                f"Checkpoint configuration mismatch at {key}: {ck['config'][key]!r}"
            )
    if cfg.shared_visual != ck["config"].get("shared_visual", False):
        raise ValueError("Checkpoint configuration mismatch at shared_visual")
    if (
        train
        and ck.get("optimizer_names", learner.optimizer_names())
        != learner.optimizer_names()
    ):
        raise ValueError(
            "优化器参数组与检查点不匹配，请还原冻结设置和模型或清空 checkpoint"
        )
    legacy_kind = "scalar" if ck["config"].get("aux_weight") else "feature"
    if learner.aux is not None and ck.get("aux_kind", legacy_kind) != (
        "feature" if learner.prediction else "scalar"
    ):
        raise ValueError("辅助预测任务与检查点不匹配")
    groups = (("actor", learner.actor), ("critic", learner.value), ("aux", learner.aux))
    for name, net in groups:
        if net is None:
            continue
        expected, saved = net.state_dict(), ck[name]
        if (
            saved is None
            or expected.keys() != saved.keys()
            or any(t.shape != saved[k].shape for k, t in expected.items())
        ):
            raise ValueError(
                f"Checkpoint mismatch at {name}，层或参数尺寸不兼容，请还原模型或清空 checkpoint"
            )
    for name, net in groups:
        if net is not None:
            net.load_state_dict(ck[name])
    if train:
        if learner.optim is None:
            raise ValueError("All parameters frozen")
        learner.optim.load_state_dict(ck["optimizer"])
        for group in learner.optim.param_groups:
            group["lr"] = cfg.lr
        torch.set_rng_state(ck["torch_rng"])
        if cfg.device.startswith("cuda") and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], cfg.device)
    return ck["update"]


def summary(batch):
    done = batch["next", "done"]
    valid = batch["valid_next"]
    finished = batch["return_so_far"][done]
    return dict(
        frames=done.numel(),
        episodes=int(done.sum()),
        mean_return=finished.mean().item() if finished.numel() else None,
        env_reward=batch["env_reward"].mean().item(),
        reward=batch["next", "reward"].mean().item(),
        mae=(batch["actual"] - batch["goal"]).abs()[valid].mean().item()
        if valid.any()
        else None,
        tracking=batch["tracking"][valid].mean().item() if valid.any() else None,
        truncated=int(batch["next", "truncated"].sum()),
        terminated=int(batch["next", "terminated"].sum()),
    )


def preview(batch, i=0, b=0):
    row = batch[b, i]

    def show(t):
        return (
            t.detach().flatten()[:64].cpu().tolist()
            if torch.isfinite(t).all()
            else None
        )

    return {
        "env_index": b,
        "step": row["step_id"].item(),
        "episode": row["episode_id"].item(),
        "time_s": row["time_s"].item(),
        **{
            k: row[k].item()
            for k in ("reference_s", "past_end", "seq", "sent_ns", "received_ns")
            if k in row
        },
        "observation": show(row["observation"]),
        "target": row["goal"].item(),
        "action": show(row["action"]),
        "value": row["state_value"].item(),
        "log_prob": row["action_log_prob"].item(),
        "next_observation": show(row["next", "observation"]),
        "actual": row["actual"].item() if row["valid_next"].item() else None,
        "env_reward": row["env_reward"].item(),
        "reward": row["next", "reward"].item(),
        "terms": breakdown(row["reward_terms"]) if "reward_terms" in row else {},
        "tracking": row["tracking"].item() if row["valid_next"].item() else None,
        "terminated": row["next", "terminated"].item(),
        "truncated": row["next", "truncated"].item(),
    }


def run(
    cfg: Config,
    mode="train",
    actor_net=None,
    critic_net=None,
    reward_fn=None,
    loss_fn=None,
    progress=None,
    cancelled=None,
    env_factory=None,
    encoder_net=None,
    prediction=None,
):
    cfg.validate()
    if isinstance(loss_fn, torch.nn.modules.loss._Loss):
        raise ValueError(
            "Loss 需要预测和目标，请接 FlowRLAuxLoss.criterion。loss_fn 接收 PythonScript 回调。"
        )
    if prediction is not None:
        if not isinstance(prediction, FeaturePrediction):
            raise ValueError("auxiliary 请连接 FlowRLAuxLoss")
        prediction.validate(cfg, encoder_net)
    if mode not in ("preview", "train", "eval"):
        raise ValueError(f"Unknown mode {mode}")
    if mode == "train" and cfg.steps * cfg.num_envs < 2:
        raise ValueError("Need >=2 steps for PPO normalization")
    if mode == "eval" and not cfg.checkpoint and actor_net is None:
        raise ValueError("eval requires --checkpoint or an actor_net")
    if mode == "eval" and not cfg.eval_steps:
        raise ValueError("eval_steps must be positive")
    hardware = check_device(cfg.device)
    cfg = replace(cfg, device=hardware["device"])
    scope = (
        torch.cuda.device(cfg.device)
        if cfg.device.startswith("cuda")
        else nullcontext()
    )
    precision = (
        cuda_image_precision()
        if cfg.device.startswith("cuda") and cfg.image_key
        else nullcontext()
    )
    with scope, precision as conv_fp32:
        if conv_fp32 is not None:
            hardware["cudnn_conv_fp32"] = conv_fp32
        return _run(
            cfg,
            hardware,
            mode,
            actor_net,
            critic_net,
            reward_fn,
            loss_fn,
            progress,
            cancelled,
            env_factory,
            encoder_net,
            prediction,
        )


def _run(
    cfg,
    hardware,
    mode,
    actor_net,
    critic_net,
    reward_fn,
    loss_fn,
    progress,
    cancelled,
    env_factory,
    encoder_net,
    prediction,
):
    base = Path(cfg.output).expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = base / (stamp + "-" + uuid4().hex[:8])
    dest.mkdir(parents=True)
    report = dict(
        run_dir=str(dest),
        mode=mode,
        versions=versions(),
        hardware=hardware,
        status="starting",
        checkpoint="",
        config=asdict(cfg),
        history=[],
        evaluation={},
        sample={},
        resume="new_episode",
    )
    if cfg.backend == "isaac":
        report["isaac_options"] = {
            k: os.getenv(k)
            for k in (
                "FLOWRL_ISAAC_LOCAL_CARTPOLE",
                "FLOWRL_ISAAC_PHYSICS",
                "FLOWRL_ISAAC_CLIP",
            )
        }
    write(dest / "config.json", asdict(cfg))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed % (2**32))
    torch.manual_seed(cfg.seed)
    env = None
    source = None
    external = [m for m in (actor_net, critic_net, encoder_net) if m is not None]
    if prediction:
        external.append(prediction.predictor)
    original_flags = {p: p.requires_grad for m in external for p in m.parameters()}
    original_mode = {mod: mod.training for m in external for mod in m.modules()}
    try:
        if cfg.source == "csv":
            shutil.copyfile(Path(cfg.csv_path).expanduser(), dest / "targets.csv")
        env = (env_factory or make_env)(cfg)
        if cfg.backend == "window":
            env.cancelled = cancelled
        report["physics"] = vars(env).get("flowrl_physics")
        if report["physics"] is None and cfg.backend == "gym" and env_factory is None:
            report["physics"] = {
                "backend": "Gymnasium",
                "device": "cpu",
                "note": "Standard Gymnasium and MuJoCo dynamics run on CPU. CUDA accelerates the neural network only.",
            }
        source = TargetSource(cfg)
        if cfg.source == "udp":
            source.record_to(dest / "udp_samples.csv")
        sim = Sampler(
            env,
            cfg,
            source,
            reward_fn,
            seed=cfg.seed + 10000 if mode == "eval" else cfg.seed,
        )
        if cfg.backend == "window":
            report["transitions"] = sim.transitions
        policy = Learner(
            cfg,
            sim.actor_dim,
            sim.critic_dim,
            env.action_spec,
            actor_net,
            critic_net,
            sim.channels,
            encoder_net,
            sim.image,
            prediction,
        )
        if cfg.backend == "window":
            policy.check_visual_heads(sim)
        offset = (
            restore(cfg.checkpoint, policy, cfg, mode == "train")
            if cfg.checkpoint
            else 0
        )
        report["restored_update"] = offset
        if cfg.backend == "window":
            sim.reset(cfg.seed + 10000 if mode == "eval" else cfg.seed)
        modules = [m for m in (policy.actor, policy.value, policy.aux) if m is not None]
        hardware["parameter_devices"] = verify_placement(
            (p for m in modules for p in m.parameters()),
            cfg.device,
            "network parameters",
        )
        hardware["loss_buffer_devices"] = verify_placement(
            policy.loss.buffers(), cfg.device, "PPO buffers"
        )
        hardware["observation_device"] = str(sim.obs.device)
        if sim.image is not None:
            hardware["image_device"] = str(sim.image.device)
        hardware["gradient_devices"] = []
        report.update(
            status="running",
            source=source.info,
            control_dt=sim.dt,
            eval_seed=cfg.seed + 10000,
            actor_inputs=policy.head.feature_dim
            if cfg.shared_visual
            else sim.actor_dim,
            critic_inputs=policy.head.feature_dim
            if cfg.shared_visual
            else sim.critic_dim,
            distribution="Categorical" if policy.discrete else "TanhNormal",
            raw_actor_outputs=policy.head.width,
            trainable=sum(p.numel() for p in policy.params),
            action_spec=str(env.action_spec),
            image_channels=sim.channels,
            sample_limit="first 64 values per vector",
        )
        report["bindings"] = {
            "observation": dict(
                key=cfg.obs_key,
                shape=list(sim.obs.shape),
                consumer="reward" if cfg.shared_visual else "actor",
                dtype=str(sim.obs.dtype),
            ),
            "critic": dict(
                key=cfg.critic_key or cfg.obs_key,
                shape=list(sim.critic.shape),
                consumer="reward" if cfg.shared_visual else "critic",
            ),
            "image": image_binding(sim.image, cfg.image_key, cfg.shared_visual),
            "target": dict(
                shape=list(sim.goal.shape),
                sample="before_action",
                unit=source.info["unit"],
                policy_input=cfg.include_target,
                reward_mode=cfg.reward_mode,
            ),
            "actual": dict(
                key=cfg.obs_key, index=cfg.index, sample="after_action_before_reset"
            ),
            "custom_reward": reward_fn is not None,
            "custom_loss": loss_fn is not None,
            "feature_prediction": prediction is not None,
        }
        report["trainable_groups"] = {
            k: sum(p.numel() for p in net.parameters() if p.requires_grad)
            for k, net in [
                ("actor", policy.actor),
                ("critic", policy.value),
                ("aux", policy.aux),
            ]
            if net is not None
        }
        if sim.image is not None and (
            sim.image.dtype == torch.uint8 or cfg.backend == "window"
        ):
            from PIL import Image

            img = sim.image[0].permute(1, 2, 0).cpu().numpy()
            if cfg.backend == "window":
                img = np.rint(img * env.options.divisor).clip(0, 255).astype(np.uint8)
            frame = Image.fromarray(img[:, :, 0] if img.shape[2] == 1 else img)
            frame.thumbnail((512, 512))
            frame.save(dest / "first_frame.png")
            report["first_frame"] = "first_frame.png"
        if mode == "preview":
            data = sim.collect(policy, 1, True, cancelled)
            report["sample"] = preview(data)
        elif mode == "train":
            for i in range(1, cfg.updates + 1):
                start = time.perf_counter()
                if sim.realtime and i > 1:
                    sim.reset(cfg.seed, new_series=False)
                data = sim.collect(policy, cfg.steps, False, cancelled)
                if i == 1:
                    report["sample"] = preview(data)
                metrics = summary(data)
                sampled = time.perf_counter()
                if cancelled and cancelled():
                    raise InterruptedError("Cancelled before update")
                stats = policy.update(data, loss_fn)
                if i == 1:
                    hardware["gradient_devices"] = verify_placement(
                        (p.grad for p in policy.params),
                        cfg.device,
                        "training gradients",
                    )
                    hardware["loss_device"] = str(policy.loss_device)
                    if not hardware["gradient_devices"]:
                        raise RuntimeError("No training gradients after PPO update")
                stats.update(
                    metrics,
                    update=offset + i,
                    sample_seconds=sampled - start,
                    update_seconds=time.perf_counter() - sampled,
                    sample_fps=metrics["frames"] / (sampled - start),
                )
                report["history"].append(stats)
                snapshot(dest / "latest.pt", policy, cfg, offset + i)
                report["checkpoint"] = str(dest / "latest.pt")
                with (dest / "metrics.jsonl").open("a", encoding="utf8") as f:
                    print(json.dumps(stats, allow_nan=False), file=f)
                if i == 1 or i == cfg.updates:
                    write(
                        dest / f"trace_{i}.json",
                        [preview(data, t) for t in range(min(cfg.steps, 16))],
                    )
                if progress:
                    progress(dict(stats))
                del data
            if cfg.eval_steps:
                sim.reset(cfg.seed + 10000)
        if mode != "preview" and cfg.eval_steps:
            ev = sim.collect(policy, cfg.eval_steps, True, cancelled)
            report["evaluation"] = summary(ev)
            report["evaluation"]["sample"] = preview(ev)
            if mode == "eval":
                report["sample"] = preview(ev)
                report["checkpoint"] = (
                    str(Path(cfg.checkpoint).expanduser().resolve())
                    if cfg.checkpoint
                    else ""
                )
        report["process_peak_rss_mib"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )
        if cfg.device.startswith("cuda"):
            report["process_peak_cuda_mib"] = (
                torch.cuda.max_memory_allocated(cfg.device) / 2**20
            )
        report["status"] = "completed"
        write(dest / "report.json", report)
        return report
    except Exception as exc:
        report.update(
            status="cancelled" if isinstance(exc, InterruptedError) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        write(dest / "report.json", report)
        raise
    finally:
        try:
            for p, enabled in original_flags.items():
                p.requires_grad_(enabled)
            for layer, training in original_mode.items():
                layer.training = training
            if source is not None:
                source.close()
        finally:
            if env is not None and not getattr(env, "is_closed", False):
                env.close()
