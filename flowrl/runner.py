"""Single entry point shared by CodefyUI, Python applications and the CLI."""

from __future__ import annotations

import csv
import importlib.metadata as md
import json
import os
import random
import resource
import shutil
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from .config import Config
from .checkpoint import check_optimizer, check_torch_rng, compatible_weights, window_fields
from .hardware import check_device, cuda_image_precision, verify_placement
from .models import FeaturePrediction, Learner, encoder_input
from .rewards import breakdown, resolve_reward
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
        "ale-py",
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


def snapshot(path, learner, config, update, observation_id=None):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "format": 1,
            "config": asdict(config),
            "observation_fn": observation_id,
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


def restore(path, learner, cfg, train, observation_id=None):
    # Restore parameters into modules built from code, never deserialize a model object.
    ck = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("format") != 1:
        raise ValueError("Unsupported FlowRL checkpoint format")
    if type(ck.get("update")) is not int or ck["update"] < 0:
        raise ValueError("checkpoint 更新版本无效")
    if ck.get("observation_fn") != observation_id:
        raise ValueError("checkpoint 的 observation_fn 不匹配，请还原观测预处理")
    if cfg.backend == "window" and ck["config"]["backend"] == "window":
        saved = window_fields(ck["config"]["window"])
        current = window_fields(cfg.window)
        if saved["actions"] != current["actions"]:
            raise ValueError(
                "检查点动作顺序、名称或键位与当前动作映射不匹配，请还原映射或清空 checkpoint"
            )
        for key in sorted((saved.keys() | current.keys()) - {"actions"}):
            if saved.get(key) != current.get(key):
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
    if train:
        if learner.optim is None:
            raise ValueError("All parameters frozen")
        if "optimizer_names" in ck and ck["optimizer_names"] != learner.optimizer_names():
            raise ValueError(
                "优化器参数组与检查点不匹配，请还原冻结设置和模型或清空 checkpoint"
            )
        check_optimizer("Adam", learner.optim, ck.get("optimizer"), override_lr=True)
        check_torch_rng(ck.get("torch_rng"), ck.get("cuda_rng"), cfg.device)
    legacy_kind = "scalar" if ck["config"].get("aux_weight") else "feature"
    if learner.aux is not None and ck.get("aux_kind", legacy_kind) != (
        "feature" if learner.prediction else "scalar"
    ):
        raise ValueError("辅助预测任务与检查点不匹配")
    groups = (("actor", learner.actor), ("critic", learner.value), ("aux", learner.aux))
    for name, net in groups:
        if net is not None and not compatible_weights(name, net, ck.get(name)):
            raise ValueError(
                f"Checkpoint mismatch at {name}，层、参数尺寸或类型不兼容，请还原模型或清空 checkpoint"
            )
    for name, net in groups:
        if net is not None:
            net.load_state_dict(ck[name])
    if train:
        learner.optim.load_state_dict(ck["optimizer"])
        for group in learner.optim.param_groups:
            group["lr"] = cfg.lr
        torch.set_rng_state(ck["torch_rng"])
        if cfg.device.startswith("cuda") and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], cfg.device)
    return ck["update"]


_SUMMARY_FIELDS = (
    "env_reward", "valid_next", "return_so_far", "actual", "goal", "tracking",
    ("next", "reward"), ("next", "done"), ("next", "truncated"), ("next", "terminated"),
)


def summary(batch):
    if "_flowrl_valid" in batch:
        # Index only metric columns, never the image and recurrent state buffers.
        batch = batch.select(*_SUMMARY_FIELDS)[batch["_flowrl_valid"].nonzero(as_tuple=True)]
    done = batch["next", "done"]
    valid = batch["valid_next"]
    finished = batch["return_so_far"][done]
    tracking = batch["tracking"][valid]
    return dict(
        frames=done.numel(),
        episodes=finished.numel(),
        mean_return=finished.mean().item() if finished.numel() else None,
        env_reward=batch["env_reward"].mean().item(),
        reward=batch["next", "reward"].mean().item(),
        mae=(batch["actual"] - batch["goal"]).abs()[valid].mean().item()
        if tracking.numel()
        else None,
        tracking=tracking.mean().item() if tracking.numel() else None,
        truncated=int(batch["next", "truncated"].sum()),
        terminated=int(batch["next", "terminated"].sum()),
    )


def evaluate(sim, policy, cfg, dest, cancelled, camera, progress):
    """Keep the live state between chunks. Do not retain entire games on the GPU."""
    parts = []
    sample = None
    scores = []
    score = 0.0
    counts = [0] * policy.head.width if policy.discrete else []
    log = cfg.num_envs == 1 and (policy.discrete or cfg.eval_score_goal > 0)
    goal_step = None
    goal_score = None
    chunk = 64 if cfg.eval_score_goal else 256
    with (
        open(dest / "evaluation.csv", "w", newline="") if log else nullcontext()
    ) as stream:
        if log:
            writer = csv.writer(stream)
            writer.writerow(
                (
                    "episode",
                    "step",
                    "action",
                    "env_reward",
                    "motion_proxy" if cfg.backend == "window" else "score",
                    "reward",
                    "terminated",
                    "truncated",
                )
            )
        for offset in range(0, cfg.eval_steps, chunk):
            batch = sim.collect(
                policy, min(chunk, cfg.eval_steps - offset), True, cancelled
            )
            if sample is None:
                sample = preview(batch)
                # Independent multi-step checks need held-out transitions, not training data.
                if (
                    hasattr(policy, "graph")
                    and policy.graph.audit == "full"
                    and not policy.discrete
                ):
                    keys = [
                        "observation",
                        "action",
                        ("next", "observation"),
                        ("next", "done"),
                        "valid_next",
                    ]
                    torch.save(
                        batch[:1, :128].select(*keys).cpu().to_dict(),
                        dest / "evaluation_batch.pt",
                    )
            part = batch.select(*_SUMMARY_FIELDS).cpu()
            parts.append(part)
            if log:
                actions = batch["action"][0].tolist()
                # Read each column once. Indexing a TensorDict per step builds
                # thousands of short-lived views during long evaluations.
                end = part["next"]
                rows = zip(
                    actions,
                    part["env_reward"].flatten().tolist(),
                    *(end[k].flatten().tolist() for k in ("reward", "terminated", "truncated", "done")),
                    strict=True,
                )
                for i, (action, raw, reward, term, trunc, done) in enumerate(rows, offset):
                    if policy.discrete:
                        counts[action] += 1
                    score += raw
                    if goal_step is None and 0 < cfg.eval_score_goal <= score:
                        goal_step, goal_score = i + 1, score
                    writer.writerow(
                        (len(scores), i, action, raw, score, reward, int(term), int(trunc))
                    )
                    if done:
                        scores.append(score)
                        score = 0.0
                stream.flush()
                if progress and cfg.arcade and offset % 256 == 0:
                    progress(dict(eval_step=offset + len(actions), score=score))
            if goal_step:
                break
            if cfg.eval_one_episode and part["next", "done"].any():
                break
    metrics = summary(torch.cat(parts, dim=1))
    metrics["sample"] = sample
    if log:
        metrics.update(
            best_score=max(scores, default=None),
            partial_score=None if done else score,
            mean_score=sum(scores) / len(scores) if scores else None,
            action_counts=counts,
            trace="evaluation.csv",
        )
        if cfg.backend == "window":
            # Pixel differences cannot certify a game score or a win.
            for key in ("best_score", "partial_score", "mean_score"):
                metrics["proxy_" + key] = metrics[key]
                metrics[key] = None
            metrics["score_metric"] = "motion_proxy"
        if cfg.eval_score_goal:
            metrics.update(
                score_goal=cfg.eval_score_goal,
                goal_step=goal_step,
                goal_score=goal_score,
                goal_reached=goal_step is not None,
            )
        if camera is not None:
            from PIL import Image

            frame = Image.fromarray(camera.last_step_frame)
            frame.thumbnail((512, 512))
            frame.save(dest / "evaluation.png")
            metrics["last_frame"] = "evaluation.png"
    return metrics


def preview(batch, i=0, b=0):
    row = batch[b, i]
    valid = row["valid_next"].item()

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
        "actual": row["actual"].item() if valid else None,
        "env_reward": row["env_reward"].item(),
        "reward": row["next", "reward"].item(),
        "terms": breakdown(row["reward_terms"]) if "reward_terms" in row else {},
        "tracking": row["tracking"].item() if valid else None,
        "terminated": row["next", "terminated"].item(),
        "truncated": row["next", "truncated"].item(),
    }


@contextmanager
def _comparison_rng():
    """A backward-only diagnostic must not consume the next training draw."""
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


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
    observation_fn=None,
    graph=None,
):
    cfg, reward_fn = resolve_reward(cfg, reward_fn)
    if graph:
        cfg = replace(
            cfg,
            steps=graph.sample.params.get("steps", cfg.steps),
            updates=graph.sample.params.get("updates", cfg.updates),
            include_target=False,
        )
        if graph.restore_mode != "strict" and (not cfg.checkpoint or graph.fixed):
            raise ValueError("请选择待迁移的 checkpoint 并清空固定批，或恢复 strict")
        if graph.fixed and cfg.checkpoint:
            raise ValueError("固定批使用配套 initial.pt，请清空 checkpoint")
        if graph.fixed and cfg.updates != 1:
            raise ValueError("固定批仅可读取一次，请将 RLSample.updates 设置为 1")
        if graph.fixed and mode != "train":
            raise ValueError("固定批仅供 train 或仅反向检查")
    if observation_fn is not None:
        if cfg.backend != "gym" or cfg.image_key or cfg.shared_visual or env_factory:
            raise ValueError(
                "observation_fn 需要 Gym 画面。请清空 image_key 并关闭 shared_visual"
            )
        env_factory = partial(make_env, observation_fn=observation_fn)
    elif cfg.arcade and not cfg.image_key:
        cfg = replace(cfg, image_key="pixels", shared_visual=True, include_target=False)
    if graph and graph.fixed and cfg.backend == "window":
        # Only a paired capture may override the editor's single-window count.
        batch = Path(graph.fixed).expanduser()
        manifest = batch.with_name("manifest.json")
        if manifest.is_file():
            from .checkpoint import artifact_id

            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("mode") == "offline_window_join":
                shape = meta.get("shape")
                if (
                    not isinstance(shape, list)
                    or len(shape) != 2
                    or type(shape[0]) is not int
                    or shape[0] < 2
                    or shape[1] != cfg.steps
                    or meta.get("identity") != artifact_id(batch.with_name("initial.pt"), batch)
                ):
                    raise ValueError("合批 manifest 与环境数、步数或批次文件不一致")
                cfg = replace(cfg, num_envs=shape[0])
    cfg.validate(offline=bool(graph and graph.fixed))
    if (
        cfg.backend == "window"
        and cfg.eval_score_goal
        and cfg.eval_steps
        and mode != "preview"
        and not (graph and graph.fixed)
    ):
        raise ValueError("窗口只有视觉代理信号，无法确认游戏得分。请关闭 eval_score_goal")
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
    if (
        mode == "train"
        and cfg.steps * cfg.num_envs < 2
        and (not graph or any(n.kind == "RLClip" for n in graph.nodes.values()))
    ):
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
    preserve = (
        _comparison_rng()
        if graph
        and (graph.fixed or mode == "eval" or graph.restore_mode == "transfer_preview")
        else nullcontext()
    )
    with preserve, scope, precision as conv_fp32:
        if conv_fp32 is not None:
            hardware["cudnn_conv_fp32"] = conv_fp32
        from .checkpoint import observation_signature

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
            graph,
            observation_signature(observation_fn),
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
    graph,
    observation_id=None,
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
        offline = bool(graph and graph.fixed)
        report["engine"] = "explicit" if graph else "legacy"
        if offline:
            from .checkpoint import offline_inputs

            sim, fixed_data = offline_inputs(cfg, graph, reward_fn, observation_id)
            report["physics"] = {"backend": "recorded batch", "device": "offline"}
        else:
            if cfg.source == "csv":
                shutil.copyfile(Path(cfg.csv_path).expanduser(), dest / "targets.csv")
            env = (env_factory or make_env)(cfg)
            if cfg.backend == "window":
                env.cancelled = cancelled
            report["physics"] = vars(env).get("flowrl_physics")
            if (
                report["physics"] is None
                and cfg.backend == "gym"
                and env_factory is None
            ):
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
                audit=graph.audit if graph and mode == "train" else "summary",
                seed=cfg.seed + 10000 if mode == "eval" else cfg.seed,
            )
            sim.observation_signature = observation_id
            if cfg.capture_env_data:
                from .env_snapshot import write_snapshot

                def persist_environment(values, metadata):
                    report["environment"] = write_snapshot(dest, values, metadata)
                    if progress:
                        progress({"environment": report["environment"]})

                sim.on_environment_snapshot = persist_environment
        if cfg.backend == "window":
            report["transitions"] = sim.transitions
        if graph:
            from .canvas import CanvasLearner

            write(dest / "plan.json", graph.plan)
            policy = CanvasLearner(graph, cfg, sim, dest)
            policy.cancelled = cancelled
            hardware["precision"] = graph.precision
        else:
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
        if cfg.backend == "window" and not graph:
            policy.check_visual_heads(sim)
        offset = (
            (
                policy.restore(cfg.checkpoint, mode == "train")
                if graph
                else restore(cfg.checkpoint, policy, cfg, mode == "train", observation_id)
            )
            if cfg.checkpoint
            else 0
        )
        if graph:
            report["restore"] = policy.restoration
            if graph.restore_mode == "transfer_preview":
                report.update(
                    status="completed",
                    sample={},
                    canvas=policy.evidence(graph.restore_mode),
                    restored_update=0,
                )
                write(dest / "execution.json", report["canvas"])
                write(dest / "report.json", report)
                return report
        report["restored_update"] = offset
        if cfg.backend == "window" and not (graph and graph.fixed):
            sim.reset(cfg.seed + 10000 if mode == "eval" else cfg.seed)
        modules = (
            list(policy.nets.values())
            if graph
            else [m for m in (policy.actor, policy.value, policy.aux) if m is not None]
        )
        hardware["parameter_devices"] = verify_placement(
            (p for m in modules for p in m.parameters()),
            cfg.device,
            "network parameters",
        )
        hardware["loss_buffer_devices"] = verify_placement(
            (b for clip in policy.clips.values() for b in clip.buffers())
            if graph
            else policy.loss.buffers(),
            cfg.device,
            "PPO buffers",
        )
        hardware["observation_device"] = str(sim.obs.device)
        if sim.image is not None:
            hardware["image_device"] = str(sim.image.device)
        hardware["gradient_devices"] = []
        report.update(
            status="running",
            source=sim.source.info,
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
            action_spec=str(sim.action_spec if offline else env.action_spec),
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
                unit=sim.source.info["unit"],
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
        if graph:
            for role in ("actor", "critic"):
                ref = graph.sample.inputs.get(role)
                report[role + "_inputs"] = policy.widths.get(ref.node) if ref else None
            for binding, port in (
                ("image", "pixels"),
                ("observation", "vector"),
                ("critic", "critic"),
            ):
                if report["bindings"][binding] is not None:
                    report["bindings"][binding]["consumer"] = "RLInput." + port
            report["bindings"]["target"].update(
                policy_input=graph.actor_goal,
                actor_input=graph.actor_goal,
                critic_input=graph.critic_goal,
            )
        if observation_id is not None:
            report["bindings"]["observation"]["observation_fn"] = observation_id
        report["trainable_groups"] = (
            policy.groups()
            if graph
            else {
                k: sum(p.numel() for p in net.parameters() if p.requires_grad)
                for k, net in [
                    ("actor", policy.actor),
                    ("critic", policy.value),
                    ("aux", policy.aux),
                ]
                if net is not None
            }
        )
        camera = None if offline else vars(env).get("flowrl_camera")
        if camera is not None:
            from PIL import Image

            raw = camera.previous
            report["bindings"]["image"] = dict(
                key="observation_fn",
                shape=list(raw.shape),
                dtype=str(raw.dtype),
                consumer="observation_fn → actor + critic",
                features=sim.obs.size(-1),
            )
            Image.fromarray(raw).save(dest / "first_frame.png")
            report["first_frame"] = "first_frame.png"
        if sim.image is not None and (
            sim.image.dtype == torch.uint8 or cfg.backend == "window"
        ):
            from PIL import Image

            img = sim.image[0].permute(1, 2, 0).cpu().numpy()
            if cfg.backend == "window":
                img = (
                    np.rint(
                        img
                        * (
                            policy.spec["settings"]["divisor"]
                            if offline
                            else env.options.divisor
                        )
                    )
                    .clip(0, 255)
                    .astype(np.uint8)
                )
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
                if offline:
                    data = fixed_data
                    batch_path = Path(graph.fixed).expanduser()
                    initial = batch_path.with_name("initial.pt")
                    offset = policy.restore(initial, True, comparison=True)
                    report.update(restored_update=offset, restore=policy.restoration)
                else:
                    data = sim.collect(policy, cfg.steps, False, cancelled)
                    if graph and i == 1 and graph.audit == "full":
                        initial = dest / "initial.pt"
                        batch_path = dest / "batch.pt"
                        policy.save(initial, offset)
                        torch.save(
                            dict(
                                data=data.to_dict(),
                                reward_context_fields=sim.reward_context_fields,
                                shape=list(data.batch_size),
                                spec=policy.spec,
                            ),
                            batch_path,
                        )
                if graph and graph.audit == "full" and i == 1:
                    from .checkpoint import artifact_id, fingerprint

                    policy.identity = artifact_id(initial, batch_path)
                    policy.identity["rng"] = fingerprint(
                        torch.cuda.get_rng_state(cfg.device)
                        if cfg.device.startswith("cuda")
                        else torch.get_rng_state()
                    )
                    if not offline:
                        policy.audit_bytes += (
                            initial.stat().st_size + batch_path.stat().st_size
                        )
                if i == 1:
                    report["sample"] = preview(data)
                metrics = summary(data)
                # Wall-clock rates include CPU work. Fence only at the two
                # measurement boundaries, never inside a minibatch.
                if cfg.device.startswith("cuda"):
                    torch.cuda.current_stream(cfg.device).synchronize()
                sampled = time.perf_counter()
                if cancelled and cancelled():
                    raise InterruptedError("Cancelled before update")
                stats = policy.update(data, loss_fn)
                if cfg.device.startswith("cuda"):
                    torch.cuda.current_stream(cfg.device).synchronize()
                    stats["cuda_peak_mib"] = torch.cuda.max_memory_allocated(cfg.device) / 2**20
                finished = time.perf_counter()
                if graph:
                    stats.update(
                        update_fps=stats["update_frames"] / max(finished - sampled, 1e-9)
                        if stats["optimizer_steps"] else None,
                        pipeline_fps=None if offline else metrics["frames"] / max(finished - start, 1e-9),
                    )
                if i == 1 or (graph and stats["optimizer_steps"] and not hardware["gradient_devices"]):
                    hardware["gradient_devices"] = verify_placement(
                        (p.grad for p in policy.params),
                        cfg.device,
                        "training gradients",
                    )
                    hardware["loss_device"] = str(policy.loss_device) if policy.loss_device is not None else None
                    if not hardware["gradient_devices"] and not (
                        graph and (graph.forward or not any("loss" in s for s in stats["steps"]))
                    ):
                        raise RuntimeError("No training gradients after PPO update")
                stats.update(
                    metrics,
                    update=offset + i,
                    sample_seconds=sampled - start,
                    update_seconds=finished - sampled,
                    sample_fps=None
                    if offline
                    else metrics["frames"] / (sampled - start),
                )
                report["history"].append(stats)
                if graph:
                    if not (
                        graph.backward or graph.forward or graph.compare_policy
                    ) and (not graph.replay or i in (1, cfg.updates) or i % 32 == 0):
                        policy.save(dest / "latest.pt", offset + i)
                        report["checkpoint"] = str(dest / "latest.pt")
                else:
                    snapshot(dest / "latest.pt", policy, cfg, offset + i, observation_id)
                    report["checkpoint"] = str(dest / "latest.pt")
                with (dest / "metrics.jsonl").open("a", encoding="utf8") as f:
                    print(json.dumps(stats, allow_nan=False), file=f)
                if i == 1 or i == cfg.updates:
                    write(
                        dest / f"trace_{i}.json",
                        [
                            preview(data, t)
                            for t in range(min(cfg.steps, 16))
                            if "_flowrl_valid" not in data or data["_flowrl_valid"][0, t]
                        ],
                    )
                if progress:
                    progress(dict(stats))
                del data
            if cfg.eval_steps and not (graph and graph.fixed):
                sim.reset(cfg.seed + 10000)
        if mode != "preview" and cfg.eval_steps and not (graph and graph.fixed):
            report["evaluation"] = evaluate(
                sim, policy, cfg, dest, cancelled, camera, progress
            )
            if mode == "eval":
                report["sample"] = report["evaluation"]["sample"]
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
        if graph:
            report["canvas"] = policy.evidence(mode)
            write(dest / "execution.json", report["canvas"])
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
