"""Explicit transition hooks around TorchRL EnvBase for reference-aligned sampling."""

from __future__ import annotations

import math
import time

import torch
from tensordict import TensorDict
from torchrl.envs import GymEnv, GymWrapper, ParallelEnv, SerialEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.objectives.value.functional import generalized_advantage_estimate

from .rewards import WeightedReward, breakdown
from .signals import require_fresh_udp


def make_env(cfg, observation_fn=None):
    if cfg.backend == "window":
        from adapters.external import WindowEnv

        return WindowEnv(cfg)
    if cfg.backend == "isaac":
        from .isaac import make_isaac

        return make_isaac(cfg)
    if cfg.env_id == "TorchRL-Pendulum-v0":
        if observation_fn is not None:
            raise ValueError("TorchRL-Pendulum-v0 使用解析向量观测，不支持双帧变换")
        from .pendulum import TensorPendulum

        return TensorPendulum(cfg)
    processes = cfg.workers == "process"
    if processes and observation_fn is not None:
        raise ValueError("observation_fn 不能传入 Gym 子进程，请选择 workers=serial")
    if cfg.arcade:
        try:
            import ale_py
        except ImportError as exc:
            raise RuntimeError(
                "Atari 环境需要 ale-py。请在 FlowRL 根目录运行 "
                ".venv/bin/python -m pip install ale-py==0.12.1 后重启。"
            ) from exc

    actions = []
    physics = dict(backend="Gymnasium", device="cpu", env_id=cfg.env_id)

    def one():
        if cfg.env_id == "FlowRL-CameraPendulum-v0":
            from .vision import register

            register()
        options = {"max_episode_steps": cfg.max_steps} if cfg.max_steps else {}
        if cfg.arcade:
            options.update(repeat_action_probability=cfg.ale_sticky)
        settings = dict(
            device="cpu" if processes else cfg.device, categorical_action_encoding=True
        )
        if observation_fn is not None:
            import gymnasium as gym
            from .vision import FrameFeatures

            if cfg.arcade:
                options["frameskip"] = cfg.ale_frameskip
            base = gym.make(cfg.env_id, **options)
            try:
                features = FrameFeatures(base, observation_fn)
                single = GymWrapper(features, **settings)
                single.flowrl_camera = features
            except Exception:
                base.close()
                raise
        else:
            if cfg.arcade:
                options["frame_skip"] = cfg.ale_frameskip
            single = GymEnv(cfg.env_id, **settings, **options)
        if cfg.arcade and not actions:
            actions.extend(single.unwrapped.get_action_meanings())
        model = getattr(single.unwrapped, "model", None)
        if model is not None and "mujoco" not in physics:
            import mujoco

            if isinstance(model, mujoco.MjModel):
                physics["mujoco"] = dict(
                    version=mujoco.__version__,
                    nq=model.nq,
                    nv=model.nv,
                    nu=model.nu,
                    timestep=model.opt.timestep,
                    frame_skip=getattr(single.unwrapped, "frame_skip", None),
                    ctrlrange=model.actuator_ctrlrange.tolist(),
                    ctrllimited=model.actuator_ctrllimited.tolist(),
                    source="local_spec" if processes else "environment",
                )
        if processes and not cfg.dt and not cfg.arcade:
            # TorchRL also builds a local spec instance. Read the period here
            # instead of asking the worker to serialize the Gym/MuJoCo object.
            base = single.unwrapped
            physics["step_dt"] = getattr(base, "dt", None) or getattr(base, "tau", None)
        return single

    if processes:
        env = ParallelEnv(
            cfg.num_envs,
            one,
            device=cfg.device,
            mp_start_method="spawn",
            serial_for_single=False,
            num_threads=torch.get_num_threads(),
        )
    else:
        env = (
            one()
            if cfg.num_envs == 1
            else SerialEnv(cfg.num_envs, one, device=cfg.device)
        )
    physics.update(workers=cfg.workers, wrapper=type(env).__name__)
    env.flowrl_physics = physics
    if cfg.arcade:
        physics.update(
            backend="Gymnasium / ALE",
            device="cpu",
            env_id=cfg.env_id,
            frameskip=cfg.ale_frameskip,
            repeat_action_probability=cfg.ale_sticky,
            nominal_fps=60,
            version=ale_py.__version__,
            actions=actions,
        )
    return env


def control_period(env, cfg):
    if cfg.dt:
        return cfg.dt
    if cfg.arcade:
        return cfg.ale_frameskip / 60
    if cfg.backend == "window" or (cfg.backend == "gym" and cfg.env_id == "TorchRL-Pendulum-v0"):
        return env.dt
    if cfg.backend == "isaac":
        dt = getattr(env, "step_dt", None) or getattr(
            getattr(env, "unwrapped", None), "step_dt", None
        )
    elif cfg.workers == "process":
        dt = env.flowrl_physics.get("step_dt")
    else:
        base = getattr(env, "_env", None)
        if isinstance(base, (list, tuple)):
            base = base[0]
        base = getattr(base, "unwrapped", base)
        dt = getattr(base, "dt", None) or getattr(base, "tau", None)
    if dt is None or not math.isfinite(float(dt)) or dt <= 0:
        raise ValueError(
            "Cannot infer control period. Set --dt in seconds per environment step."
        )
    return float(dt)


def read(td, key, cfg, image=False):
    try:
        val = td[tuple(key.split("/"))]
    except KeyError as exc:
        raise KeyError(f"No {key!r}. Available: {list(td.keys(True, True))}") from exc
    if not torch.is_tensor(val):
        raise ValueError(
            f"{key} is not a tensor. Use slash-separated keys for nested observations"
        )
    if image:
        if val.ndim != td.ndim + 3:
            raise ValueError(f"{key}: expected C,H,W or H,W,C")
        if val.shape[-3] not in (1, 3, 4):
            if val.shape[-1] not in (1, 3, 4):
                raise ValueError(f"{key}: missing channel dimension")
            val = val.movedim(-1, -3)
        return val.reshape(cfg.num_envs, *val.shape[-3:]).to(cfg.device).clone()
    if val.ndim > td.ndim + 1:
        raise ValueError(
            f"{key}: expected vector, got {tuple(val.shape)}. Use image_key or define a transform."
        )
    return (
        val.reshape(cfg.num_envs, -1).to(device=cfg.device, dtype=torch.float32).clone()
    )


def scores(
    cfg, obs, act, next_obs, target, base, reward_fn=None, *, terms=None, **context
):
    actual = next_obs[:, cfg.index : cfg.index + 1]
    tracking = (
        -cfg.weight * ((actual - target) / cfg.scale).square()
        if cfg.weight
        else torch.zeros_like(base)
    )
    reward = {"metric": base, "add": base + tracking, "replace": tracking}[
        cfg.reward_mode
    ]
    if reward_fn is not None:
        # Isolate the original on-policy sample from in-place user code.
        ctx = dict(
            observation=obs,
            action=act,
            next_observation=next_obs,
            target=target,
            env_reward=base,
            tracking=tracking,
            reward=reward,
            **context,
        )
        if isinstance(reward_fn, WeightedReward):
            reward = reward_fn(ctx, terms=terms)
        else:
            reward = reward_fn({k: v.clone() for k, v in ctx.items()})
        if (
            not torch.is_tensor(reward)
            or reward.shape != base.shape
            or reward.device != base.device
            or not reward.is_floating_point()
        ):
            raise ValueError(
                f"reward_fn must return a floating tensor {list(base.shape)} on {base.device}"
            )
        reward = reward.float()
    return actual, tracking, reward


def check_next(obs, critic, terminated, need_actual):
    valid = torch.isfinite(obs).all(-1, True)
    usable = valid if need_actual else valid | terminated
    if critic is not obs:
        usable = usable & (torch.isfinite(critic).all(-1, True) | terminated)
    if not usable.all():
        raise ValueError(
            "Nonfinite next/terminal observation. For auto-reset tasks enable final_obs before using tracking or time-limit bootstrapping."
        )
    return valid


class Sampler:
    def __init__(self, env, cfg, source, reward_fn=None, *, seed=None):
        self.cfg, self.env, self.source, self.reward_fn = cfg, env, source, reward_fn
        self.B = cfg.num_envs
        self.realtime = bool(vars(env).get("realtime", False))
        if tuple(env.batch_size) not in ((self.B,), () if self.B == 1 else (self.B,)):
            raise ValueError(f"env batch shape {env.batch_size}, expected [{self.B}]")
        if cfg.backend == "window":
            # Inspect declared geometry without opening the X11 client or
            # sending the reset shortcut. These tensors never enter a rollout.
            schema = env.observation_spec.zero()
            self.obs, self.critic = self.fields(schema)
            self.image = read(schema, cfg.image_key, cfg, True)
            self.goal = self.obs.new_zeros(self.B, 1)
        else:
            self.reset(cfg.seed if seed is None else seed)
        self.dt = control_period(env, cfg)
        self.actor_dim = self.bind(self.obs, self.goal).shape[-1]
        self.critic_dim = self.bind(self.critic, self.goal).shape[-1]
        self.transitions = []
        self.channels = self.image.shape[1] if cfg.image_key else 0
        if cfg.index >= self.obs.shape[-1]:
            raise IndexError(
                f"Tracking index {cfg.index} outside {cfg.obs_key} with {self.obs.shape[-1]} entries."
            )

    def reset(self, seed, *, new_series=True):
        c = self.cfg
        self.env.set_seed(seed)
        self.td = self.env.reset()
        if c.backend == "gym" and "flowrl_physics" in vars(self.env):
            meta = self.env.flowrl_physics
            if isinstance(self.env, ParallelEnv):
                seeds = list(self.env._seeds)
                pids = [w.pid for w in self.env._workers if w.is_alive()]
            elif isinstance(self.env, SerialEnv):
                seeds = [w.unwrapped.np_random_seed for w in self.env._envs]
                pids = []
            else:
                seeds, pids = [seed], []
            meta.update(worker_pids=pids, seeds=seeds)
            if c.env_id == "FlowRL-CameraPendulum-v0" and "render" not in meta:
                if isinstance(self.env, ParallelEnv):
                    # Rendering belongs to the worker, not this process.
                    meta["render"] = None
                else:
                    from .vision import renderer_info

                    last = (
                        self.env._envs[-1]
                        if isinstance(self.env, SerialEnv)
                        else self.env
                    )
                    meta["render"] = renderer_info(last.unwrapped.mujoco_renderer.viewer)
        self.obs, self.critic = self.fields(self.td)
        self.image = read(self.td, c.image_key, c, True) if c.image_key else None
        self.age = torch.zeros(self.B, 1, dtype=torch.long, device=c.device)
        if new_series:
            self.episode = torch.zeros_like(self.age)
        self.elapsed = self.age.double()
        self.memory = torch.zeros(
            self.B, c.hidden if c.model == "gru" else 1, device=c.device
        )
        self.goal = self.source.get(self.age.double()).float()
        self.goal_info = dict(
            self.source.last if c.source == "csv" else self.source.info
        )
        self.returns = torch.zeros_like(self.goal)

    def fields(self, td):
        c = self.cfg
        if c.arcade and c.shared_visual and c.obs_key == "observation":
            # A raw RGB-only environment has no state vector. This brightness
            # metric stays out of the shared policy and its value function.
            obs = td["pixels"].reshape(self.B, -1).float().mean(-1, True) / 255
            return obs, obs
        obs = read(td, c.obs_key, c)
        return obs, read(td, c.critic_key, c) if c.critic_key else obs

    def bind(self, x, target):
        if self.cfg.shared_visual:
            x = x[..., :0]
        return torch.cat((x, target), -1) if self.cfg.include_target else x

    @torch.no_grad()
    def collect(
        self,
        learner,
        count,
        evaluation=False,
        cancelled=None,
        *,
        logical_start=None,
        logical_end=None,
    ):
        # Evaluation chunks bound memory use. Only a logical batch is a reset.
        if logical_start is None:
            logical_start = not evaluation
        if logical_end is None:
            logical_end = not evaluation
        rows = []
        c = self.cfg
        canvas = hasattr(learner, "graph")
        if canvas:
            env_id = torch.arange(self.B, device=c.device).view(self.B, 1)
        if canvas and self.memory.shape[-1] != max(learner.graph.width, 1):
            self.memory = self.memory.new_zeros(self.B, max(learner.graph.width, 1))
        # ParallelEnv forwards *any* missing attribute to the children; even
        # probing the optional window hooks can crash all Gym workers.
        local = not isinstance(self.env, ParallelEnv)
        before_decision = getattr(self.env, "before_decision", None) if local else None
        for index in range(count):
            if cancelled and cancelled():
                raise InterruptedError("Run cancelled")
            if before_decision:
                before_decision()
            # Combine device predicates before the one host-side decision.
            finite = torch.isfinite(self.obs).all() & torch.isfinite(self.goal).all()
            if self.critic is not self.obs:
                finite = finite & torch.isfinite(self.critic).all()
            if not finite:
                raise ValueError(
                    "Invalid input before policy step. Check external target, reset and observation fields."
                )
            td = TensorDict(
                dict(
                    features=self.bind(self.obs, self.goal),
                    memory=self.memory,
                    is_init=self.age == 0,
                    critic_features=self.bind(self.critic, self.goal),
                    observation=self.obs,
                    goal=self.goal,
                    step_id=self.age,
                    episode_id=self.episode,
                ),
                batch_size=[self.B],
                device=c.device,
            )
            td["time_s"] = (
                self.elapsed if self.realtime else self.age.double() * self.dt
            )
            if c.source == "csv":
                td["reference_s"] = self.goal_info["sample_s"]
                td["past_end"] = self.goal_info["past_end"]
            elif c.source == "udp":
                for key in ("seq", "sent_ns", "received_ns"):
                    td[key] = torch.full_like(self.age, self.goal_info[key])
            if self.image is not None:
                td["pixels"] = self.image
            if canvas:
                td["env_id"] = env_id
                td["behavior_version"] = torch.full_like(
                    self.age, getattr(learner, "version", -1)
                )
            if c.source == "udp":
                # A pause or optimizer update may outlive the packet's TTL.
                # Refreshing in place would contradict the prior next.goal.
                require_fresh_udp(self.goal_info, c.timeout, "policy")
            inference_start = time.monotonic_ns()
            with set_exploration_type(
                ExplorationType.DETERMINISTIC if evaluation else ExplorationType.RANDOM
            ):
                if canvas:
                    td["critic_features"] = self.critic
                    td["boundary"] = torch.full_like(
                        td["is_init"], logical_start and index == 0
                    )
                    learner.decide(td, evaluation)
                else:
                    learner.actor(td)
                    learner.value(td)
            act = td["action"]
            if not torch.isfinite(act).all():
                raise FloatingPointError("Policy returned non-finite action")
            inference_end = time.monotonic_ns()
            if c.source == "udp":
                require_fresh_udp(self.goal_info, c.timeout, "action")
            self.td["action"] = act.clone() if self.env.batch_size else act[0].clone()
            cut = self.realtime and not evaluation and index + 1 == count
            if cut:
                # Do not reset a running application until Adam has finished.
                trans = self.env.step(self.td)
                nxt = trans["next"]
            else:
                trans, nxt = self.env.step_and_maybe_reset(self.td)
            end = trans["next"]

            def flag(key):
                v = end.get(key, None)
                return (
                    v.reshape(self.B, 1).bool().clone()
                    if v is not None
                    else torch.zeros_like(self.age, dtype=torch.bool)
                )

            done, term, trunc = flag("done"), flag("terminated"), flag("truncated")
            if not torch.equal(done, term | trunc):
                raise ValueError(
                    "Environment did not separate terminated and truncated correctly."
                )
            if cut:
                trunc = ~term
                done = term | trunc
            next_obs, next_critic = self.fields(end)
            valid = check_next(
                next_obs,
                next_critic,
                term,
                self.reward_fn is not None
                or (c.weight > 0 and c.reward_mode != "metric"),
            )
            base = end["reward"].float().reshape(self.B, 1).clone()
            terms = {}
            end_image = (
                read(end, c.image_key, c, True)
                if c.image_key
                and (canvas or c.shared_visual or self.reward_fn or learner.prediction)
                else None
            )
            images = (
                dict(pixels=self.image, next_pixels=end_image)
                if end_image is not None
                else {}
            )
            actual, tracking, reward = scores(
                c,
                self.obs,
                act,
                next_obs,
                self.goal,
                base,
                self.reward_fn,
                terms=terms,
                terminated=term,
                truncated=trunc,
                **images,
            )
            if terms:
                td["reward_terms"] = TensorDict(terms, [self.B])
            if not torch.isfinite(reward).all():
                raise FloatingPointError("Non-finite reward")
            event = getattr(self.env, "last_transition", None) if local else None
            if self.realtime:
                dt = event["elapsed_s"]
                if not (0 < dt < float("inf") and 0 < self.dt < float("inf")):
                    raise ValueError("实际控制时间和参考周期必须是有限正数（秒）")
                td["elapsed_ratio"] = torch.full_like(base, dt / self.dt)
                end_time = self.elapsed + dt
                self.elapsed = end_time.masked_fill(done, 0)
                td["discount"] = torch.full_like(base, c.gamma ** (dt / self.dt))
                td["trace_lambda"] = torch.full_like(
                    base, c.gae_lambda ** (dt / self.dt)
                )
            if event:
                self.transitions.append(
                    dict(
                        event,
                        evaluation=evaluation,
                        inference_start_ns=inference_start,
                        inference_end_ns=inference_end,
                        inference_ms=(inference_end - inference_start) / 1e6,
                        data_age_ms=(event["sent_ns"] - event["capture_ns"]) / 1e6,
                        reward=reward.item(),
                        episode=self.episode.item(),
                        step=self.age.item(),
                        terminated=term.item(),
                        truncated=trunc.item(),
                        terms=breakdown(terms),
                        update_boundary=cut,
                        discount=td["discount"].item() if self.realtime else c.gamma,
                        time_s=td["time_s"].item(),
                    )
                )
            next_age = (self.age + 1).masked_fill(done, 0)
            goal = self.source.get(
                self.elapsed if self.realtime else next_age.double() * self.dt
            ).float()
            if c.source == "csv":
                self.goal_info = dict(self.source.last)
            elif c.source == "udp":
                self.goal_info = dict(self.source.info)
            # A time-limit transition belongs to the previous episode. Its value cannot use a reset goal.
            if c.source == "csv" and trunc.any():
                terminal_goal = self.source.get(
                    end_time if self.realtime else (self.age + 1).double() * self.dt
                ).float()
            else:
                terminal_goal = self.goal
            bootstrap_goal = torch.where(done, terminal_goal, goal)
            boot_input = self.bind(next_critic.masked_fill(term, 0), bootstrap_goal)
            state = ()
            if c.shared_visual:
                # Bootstrap a time limit on the terminal frame and the live carry,
                # before the next episode gets its own zero memory.
                state = (td["memory_out"], torch.zeros_like(done), end_image)
            if canvas:
                # Timeouts bootstrap before the episode reset, using the live state.
                td["next_boundary"] = (
                    ~done
                    if logical_end and index + 1 == count
                    else torch.zeros_like(done)
                )
                boot = learner.bootstrap(
                    td,
                    next_obs.masked_fill(term, 0),
                    next_critic.masked_fill(term, 0),
                    end_image,
                    bootstrap_goal,
                ).masked_fill(term, 0.0)
            else:
                boot = learner.value.module(boot_input, *state).masked_fill(term, 0.0)
            td["next"] = TensorDict(
                dict(
                    observation=next_obs,
                    terminated=term,
                    done=done,
                    truncated=trunc,
                    reward=reward,
                    state_value=boot,
                    goal=bootstrap_goal,
                ),
                [self.B],
            )
            td["env_reward"] = base
            if (
                learner.prediction is not None or (canvas and end_image is not None)
            ) and not evaluation:
                td["next", "pixels"] = end_image
            td["tracking"] = tracking
            td["actual"] = actual
            td["valid_next"] = valid
            self.returns = self.returns + reward
            td["return_so_far"] = self.returns
            self.returns = self.returns.masked_fill(done, 0.0)
            rows.append(td)
            if canvas:
                learner.real_steps += self.B
            self.memory = td["memory_out"].masked_fill(done, 0.0)
            self.age = next_age
            self.episode = self.episode + done.long()
            self.goal = goal
            self.td = nxt
            self.obs, self.critic = self.fields(nxt)
            if c.image_key:
                self.image = read(nxt, c.image_key, c, True)
            if evaluation and c.eval_one_episode and done.item():
                break
        batch = torch.stack(rows, 1).contiguous()
        if not evaluation and not canvas:
            adv, ret = generalized_advantage_estimate(
                batch["discount"] if self.realtime else c.gamma,
                batch["trace_lambda"] if self.realtime else c.gae_lambda,
                batch["state_value"],
                batch["next", "state_value"],
                batch["next", "reward"],
                batch["next", "done"],
                terminated=batch["next", "terminated"],
                time_dim=1,
            )
            batch["advantage"] = adv
            batch["value_target"] = ret
        return batch
