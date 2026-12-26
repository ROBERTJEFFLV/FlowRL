"""Explicit transition hooks around TorchRL EnvBase for reference-aligned sampling."""

from __future__ import annotations

import math
import time

import torch
from tensordict import TensorDict
from torchrl.envs import GymEnv, SerialEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.objectives.value.functional import generalized_advantage_estimate

from .rewards import WeightedReward, breakdown


def make_env(cfg):
    if cfg.backend == "window":
        from adapters.external import WindowEnv

        return WindowEnv(cfg)
    if cfg.backend == "isaac":
        from .isaac import make_isaac

        return make_isaac(cfg)
    if cfg.env_id == "FlowRL-CameraPendulum-v0":
        from .vision import register

        register()

    def one():
        options = {"max_episode_steps": cfg.max_steps} if cfg.max_steps else {}
        return GymEnv(
            cfg.env_id, device=cfg.device, categorical_action_encoding=True, **options
        )

    return (
        one() if cfg.num_envs == 1 else SerialEnv(cfg.num_envs, one, device=cfg.device)
    )


def control_period(env, cfg):
    if cfg.dt:
        return cfg.dt
    if cfg.backend == "window":
        return env.dt
    if cfg.backend == "isaac":
        dt = getattr(env, "step_dt", None) or getattr(
            getattr(env, "unwrapped", None), "step_dt", None
        )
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
    critic_valid = torch.isfinite(critic).all(-1, True)
    if (
        not (valid | terminated).all()
        or not (critic_valid | terminated).all()
        or (need_actual and not valid.all())
    ):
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
        obs = read(td, c.obs_key, c)
        return obs, read(td, c.critic_key, c) if c.critic_key else obs

    def bind(self, x, target):
        if self.cfg.shared_visual:
            x = x[..., :0]
        return torch.cat((x, target), -1) if self.cfg.include_target else x

    @torch.no_grad()
    def collect(self, learner, count, evaluation=False, cancelled=None):
        rows = []
        c = self.cfg
        before_decision = getattr(self.env, "before_decision", None)
        for index in range(count):
            if cancelled and cancelled():
                raise InterruptedError("Run cancelled")
            if before_decision:
                before_decision()
            if (
                not torch.isfinite(self.obs).all()
                or not torch.isfinite(self.critic).all()
                or not torch.isfinite(self.goal).all()
            ):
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
            inference_start = time.monotonic_ns()
            with set_exploration_type(
                ExplorationType.DETERMINISTIC if evaluation else ExplorationType.RANDOM
            ):
                learner.actor(td)
            learner.value(td)
            act = td["action"]
            if not torch.isfinite(act).all():
                raise FloatingPointError("Policy returned non-finite action")
            inference_end = time.monotonic_ns()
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
                and (c.shared_visual or self.reward_fn or learner.prediction)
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
            event = getattr(self.env, "last_transition", None)
            if self.realtime:
                dt = event["elapsed_s"]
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
            if learner.prediction is not None and not evaluation:
                td["next", "pixels"] = end_image
            td["tracking"] = tracking
            td["actual"] = actual
            td["valid_next"] = valid
            self.returns = self.returns + reward
            td["return_so_far"] = self.returns
            self.returns = self.returns.masked_fill(done, 0.0)
            rows.append(td)
            self.memory = td["memory_out"].masked_fill(done, 0.0)
            self.age = next_age
            self.episode = self.episode + done.long()
            self.goal = goal
            self.td = nxt
            self.obs, self.critic = self.fields(nxt)
            if c.image_key:
                self.image = read(nxt, c.image_key, c, True)
        batch = torch.stack(rows, 1).contiguous()
        if not evaluation:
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
