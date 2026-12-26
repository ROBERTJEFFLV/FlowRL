"""One TorchRL pendulum transition shared by a tensor collector and the loss graph."""

import torch
from tensordict import TensorDict
from torchrl.data import Bounded, Categorical, Composite, Unbounded
from torchrl.envs import EnvBase, PendulumEnv


class Dynamics:
    """Stateless over arbitrary leading axes. No actor or optimizer is owned here."""

    def __init__(self, device):
        params = PendulumEnv.gen_params(device=device)
        self.env = PendulumEnv(td_params=params, seed=0, device=device)
        self.params = params["params"]

    def __call__(self, state, action):
        if (
            state.shape[-1:] != (2,)
            or action.shape != (*state.shape[:-1], 1)
            or state.device != action.device
            or not state.is_floating_point()
            or state.dtype != action.dtype
        ):
            raise ValueError("摆杆需要同设备、同精度的 state [...,2] 与 action [...,1]")
        batch = state.shape[:-1]
        td = TensorDict(
            dict(
                th=state[..., 0],
                thdot=state[..., 1],
                action=action,
                params=self.params.expand(batch),
            ),
            batch_size=batch,
            device=state.device,
        )
        # PendulumEnv.step is differentiable. Only the outer sampler uses no_grad.
        result = self.env.step(td)["next"]
        return torch.stack((result["th"], result["thdot"]), -1), result["reward"]


class TensorPendulum(EnvBase):
    """All lanes use the same time limit. No per-environment Python stepping."""

    def __init__(self, cfg):
        if cfg.workers != "serial" or cfg.image_key or cfg.obs_key != "observation":
            raise ValueError(
                "TorchRL-Pendulum-v0 请使用 serial、observation 并清空图像键"
            )
        super().__init__(device=cfg.device, batch_size=[cfg.num_envs])
        self.dynamics = Dynamics(self.device)
        self.dt = float(self.dynamics.params["dt"])
        if cfg.dt and abs(cfg.dt - self.dt) > 1e-7:
            raise ValueError("TorchRL-Pendulum-v0 的物理步长为 0.05 秒")
        self.limit = cfg.max_steps or 200
        self.flowrl_physics = dict(
            backend="TorchRL PendulumEnv",
            device=str(self.device),
            workers="tensor",
            env_id=cfg.env_id,
            num_envs=cfg.num_envs,
            step_dt=self.dt,
            max_steps=self.limit,
        )
        b = self.batch_size
        self.action_spec = Bounded(
            low=-2.0, high=2.0, shape=(*b, 1), device=self.device
        )
        self.observation_spec = Composite(
            observation=Unbounded(shape=(*b, 2), device=self.device),
            age=Unbounded(shape=(*b, 1), device=self.device, dtype=torch.int64),
            shape=b,
            device=self.device,
        )
        self.reward_spec = Unbounded(shape=(*b, 1), device=self.device)
        self.done_spec = Composite(
            **{
                k: Categorical(2, shape=(*b, 1), dtype=torch.bool, device=self.device)
                for k in ("done", "terminated", "truncated")
            },
            shape=b,
            device=self.device,
        )
        self._set_seed(cfg.seed)

    def _set_seed(self, seed):
        self.rng = torch.Generator(device=self.device).manual_seed(seed)

    def _reset(self, tensordict=None, **kwargs):
        state = (
            torch.rand(*self.batch_size, 2, device=self.device, generator=self.rng) * 2
            - 1
        )
        state[..., 0] *= torch.pi
        age = torch.zeros(*self.batch_size, 1, dtype=torch.int64, device=self.device)
        return TensorDict(
            dict(observation=state, age=age), self.batch_size, device=self.device
        )

    def _step(self, td):
        state, reward = self.dynamics(td["observation"], td["action"])
        age = td["age"] + 1
        limit = age >= self.limit
        return TensorDict(
            dict(
                observation=state,
                age=age,
                reward=reward,
                done=limit,
                truncated=limit,
                terminated=torch.zeros_like(limit),
            ),
            self.batch_size,
            device=self.device,
        )
