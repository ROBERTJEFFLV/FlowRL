"""A small, real RGB observation example with asymmetric actor / critic inputs."""

import gymnasium as gym
import numpy as np


class CameraObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        state = env.observation_space
        self.observation_space = gym.spaces.Dict(
            {
                "cart": gym.spaces.Box(
                    state.low[[0, 2]], state.high[[0, 2]], dtype=state.dtype
                ),
                "full_state": state,
                "camera": gym.spaces.Box(0, 255, (64, 64, 3), np.uint8),
            }
        )

    def observation(self, obs):
        return dict(
            cart=obs[[0, 2]].copy(),
            full_state=obs.copy(),
            camera=self.env.render().copy(),
        )


def make_camera(render_mode="rgb_array", **kwargs):
    from gymnasium.envs.mujoco.inverted_pendulum_v5 import InvertedPendulumEnv

    return CameraObservation(
        InvertedPendulumEnv(render_mode="rgb_array", width=64, height=64, **kwargs)
    )


def register():
    if "FlowRL-CameraPendulum-v0" not in gym.registry:
        gym.register(
            "FlowRL-CameraPendulum-v0", entry_point=make_camera, max_episode_steps=1000
        )
