"""A small, real RGB observation example with asymmetric actor / critic inputs."""

import gymnasium as gym
import numpy as np


def renderer_info(viewer):
    """Read the current camera's GL strings without switching or opening a context."""
    from OpenGL import GL

    info = {"backend": viewer.backend}
    for key in ("vendor", "renderer", "version"):
        value = GL.glGetString(getattr(GL, "GL_" + key.upper()))
        info[key] = value.decode(errors="replace") if value else None
    return info


class FrameFeatures(gym.Wrapper):
    """Observe a Gym camera through a user-editable, stateless two-frame transform."""

    def __init__(self, env, fn):
        super().__init__(env)
        space = env.observation_space
        if (
            not isinstance(space, gym.spaces.Box)
            or len(space.shape) != 3
            or space.shape[-1] != 3
            or space.dtype != np.uint8
        ):
            raise ValueError("observation_fn 需要 H×W×3 的 uint8 RGB 画面")
        self.fn = fn
        self.previous = self.last_step_frame = None
        self.feature_shape = None
        sample = self._features(np.zeros(space.shape, dtype=space.dtype))
        self.feature_shape = sample.shape
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, sample.shape, np.float32
        )

    def _features(self, image):
        try:
            previous = self.previous if self.previous is not None else image
            vector = np.asarray(
                self.fn(image.copy(), previous.copy()), dtype=np.float32
            )
        except Exception as exc:
            raise ValueError(
                f"observation_fn(当前画面, 上一画面) 执行失败：{exc}"
            ) from exc
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError("observation_fn 必须返回非空、有限的一维数值向量")
        if self.feature_shape is not None and vector.shape != self.feature_shape:
            raise ValueError("observation_fn 返回的向量长度必须固定")
        self.previous = image.copy()
        return vector.copy()

    def reset(self, **kwargs):
        image, info = self.env.reset(**kwargs)
        self.previous = None
        return self._features(image), info

    def step(self, action):
        image, reward, terminated, truncated, info = self.env.step(action)
        vector = self._features(image)
        self.last_step_frame = self.previous
        return vector, reward, terminated, truncated, info


class CameraObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self._closed = False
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
        # Gym switches contexts between views of one renderer, but a second
        # environment on this thread may also have replaced or released ours.
        viewer = getattr(self.env.unwrapped.mujoco_renderer, "viewer", None)
        if viewer is not None:
            viewer.make_context_current()
        camera = self.env.render()
        if not camera.any():
            raise RuntimeError(
                "CameraPendulum 相机返回全黑帧。请检查 OpenGL 上下文，无桌面时用 MUJOCO_GL=egl 启动。"
            )
        return dict(
            cart=obs[[0, 2]].copy(),
            full_state=obs.copy(),
            camera=camera.copy(),
        )

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            # Gym closes GL without freeing MjrContext. Its delayed destructor
            # can then delete identically numbered buffers in another camera.
            viewer = self.env.unwrapped.mujoco_renderer.viewer
            if viewer is not None:
                viewer.make_context_current()
                viewer.con.free()
        finally:
            super().close()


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
