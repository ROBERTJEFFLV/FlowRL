"""CPU-only synthetic Gymnasium fixtures using TorchRL's actual worker transport."""

from functools import partial

import gymnasium as gym
import numpy as np
import pytest
import torch
from torchrl.envs import GymEnv, GymWrapper, ParallelEnv, SerialEnv

from flowrl import Config
from flowrl.env_data import Transition
from flowrl.gym_info import GYM_INFO_KEY, attach_gym_info, read_gym_info
from flowrl.rollout import make_env


class _Opaque:
    def __array__(self, *args, **kwargs):
        raise AssertionError("an arbitrary info object must never be converted")


class _Fixture(gym.Env):
    def __init__(self, lane=0):
        self.lane = lane
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(-1000.0, 1000.0, shape=(1,), dtype=np.float32)
        self.steps = 0

    def _sample(self, value):
        info = {
            "sensor": {"matrix": np.full((2, 3), value, dtype=np.float64)},
            "status": self.lane == 1,
            "masked_value": 100,
            "_masked_value": False,
            "_private": 1,
            "api_key": 2,
            "metadata": "do not copy",
            "opaque": _Opaque(),
            "objects": np.array(["not numeric"], dtype=object),
        }
        if self.lane == 0:
            info["sensor"]["clearance"] = 0.0
        if self.steps:
            info["new_field"] = np.float32(np.nan)
        return np.array([value], dtype=np.float32), info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._sample(10 + self.lane + 100 * self.steps)

    def step(self, action):
        self.steps += 1
        obs, info = self._sample(20 + self.lane + self.steps)
        return obs, 0.25, self.lane == 0, False, info


def _make(lane, selected=()):
    wrapper = GymWrapper(_Fixture(lane), categorical_action_encoding=True, device="cpu")
    return attach_gym_info(wrapper, selected=selected)


def _step(env, td):
    td["action"] = torch.zeros(env.batch_size, dtype=torch.int64)
    return env.step_and_maybe_reset(td)


def _inspect(td, expected):
    rows = read_gym_info(td)
    assert len(rows) == len(expected)
    for lane, (row, number) in enumerate(zip(rows, expected, strict=True)):
        assert set(row) <= {"sensor", "status", "new_field"}
        assert row["status"].item() is (lane == 1)
        sensor = row["sensor"]
        torch.testing.assert_close(
            sensor["matrix"], torch.full((2, 3), number, dtype=torch.float64)
        )
        if lane == 0:
            assert sensor["clearance"].item() == 0.0
        else:
            assert "clearance" not in sensor
    return rows


def test_gym_env_declares_spec_without_sampling_and_can_select_later_fields():
    name = "FlowRLSyntheticInfo-v0"
    gym.register(name, entry_point=_Fixture)
    try:
        env = GymEnv(name, device="cpu", categorical_action_encoding=True)
        try:
            attach_gym_info(env, selected={"sensor/clearance"})
            assert env.unwrapped.steps == 0
            state = env.reset()
            assert GYM_INFO_KEY in state
            _inspect(state, [10])
            first, reset = _step(env, state)
            assert torch.isnan(_inspect(first["next"], [21])[0]["new_field"])
            _inspect(reset, [110])
            later, _ = _step(env, reset)
            info = read_gym_info(later["next"])[0]
            assert set(info) == {"sensor"} and set(info["sensor"]) == {"clearance"}
        finally:
            env.close()
    finally:
        del gym.registry[name]


@pytest.mark.parametrize("workers", ["serial", "process"])
def test_each_worker_has_its_own_missing_fields_and_reset_state(workers):
    factories = [partial(_make, 0), partial(_make, 1)]
    if workers == "process":
        env = ParallelEnv(2, factories, device="cpu", mp_start_method="spawn", num_threads=1)
    else:
        env = SerialEnv(2, factories, device="cpu")
    try:
        env.set_seed(17)
        env.reset()
        state = env.reset()
        _inspect(state, [10, 11])
        transition = Transition(2)
        transition.info(state, "info")
        first, reset = _step(env, state)
        end = first["next"]
        assert end["terminated"].flatten().tolist() == [True, False]
        assert end["reward"].flatten().tolist() == [0.25, 0.25]
        assert end["observation"].flatten().tolist() == [21, 22]
        assert reset["observation"].flatten().tolist() == [110, 22]
        rows = _inspect(end, [21, 22])
        assert all(torch.isnan(row["new_field"]) for row in rows)
        transition.info(end, "next_info")
        transition.reset(reset, end["done"])
        assert transition.values["info/sensor/matrix"][:, 0, 0].tolist() == [10, 11]
        assert transition.values["next_info/sensor/matrix"][:, 0, 0].tolist() == [21, 22]
        assert transition.values["reset_info/sensor/matrix"][0, 0, 0].item() == 110
        assert transition.metadata["reset_info/sensor/matrix"]["mask"].tolist() == [True, False]
        assert not transition.metadata["reset_info/sensor/matrix"]["reward_allowed"]
        assert not any(GYM_INFO_KEY in name for name in transition.values)
        key = "next_info/sensor/clearance"
        assert transition.values[key].tolist() == [0.0, 0.0]
        assert transition.metadata[key]["mask"].tolist() == [True, False]
        assert not transition.metadata["next_info/sensor/matrix"]["reward_allowed"]
        _inspect(reset, [110, 22])
        second, _ = _step(env, reset)
        assert read_gym_info(second["next"]) == [{}, {}]
    finally:
        env.close()


def test_selected_none_keeps_all_info_and_corrupt_lengths_are_rejected():
    env = _make(0, selected=None)
    try:
        _, state = _step(env, env.reset())
        second, _ = _step(env, state)
        _inspect(second["next"], [22])
        invalid = second["next"].clone()
        invalid[GYM_INFO_KEY][:4].fill_(255)
        with pytest.raises(ValueError, match="长度"):
            read_gym_info(invalid)
    finally:
        env.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_make_env_only_installs_transport_for_opted_in_gym(enabled):
    name = "FlowRLSyntheticCapture-v0"
    gym.register(name, entry_point=_Fixture)
    try:
        env = make_env(Config(env_id=name, capture_env_data=enabled, device="cpu"))
        try:
            state = env.reset()
            end, reset = _step(env, state)
            if enabled:
                _inspect(end["next"], [21])
                _inspect(reset, [110])
            else:
                assert GYM_INFO_KEY not in state and read_gym_info(end["next"]) is None
        finally:
            env.close()
    finally:
        del gym.registry[name]
