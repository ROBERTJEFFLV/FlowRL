"""First-transition capture through the real sampler, with no simulator or optimizer."""

import pytest
import torch
from tensordict import TensorDict

from flowrl import Config
from flowrl.rollout import Sampler
from flowrl.signals import TargetSource


class _VectorEnv:
    batch_size = torch.Size([2])

    def __init__(self):
        self.steps = 0
        self.actions = []
        self.buffers = []

    def set_seed(self, seed):
        self.seed = seed

    def _state(self, observation, clearance):
        data = TensorDict(
            {
                "observation": observation,
                "sensor": {"clearance": clearance, "_internal": clearance},
                "token": torch.ones((2, 1)),
            },
            batch_size=self.batch_size,
        )
        self.buffers.append((observation, clearance))
        return data

    def reset(self):
        return self._state(
            torch.tensor([[2.0, 1.0], [-1.0, 5.0]]), torch.tensor([[1.5], [4.25]])
        )

    def step_and_maybe_reset(self, td):
        self.steps += 1
        action = td["action"]
        self.actions.append(action)
        terminal = self._state(
            td["observation"] + torch.cat([action, action * 2], -1),
            td["sensor", "clearance"] + 0.25,
        )
        terminal["reward"] = 2 * action + 3
        terminal["terminated"] = torch.tensor([[self.steps == 1], [False]])
        terminal["truncated"] = torch.tensor([[False], [self.steps == 1]])
        terminal["done"] = terminal["terminated"] | terminal["truncated"]
        # Both lanes auto-reset on the first transition for different reasons.
        # The first snapshot must contain terminal data, not the reset frame.
        nxt = (
            self._state(
                torch.tensor([[21.0, 23.0], [-31.0, -32.0]]),
                torch.tensor([[9.0], [8.0]]),
            )
            if self.steps == 1
            else terminal.clone()
        )
        return TensorDict({"next": terminal}, batch_size=self.batch_size), nxt


class _Value:
    def __call__(self, td):
        td["state_value"] = self.module(td["critic_features"])

    @staticmethod
    def module(features):
        return features[:, :1] * 0.125


class _Policy:
    value = _Value()
    prediction = None

    def __init__(self):
        self.inputs = []

    def actor(self, td):
        self.inputs.append(td["features"].clone())
        td["action"] = td["features"][:, :1] * 0.5
        td["memory_out"] = td["memory"].clone()


def _collect(enabled):
    cfg = Config(device="cpu", num_envs=2, dt=0.1, weight=0.5, capture_env_data=enabled)
    env, policy = _VectorEnv(), _Policy()
    with TargetSource(cfg) as source:
        sampler = Sampler(env, cfg, source)
        assert sampler.environment_snapshot is None
        batch = sampler.collect(policy, 3, evaluation=True)
        assert env.steps == 3
        snapshot = sampler.environment_snapshot
        sampler.collect(policy, 1, evaluation=True)
        assert sampler.environment_snapshot is snapshot
        assert env.steps == 4
    return env, policy, batch, snapshot


def test_capture_is_opt_in_and_never_changes_policy_inputs_or_transitions():
    assert Config().capture_env_data is False
    plain, policy, baseline, off = _collect(False)
    captured, other, actual, on = _collect(True)
    assert off is None and on is not None
    assert len(other.inputs) == len(policy.inputs) == 4
    for left, right in zip(policy.inputs, other.inputs, strict=True):
        assert left.shape == (2, 3)  # two observation columns and the goal
        assert torch.equal(left, right)
    for left, right in zip(plain.actions, captured.actions, strict=True):
        assert torch.equal(left, right)
    assert set(baseline.keys(True, True)) == set(actual.keys(True, True))
    for key in baseline.keys(True, True):
        assert torch.equal(actual[key], baseline[key]), key


def test_snapshot_copies_first_terminal_frame_not_reset_and_separates_rewards():
    env, _, batch, snapshot = _collect(True)
    values, metadata = snapshot
    expected = {
        "observation": [[2.0, 1.0], [-1.0, 5.0]],
        "action": [[1.0], [-0.5]],
        "next_observation": [[3.0, 3.0], [-1.5, 4.0]],
        "state/sensor/clearance": [[1.5], [4.25]],
        "next/sensor/clearance": [[1.75], [4.5]],
        "env_reward": [[5.0], [2.0]],
        "reward": [[0.5], [0.875]],
        "done": [[True], [True]],
        "terminated": [[True], [False]],
        "truncated": [[False], [True]],
    }
    assert torch.equal(
        batch["observation"][:, 1], torch.tensor([[21.0, 23.0], [-31.0, -32.0]])
    )
    assert torch.equal(
        env.buffers[0][1], torch.tensor(expected["state/sensor/clearance"])
    )
    assert torch.equal(
        env.buffers[1][1], torch.tensor(expected["next/sensor/clearance"])
    )
    # Simulate a vector environment reusing its buffers after the sampler returns.
    for pair in env.buffers:
        for tensor in pair:
            tensor.fill_(-999)
    for tensor in env.actions:
        tensor.zero_()
    for name, rows in expected.items():
        tensor = values[name]
        assert not tensor.requires_grad
        torch.testing.assert_close(tensor, torch.tensor(rows), rtol=0, atol=0, msg=name)
    assert set(values) == set(metadata)
    assert not any("token" in key or "_internal" in key for key in values)
    public = metadata["state/sensor/clearance"]
    assert public["available"] and public["reward_allowed"]
    assert public["unit"] is None and public["frame"] is None
    assert not metadata["reward"]["reward_allowed"]


def test_cancellation_before_a_step_never_produces_a_snapshot():
    cfg = Config(device="cpu", num_envs=2, dt=0.1, capture_env_data=True)
    env = _VectorEnv()
    with TargetSource(cfg) as source:
        sampler = Sampler(env, cfg, source)
        with pytest.raises(InterruptedError):
            sampler.collect(_Policy(), 1, evaluation=True, cancelled=lambda: True)
        assert env.steps == 0
        assert sampler.environment_snapshot is None


def test_callback_observes_first_step_only_and_gets_isolated_values():
    cfg = Config(device="cpu", num_envs=2, dt=0.1, weight=0.5, capture_env_data=True)
    env, captures = _VectorEnv(), []

    def consume(values, metadata):
        captures.append(env.steps)
        for tensor in values.values():
            tensor.zero_()

    with TargetSource(cfg) as source:
        sampler = Sampler(env, cfg, source)
        sampler.on_environment_snapshot = consume
        policy = _Policy()
        first = sampler.collect(policy, 2, evaluation=True)
        sampler.collect(policy, 1, evaluation=True)
        assert captures == [1]
        assert sampler.environment_snapshot is None
        assert torch.equal(
            first["next", "reward"][:, 0], torch.tensor([[0.5], [0.875]])
        )
        assert torch.equal(first["action"][:, 0], torch.tensor([[1.0], [-0.5]]))
        assert torch.equal(env.buffers[0][1], torch.tensor([[1.5], [4.25]]))


def test_full_first_step_round_trip_including_boolean_flags(tmp_path):
    from flowrl.env_snapshot import list_variables, read_variable, write_snapshot

    values, metadata = _collect(True)[-1]
    report = write_snapshot(tmp_path, values, metadata)
    assert list_variables(tmp_path) == report["variables"]
    assert read_variable(tmp_path, "reward")["values"] == [0.5, 0.875]
    assert read_variable(tmp_path, "env_reward")["values"] == [5, 2]
    assert read_variable(tmp_path, "terminated")["values"] == [True, False]
    assert read_variable(tmp_path, "state/sensor/clearance")["values"] == [1.5, 4.25]


def test_registered_scene_adapter_and_reset_are_separate():
    from types import SimpleNamespace

    from flowrl.isaac_fields import scene_fields
    from flowrl.providers import register_provider

    scene = {
        "robot": SimpleNamespace(
            data=SimpleNamespace(
                root_ang_vel_b=torch.ones(2, 3),
                joint_pos=torch.zeros(2, 4),
                token="hidden",
            )
        )
    }
    unregister = register_provider(
        _VectorEnv, lambda env, prefix, selected: scene_fields(scene, prefix, selected)
    )
    try:
        *_, (values, meta) = _collect(True)
        assert torch.equal(
            values["reset/observation"], torch.tensor([[21.0, 23.0], [-31.0, -32.0]])
        )
        assert not meta["reset/observation"]["reward_allowed"]
        assert meta["provider/angular_velocity"]["unit"] == "rad/s"
        assert meta["provider/angular_velocity"]["frame"] == "body"
        assert meta["provider/joint_position"]["unit"] is None
        assert "provider/token" not in values and "provider/ray_hits" not in values
        assert list(scene_fields(scene, selected={"provider/joint_position"})[0]) == [
            "joint_position"
        ]
    finally:
        unregister()


def test_info_masks_distinguish_missing_zero_and_reset(tmp_path):
    from flowrl.env_data import Transition
    from flowrl.env_snapshot import read_variable, write_snapshot

    tr = Transition(2)
    td = TensorDict(
        {
            "info": {
                "clearance": torch.tensor([0.0, 1.0]),
                "_clearance": torch.tensor([True, False]),
            }
        },
        [2],
    )
    tr.info(td, "info")
    td["info", "_clearance"].fill_(True)
    tr.info(td, "next_info")
    tr.reset(td, torch.tensor([False, True]))
    write_snapshot(tmp_path, tr.values, tr.metadata)
    assert read_variable(tmp_path, "info/clearance")["values"] == [0.0, None]
    assert read_variable(tmp_path, "next_info/clearance")["values"] == [0.0, 1.0]
    assert read_variable(tmp_path, "reset_info/clearance")["values"] == [None, 1.0]


def test_reward_source_subscription_after_first_snapshot_and_per_step_masks():
    from flowrl.providers import register_provider

    requested = []
    mask = torch.tensor([True, True])

    def provider(env, prefix, selected):
        requested.append(selected)
        data = {
            "clearance": torch.tensor([0.8, 1.1]) + env.steps,
            "unused": torch.ones(2),
        }
        return data, {"clearance": {"unit": "m", "mask": mask}}

    term = {
        "name": "净空",
        "source": "provider/clearance",
        "weight": -0.5,
        "subtract": "state/sensor/clearance",
    }
    cfg = Config(num_envs=2, dt=0.1, reward_terms=[term])
    unregister = register_provider(_VectorEnv, provider)
    try:
        with TargetSource(cfg) as source:
            sampler = Sampler(_VectorEnv(), cfg, source, audit="full")
            data = sampler.collect(_Policy(), 3, evaluation=True)
            assert requested == [None, {"provider/clearance"}, {"provider/clearance"}]
            assert sampler.cfg.capture_env_data and not cfg.capture_env_data
            assert "provider/unused" in sampler.environment_snapshot[0]
            assert set(data["reward_sources"].keys()) == {
                "provider/clearance",
                "state/sensor/clearance",
            }
            assert data["reward_sources", "provider/clearance"].shape == (2, 3)
            torch.testing.assert_close(
                data["reward_sources", "provider/clearance"][0],
                torch.tensor([0.8, 1.8, 2.8]),
            )
            mask[0] = False
            with pytest.raises(ValueError, match="provider/clearance"):
                sampler.collect(_Policy(), 1, evaluation=True)
    finally:
        unregister()
