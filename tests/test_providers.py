"""Public providers, batched signals and presence masks on synthetic data."""

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from flowrl.env_data import Transition
from flowrl.env_snapshot import read_variable, write_snapshot
from flowrl.providers import publish, publish_provider, register_provider


def test_registered_reader_receives_only_its_selected_paths_and_unregisters():
    class Local:
        def __init__(self):
            self.clearance = torch.tensor([1.4, 2.1])

        def __getattr__(self, name):
            pytest.fail("do not inspect the environment")

    class Other(Local):
        pass

    requested = []

    def read(env, prefix, selected):
        requested.append((prefix, selected))
        return {"scan": {"clearance": env.clearance, "unused": torch.zeros(3)}}, {
            "scan/clearance": {"unit": "m", "frame": "body"}
        }

    env = Local()
    t = Transition(2)
    assert not publish_provider(t, "provider", env)
    remove = register_provider(Local, read)
    wanted = {"provider/scan/clearance", "info/value"}
    try:
        with pytest.raises(ValueError):
            register_provider(Local, read)
        assert not publish_provider(t, "provider", Other())
        assert not publish_provider(t, "provider", env, selected={"info/value"})
        assert publish_provider(t, "provider", env, selected=wanted)
        assert requested == [("provider", frozenset({"provider/scan/clearance"}))]
        assert set(t.values) == {"provider/scan/clearance"}
        assert t.metadata["provider/scan/clearance"]["unit"] == "m"
        env.clearance.zero_()
        assert t.values["provider/scan/clearance"].tolist() == pytest.approx([1.4, 2.1])
    finally:
        remove()
    assert not publish_provider(t, "provider", env)
    assert publish_provider(
        t, "next_provider", env, reader=read, selected={"next_provider/scan/clearance"}
    )


def test_missing_lane_nonfinite_and_real_zero_are_distinguished(tmp_path):
    t = Transition(3)
    rows = [
        {"scan": {"clearance": torch.tensor(0.0), "rays": torch.ones(2, 3)}},
        {"coverage": np.float32(0.5)},
        {"scan": {"clearance": 1.25, "rays": torch.zeros(2, 3)}, "coverage": float("inf")},
    ]
    publish(t, "info", rows, {"scan/clearance": {"unit": "m", "frame": "body"}})
    key = "info/scan/clearance"
    assert t.values[key].shape == (3,)
    assert t.metadata[key]["mask"].tolist() == [True, False, True]
    assert t.values["info/scan/rays"].shape == (3, 2, 3)
    assert not t.metadata["info/scan/rays"]["reward_allowed"]
    write_snapshot(tmp_path, t.values, t.metadata)
    v = read_variable(tmp_path, key)
    assert v["values"] == [0, None, 1.25] and v["valid"] == [True, False, True]
    assert v["missing_count"] == 1 and v["unit"] == "m" and not v["reward_allowed"]
    w = read_variable(tmp_path, "info/coverage")
    assert w["values"] == [None, 0.5, None] and w["valid"] == [False, True, True]
    assert w["nonfinite_count"] == 1 and w["missing_count"] == 1


def test_masks_intersect_without_becoming_fields():
    t = Transition(4)
    rows = {
        "_sensor": np.array([True, False, True, True]),
        "sensor": {"altitude": [1.0, 2.0, 3.0, 4.0], "_altitude": [True, True, False, True]},
    }
    publish(
        t, "next_info", rows, {"sensor/altitude": {"mask": torch.tensor([True, True, True, False])}}
    )
    assert set(t.values) == {"next_info/sensor/altitude"}
    assert t.metadata["next_info/sensor/altitude"]["mask"].tolist() == [True, False, False, False]


def test_sources_are_separate_and_duplicate_cannot_partially_publish():
    t = Transition(2)
    publish(t, "info", {"clearance": [0.0, 1.0]})
    publish(t, "next_info", {"clearance": [2.0, 3.0]})
    publish(t, "reset_info", {"clearance": [4.0, 5.0]})
    with pytest.raises(ValueError, match="重复"):
        publish(t, "info", {"also": torch.ones(2), "clearance": [6.0, 7.0]})
    assert "info/also" not in t.values
    assert [v[0].item() for v in t.values.values()] == [0, 2, 4]


def test_public_tensordict_and_numpy_arrays():
    t = Transition(2)
    td = TensorDict(
        {"scan": {"rays": torch.arange(6).reshape(2, 3)}, "token": torch.tensor([1, 2])}, [2]
    )
    publish(t, "sensors", td)
    arr = np.arange(4).reshape(2, 2)[:, ::-1]
    publish(t, "provider", {"clock": 1.2, "array": arr}, {"clock": {"reward_allowed": False}})
    assert t.values["sensors/scan/rays"].shape == (2, 3)
    assert "sensors/token" not in t.values
    assert t.values["provider/array"].tolist() == arr.tolist()
    assert not t.metadata["provider/clock"]["reward_allowed"]


def test_private_objects_credentials_and_secrets_never_enter_columns():
    class Opaque:
        def __getattribute__(self, name):
            pytest.fail("must not convert, inspect or traverse unknown objects")

    t = Transition(1)
    publish(
        t,
        "provider",
        {
            "ok": 1,
            "secret": 2,
            "session_token": 3,
            "_internal": 4,
            "environ": {"values": 5},
            "private": {"public": 6},
            "credential": 7,
            "../x": 8,
            "description": "test",
            "opaque": Opaque(),
            "objarray": np.array(["hidden"], dtype=object),
        },
    )
    assert list(t.values) == ["provider/ok"]


@pytest.mark.parametrize(
    "bad",
    [
        [{"a": 1}],
        [{"a": [1, 2]}, {"a": [3]}],
        {"a": [1, 2, 3]},
        {"a": [1, 2], "_a": [1, 0]},
        {f"field{i}": 1 for i in range(257)},
    ],
)
def test_reject_ragged_oversized_or_invalid_batches(bad):
    t = Transition(2)
    with pytest.raises(ValueError):
        publish(t, "info", bad)
    assert not t.values


def test_sensitive_keys_are_excluded_from_public_provider_tree():
    keys = ["ghp_", "sk-", "github_pat_"]
    values = {prefix + "x" * 12: 1.0 for prefix in keys}
    values["clearance"] = 2.0
    step = Transition(1)
    publish(step, "provider", [values])
    assert list(step.values) == ["provider/clearance"]
