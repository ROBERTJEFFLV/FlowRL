"""Off-policy recurrent replay uses real contiguous windows and behavior snapshots."""

from copy import deepcopy

import pytest
import torch

from check_execution import detailed
from flowrl.canvas import Frame, Graph
from test_round2_modules import op, policy, session
from test_trace_contract import exported


def recurrent(kind="RLGRU", *, length=3, capacity=12, size=4, steps=4):
    base = policy(kind)
    base.sample.params.update(steps=steps, updates=1)
    replay = op(
        "ring",
        "RLReplay",
        dict(size=size, capacity=capacity, sequence=length),
        batch=base.root,
    )
    loss = op("mean", "RLMath", dict(op="mean"), a=base.nodes["memory"]["y"])
    step = op("opt", "RLOptimize", dict(lr=0.001), loss=loss["out"])
    return Graph(replay["batch"], step["step"])


@pytest.mark.parametrize("kind", ["RLGRU", "RLLSTM"])
def test_subsequence_uses_recorded_initial_state(tmp_path, kind, monkeypatch):
    graph = recurrent(kind)
    with session(tmp_path, graph) as (sim, learner):
        batch = sim.collect(learner, 4)
        # Exclude t=0 so every sampled window starts mid-episode.
        batch["next_boundary"][:, 0] = True
        optimize = learner.optimize

        def verify(node, sample):
            assert sample.batch_size == (4, 3)
            assert not sample["is_init"].any()

            def replay(td):
                frame = Frame(learner, td, "shape")
                frame.get(graph.nodes["memory"]["y"])
                return torch.cat([frame.state[k] for k in graph.states], -1)

            expected = sample["memory_out"]
            torch.testing.assert_close(replay(sample), expected)
            changed = sample.clone()
            changed["memory"][:, 1:] += 1
            torch.testing.assert_close(replay(changed), expected)
            for part in graph.states.values():
                changed = sample.clone()
                changed["memory"][:, 0, part] += 1
                assert not torch.allclose(replay(changed), expected)
            return optimize(node, sample)

        monkeypatch.setattr(learner, "optimize", verify)
        result = learner.update(batch, 1)
        assert result["steps"][0]["delta"]["memory"] > 0
        actual = learner.evidence()
        assert detailed(exported(graph), actual)["trace_schema"] == 2
        corrupt = deepcopy(actual)
        row = next(t for t in corrupt["trace"] if t["node"] == "ring")
        row["samples"][1]["step"] += 1
        with pytest.raises(AssertionError):
            detailed(exported(graph), corrupt)


def test_wrap_restore_and_replay_addresses(tmp_path):
    graph = recurrent(capacity=6)
    with session(tmp_path, graph) as (sim, learner):
        batch = sim.collect(learner, 4)
        learner.update(batch, 1)
        detailed(exported(graph), learner.evidence())
        rows = next(t for t in learner.trace if t["node"] == "ring")
        assert rows["batch_axes"] == ["replay_index", "time"]
        for start in range(0, 12, 3):
            window = rows["samples"][start : start + 3]
            assert {s["env"] for s in window} == {1}
            assert [s["time"] for s in window] == [0, 1, 2]
            assert [s["replay_index"] for s in window] in ([4, 5, 0], [5, 0, 1])
        state = learner.replay_state()
        assert int(state["writer"]["_cursor"]) == 2
        restored = learner._new_replay()
        learner.load_replay(state, into=restored)
        second = sim.collect(learner, 4)
        torch.manual_seed(112)
        reference = learner._sample_replay(learner.buffer, second)
        torch.manual_seed(112)
        resumed = learner._sample_replay(restored, second)
        torch.testing.assert_close(resumed.to_dict(), reference.to_dict())
        assert resumed["behavior_version"].eq(1).all()
        del state["slots"]["replay_end"]
        with pytest.raises(ValueError, match="序列边界"):
            learner.load_replay(state, into=learner._new_replay())


def test_replay_restore_before_parameter_write(tmp_path, monkeypatch):
    with session(tmp_path, recurrent(capacity=6)) as (sim, learner):
        learner.update(sim.collect(learner, 4), 1)
        path = tmp_path / "resume.pt"
        learner.save(path, 1)
        assert learner.restore(path, True) == 1
        before = learner.replay_state()
        monkeypatch.setattr(torch.nn.Module, "load_state_dict", lambda *_: pytest.fail("partial restore"))
        for damage in ("mask_dtype", "cursor", "missing_mask"):
            doc = torch.load(path, weights_only=True)
            ring = doc["replay"]
            if damage == "missing_mask":
                del ring["slots"]["replay_end"]
            elif damage == "mask_dtype":
                ring["slots"]["replay_end"] = ring["slots"]["replay_end"].float()
            else:
                ring["writer"]["_cursor"] = 1.5
            bad = tmp_path / f"{damage}.pt"
            torch.save(doc, bad)
            with pytest.raises(ValueError, match="序列边界|写指针"):
                learner.restore(bad, True)
            torch.testing.assert_close(before, learner.replay_state())


def test_replay_breaks_and_short_episodes(tmp_path):
    graph = recurrent()
    with session(tmp_path, graph) as (sim, learner):
        original = sim.collect(learner, 4)
        for key in (
            "step_id",
            "episode_id",
            "env_id",
            "behavior_version",
            "boundary",
            "is_init",
            "next_boundary",
            ("next", "done"),
        ):
            data = original.clone()
            if data[key].dtype == torch.long:
                data[key][:, 2:] += 1
            else:
                data[key][:, 1 if key in ("next_boundary", ("next", "done")) else 2] = (
                    True
                )
            with pytest.raises(ValueError, match="连续"):
                learner._sample_replay(learner._new_replay(), data)
        del original["env_id"]
        with pytest.raises(ValueError, match="来源"):
            learner._sample_replay(learner._new_replay(), original)
    with session(tmp_path, graph, max_steps=2) as (sim, learner):
        with pytest.raises(ValueError, match="连续"):
            learner.update(sim.collect(learner, 4), 1)
        assert learner.version == 0


def test_replay_refuses_invalid_modes():
    for params in (
        dict(capacity=2),
        dict(steps=2),
        dict(length=0),
        dict(length=1),
        dict(size=0),
    ):
        with pytest.raises(ValueError, match="RLReplay"):
            recurrent(**params)
    base = policy()
    replay = op(
        "ring", "RLReplay", dict(capacity=8, size=2, sequence=2), batch=base.root
    )
    for kind in ("RLClip", "RLGAE", "RLProbability"):
        base.nodes["clip"].kind = kind
        with pytest.raises(ValueError, match="on-policy"):
            Graph(replay["batch"], base.end)
