"""Fixed-batch PPO must behave as if right padding were absent."""

import json
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from flowrl import Config, run
from flowrl.canvas import Graph, Op, gae
from flowrl.checkpoint import prepare_padding
from test_canvas import simple
from test_round2_modules import policy


def test_masked_summary_counts_only_valid_steps_and_keeps_camera_inputs():
    from flowrl.runner import summary

    x = torch.tensor([[[1.], [2.]], [[3.], [float("nan")]]])
    done = torch.tensor([[[False], [True]], [[True], [True]]])
    pixels = torch.zeros(2, 2, 4, 84, 84, dtype=torch.uint8)
    td = TensorDict(dict(
        _flowrl_valid=torch.tensor([[True, True], [True, False]]),
        env_reward=x, return_so_far=x, valid_next=~done, actual=x, tracking=x, goal=x + 2, pixels=pixels,
        next=dict(reward=-x, done=done, terminated=done, truncated=torch.zeros_like(done), pixels=pixels),
    ), [2, 2])
    assert summary(td) == dict(
        frames=3, episodes=2, mean_return=2.5, env_reward=2., reward=-2.,
        mae=2., tracking=1., truncated=0, terminated=2,
    )
    assert td["pixels"] is pixels and td["next", "pixels"] is pixels


@pytest.mark.parametrize("kind", ["RLGRU", "RLLSTM", "continuous"])
def test_padded_fixed_batch_ignores_poison(tmp_path, kind):
    continuous = kind == "continuous"
    cfg = Config(
        env_id="InvertedPendulum-v5" if continuous else "CartPole-v1",
        num_envs=2,
        steps=6,
        updates=1,
        eval_steps=0,
        output=str(tmp_path),
    )
    g = simple()[0] if continuous else policy(kind)
    initial = run(cfg, graph=g)
    root = Path(initial["run_dir"])
    saved = torch.load(root / "batch.pt", weights_only=True)
    valid = torch.arange(6)[None, :] < torch.tensor([[3], [5]])
    g.sample.params["padding"] = "right"

    def replay(poison, column):
        batch = TensorDict(saved["data"], saved["shape"]).clone()
        if poison:
            for t in batch.values(True, True):
                if t.is_floating_point():
                    t[~valid] = float("nan")
                elif t.dtype == torch.bool:
                    t[~valid] = True
                else:
                    t[~valid] = 1234567
        batch["mask"] = valid.unsqueeze(-1) if column else valid
        path = root / ("poison.pt" if poison else "clean.pt")
        torch.save(dict(saved, data=batch.to_dict()), path)
        result = run(cfg, graph=Graph(g.root, g.end, str(path)))
        assert result["history"][0]["frames"] == 8
        assert (
            len(json.loads((Path(result["run_dir"]) / "trace_1.json").read_text())) == 3
        )
        ck = torch.load(result["checkpoint"], weights_only=True)
        trace = next(
            t
            for t in result["canvas"]["trace"]
            if t["phase"] == "learn" and t["port"] == "vector"
        )
        assert trace["valid_steps"] == 8
        assert [
            [s["env"], s["time"]] for s in trace["samples"]
        ] == valid.nonzero().tolist()
        return result["history"][0], ck

    clean, base = replay(False, False)
    dirty, changed = replay(True, True)
    assert clean["loss"] == dirty["loss"]
    assert clean["ratio_error"] == dirty["ratio_error"]
    assert clean["sequence_check"] == dirty["sequence_check"]
    for key in ("optim", "modules"):
        torch.testing.assert_close(base[key], changed[key], atol=0, rtol=0)


def test_advantage_stops_at_prefix_and_keeps_valid_bootstrap():
    graph, *_ = simple()
    graph.fixed = "fixture"
    graph.sample.params["padding"] = "right"
    values = torch.tensor([[[2.0], [4.0], [99.0]], [[1.0], [2.0], [3.0]]])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    done = torch.zeros_like(values, dtype=torch.bool)
    terminal = done.clone()
    terminal[1, -1] = done[1, -1] = True
    td = TensorDict(
        dict(
            action=torch.zeros(2, 3, dtype=torch.long),
            state_value=values,
            elapsed_ratio=torch.ones_like(values),
            collector=dict(mask=valid),
            next=dict(
                done=done,
                terminated=terminal,
                state_value=values * 2,
                reward=torch.ones_like(values),
            ),
        ),
        [2, 3],
    )
    batch = prepare_padding(td, graph)
    adv, target = gae(batch, {"gamma": 0.75, "lam": 0.5})
    # Nonterminal cutoff bootstraps with 8, while the true terminal ignores 6.
    assert target[0, 1].item() == 7 and target[1, 2].item() == 1
    assert adv[0, 0].item() == 1 + 0.75 * 4 - 2 + 0.75 * 0.5 * (7 - 4)
    assert adv[0, 2].item() == 0


def test_reject_non_prefix_ambiguous_masks_and_custom_functions():
    graph, *_ = simple()
    graph.fixed = "fixture"
    graph.sample.params["padding"] = "right"
    td = TensorDict(dict(action=torch.zeros(2, 3, dtype=torch.long)), [2, 3])
    for mask in (
        torch.tensor([[1, 0, 1], [1, 1, 0]], dtype=torch.bool),
        torch.zeros(2, 3, dtype=torch.bool),
        torch.ones(2, 3),
        torch.ones(2, 3, 2, dtype=torch.bool),
    ):
        td["mask"] = mask
        with pytest.raises(ValueError, match="padding"):
            prepare_padding(td, graph)
    td["mask"] = torch.tensor([[1, 0, 0], [1, 1, 0]], dtype=torch.bool)
    td["valid"] = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="矛盾"):
        prepare_padding(td, graph)
    del td["valid"]
    with pytest.raises(ValueError, match="自定义奖励"):
        prepare_padding(td, graph, lambda ctx: ctx["reward"])
    graph.nodes["custom"] = Op("custom", "RLFunction", {}, {})
    with pytest.raises(ValueError, match="RLFunction"):
        prepare_padding(td, graph)


def test_rectangular_prefix_matches_physically_cropped_batch(tmp_path, monkeypatch):
    from dataclasses import replace
    from flowrl import checkpoint

    cfg = Config(
        env_id="CartPole-v1",
        num_envs=2,
        steps=6,
        updates=1,
        eval_steps=0,
        output=str(tmp_path),
    )
    g = policy("RLLSTM")
    root = Path(run(cfg, graph=g)["run_dir"])
    saved = torch.load(root / "batch.pt", weights_only=True)
    g.sample.params["padding"] = "right"
    td = TensorDict(saved["data"], saved["shape"])
    path = root / "rect.pt"
    torch.save(dict(saved, data=td[:, :3].to_dict(), shape=[2, 3]), path)
    short = run(replace(cfg, steps=3), graph=Graph(g.root, g.end, str(path)))
    td["valid"] = (torch.arange(6) < 3).expand(2, -1)
    torch.save(dict(saved, data=td.to_dict()), path)
    # The loader has already cleaned every field, including any camera streams.
    def clean_once(data, *args):
        assert "_flowrl_valid" not in data
        return prepare_padding(data, *args)

    monkeypatch.setattr(checkpoint, "prepare_padding", clean_once)
    padded = run(cfg, graph=Graph(g.root, g.end, str(path)))
    assert padded["history"][0]["loss"] == pytest.approx(
        short["history"][0]["loss"], abs=1e-6
    )
    states = [torch.load(r["checkpoint"], weights_only=True) for r in (short, padded)]
    torch.testing.assert_close(
        states[0]["modules"], states[1]["modules"], atol=1e-6, rtol=1e-6
    )
    td["_flowrl_valid"] = td["valid"]
    torch.save(dict(saved, data=td.to_dict()), path)
    with pytest.raises(ValueError, match="内部字段"):
        run(cfg, graph=Graph(g.root, g.end, str(path)))
