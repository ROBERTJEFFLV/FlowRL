"""Use the same TorchRL physics and optimizer plan in rollout and backward."""

import os
from pathlib import Path

import pytest
import torch

from flowrl import Config, run
from flowrl.canvas import Graph
from flowrl.pendulum import Dynamics
from flowrl.rollout import check_next
from test_canvas import op, simple
from test_round2_modules import policy


def settings(tmp_path, **overrides):
    return Config(
        **(
            dict(
                env_id="TorchRL-Pendulum-v0",
                steps=6,
                num_envs=8,
                max_steps=3,
                updates=1,
                output=str(tmp_path),
                eval_steps=0,
            )
            | overrides
        )
    )


def test_continuous_collector_reuses_bounds_and_refreshes_parameters(tmp_path, monkeypatch):
    from flowrl.canvas import Frame

    policy = Frame.policy
    draws = []

    def observe(frame):
        dist = policy(frame)
        if frame.phase == "collect":
            draws.append((dist, dist.loc.clone(), dist.scale.clone()))
        return dist

    monkeypatch.setattr(Frame, "policy", observe)
    result = run(settings(tmp_path), graph=simple()[0])
    assert len(draws) == 6
    assert len({id(dist) for dist, _, _ in draws}) == 1
    assert not torch.equal(draws[0][1], draws[-1][1])
    assert not torch.equal(draws[0][2], draws[-1][2])
    assert result["history"][0]["ratio_error"] <= 2e-3


@pytest.mark.parametrize("shared", [False, True])
def test_next_observation_uses_one_host_check_and_preserves_terminal_rules(shared):
    from torch.utils._python_dispatch import TorchDispatchMode

    class ScalarReads(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                self.count += 1
            return func(*args, **(kwargs or {}))

    obs = torch.tensor([[1., 2.], [float("nan"), 4.]])
    critic = obs if shared else torch.ones(2, 3)
    terminal = torch.tensor([[False], [True]])
    with ScalarReads() as reads:
        valid = check_next(obs, critic, terminal, False)
    assert reads.count == 1
    assert valid.tolist() == [[True], [False]]
    with pytest.raises(ValueError, match="Nonfinite"):
        check_next(obs, critic, terminal, True)
    with pytest.raises(ValueError, match="Nonfinite"):
        check_next(obs, critic, torch.zeros_like(terminal), False)
    critic[0, 0] = float("inf")
    with pytest.raises(ValueError, match="Nonfinite"):
        check_next(obs, critic, terminal, False)


def test_same_torchrl_dynamics_and_gradient(tmp_path):
    r = run(settings(tmp_path), graph=simple()[0])
    assert r["history"][0]["truncated"] == 16
    assert r["physics"]["workers"] == "tensor"
    batch = torch.load(Path(r["run_dir"]) / "batch.pt", weights_only=True)["data"]
    engine = Dynamics("cpu")
    state = batch["observation"]
    action = batch["action"].requires_grad_()
    nxt, reward = engine(state, action)
    torch.testing.assert_close(nxt, batch["next"]["observation"])
    torch.testing.assert_close(reward, batch["env_reward"])
    u = torch.tensor([[[0.7]]], dtype=torch.double, requires_grad=True)
    x = torch.tensor([[[0.2, 0.15]]], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(engine, (x, u))
    assert torch.autograd.grad(nxt.sum(), action)[0].abs().sum() > 0


def test_physics_loop_changes_actor_without_real_env_gradients(tmp_path):
    g, shared, *_ = simple()
    obs = shared.inputs["x"]
    fields = op("RLLoopFields", "body")
    force = op("RLLayer", "torque", x=fields["state"])
    force.params.update(kind="linear", width=1)
    physical = op("RLPendulum", "step", state=fields["state"], action=force["out"])
    cost = op("RLMath", "cost", a=physical["reward"])
    cost.params["op"] = "negative"
    loop = op(
        "RLLoop",
        "roll",
        initial=obs,
        next_state=physical["next_state"],
        action=force["out"],
        cost=cost["out"],
    )
    loop.params.update(horizon=5, bptt=0)
    g.end.node.inputs.update(loss=loop["loss"], parameters=force["model"])
    r = run(settings(tmp_path), graph=Graph(g.root, g.end))
    s = r["history"][0]["steps"][0]
    assert s["delta"]["torque"] > 0 and s["action_grad"] > 0
    assert s["delta"]["actor"] == 0
    rows = [e for e in s["edge_gradients"] if e["target"] == "step.action"]
    assert [e["time"] for e in rows] == list(range(5))
    assert [e["source_call"] for e in rows] == [1, 2, 3, 4, 5]
    assert all(e["norm"] > 0 for e in rows)


@pytest.mark.parametrize("kind", ["RLGRU", "RLLSTM"])
def test_minibatches_shuffle_environments_not_history(tmp_path, kind):
    cfg = settings(tmp_path, num_envs=7)
    base = policy(kind)
    base.end.node.params.update(repeats=2, minibatch_envs=3)
    graph = Graph(base.root, base.end)
    first = run(cfg, graph=graph)
    h = first["history"][0]
    assert h["optimizer_steps"] == 6 and h["update_frames"] == 84
    assert h["pipeline_fps"] > 0 and h["update_fps"] > 0
    assert [s["environments"] for s in h["steps"]] == [3, 3, 1] * 2
    calls = [
        t
        for t in first["canvas"]["trace"]
        if t["phase"] == "learn" and t["node"] == "input" and t["port"] == "vector"
    ]
    assert [t["shape"][:2] for t in calls] == [[3, 6], [3, 6], [1, 6]] * 2
    for i in (0, 3):
        ids = [
            s["env"] for c in calls[i : i + 3] for s in c["samples"] if s["time"] == 0
        ]
        assert sorted(ids) == list(range(7))
    batch = Path(first["run_dir"]) / "batch.pt"
    repeat = run(cfg, graph=Graph(base.root, base.end, str(batch)))
    assert repeat["canvas"]["environment_steps"] == 0
    assert repeat["history"][0]["pipeline_fps"] is None
    for k in ("modules", "optim"):
        torch.testing.assert_close(
            *(
                torch.load(r["checkpoint"], weights_only=True)[k]
                for r in (first, repeat)
            ),
            rtol=0,
            atol=0,
        )


def test_schedule_survives_resume_and_skips_empty_update(tmp_path):
    g, *_ = simple()
    g.end.node.params.update(every=2, start_at=2)
    graph = Graph(g.root, g.end)
    result = run(settings(tmp_path, updates=3), graph=graph)
    assert [h["optimizer_steps"] for h in result["history"]] == [0, 1, 0]
    assert result["hardware"]["gradient_devices"] == ["cpu"]
    assert result["history"][0]["loss"] is None
    assert result["history"][0]["steps"][0]["skipped"]
    assert result["canvas"]["version"] == 1
    resumed = run(
        settings(tmp_path, updates=3, checkpoint=result["checkpoint"]), graph=graph
    )
    assert [h["optimizer_steps"] for h in resumed["history"]] == [1, 0, 1]
    assert resumed["canvas"]["version"] == 3
    assert result["canvas"]["graph_id"] == resumed["canvas"]["graph_id"]


def test_cpu_does_not_silently_ignore_bf16(tmp_path):
    g, *_ = simple()
    g.sample.params["precision"] = "bf16"
    with pytest.raises(ValueError, match="bf16"):
        run(settings(tmp_path), graph=Graph(g.root, g.end))


@pytest.mark.skipif(
    os.environ.get("FLOWRL_SCALE_TEST") != "1" and not torch.cuda.is_available(),
    reason="use FLOWRL_DEVICE=cpu bash verify.sh --tensor for the CPU scale test",
)
def test_tensor_scale(tmp_path):
    device = (
        os.environ.get("FLOWRL_DEVICE", "cuda:0")
        if os.environ.get("FLOWRL_SCALE_TEST") == "1"
        else "cuda:0"
    )
    precisions = ["fp32"]
    if device.startswith("cuda"):
        with torch.cuda.device(device):
            device = f"cuda:{torch.cuda.current_device()}"
            if torch.cuda.is_bf16_supported(including_emulation=False):
                precisions.append("bf16")
    assert device == "cpu" or device.startswith("cuda:")
    for precision in precisions:
        g, *_ = simple()
        g.sample.params["precision"] = precision
        g.end.node.params.update(minibatch_envs=128, repeats=2)
        cfg = settings(
            tmp_path, device=device, num_envs=1024, steps=32, updates=2, max_steps=200
        )
        r = run(cfg, graph=Graph(g.root, g.end, audit="off"))
        assert r["physics"]["device"] == device
        assert r["physics"]["workers"] == "tensor"
        hw = r["hardware"]
        assert hw["gradient_devices"] == hw["parameter_devices"] == [device]
        assert hw["observation_device"] == hw["loss_device"] == device
        assert (
            r["canvas"]["environment_steps"] == 65536 and r["canvas"]["version"] == 32
        )
        h = r["history"][-1]
        print(
            device,
            precision,
            {
                k: h.get(k)
                for k in (
                    "pipeline_fps",
                    "update_fps",
                    "cuda_peak_mib",
                    "ratio_error",
                    "optimizer_steps",
                    "loss",
                )
            },
        )
        if device.startswith("cuda"):
            assert (
                h["cuda_peak_mib"] > 0
                and hw["cuda_smoke"]
                and hw["cuda_runtime"] == "12.8"
            )
        for row in r["history"]:
            assert row["optimizer_steps"] == 16 and row["update_frames"] == 65536
            assert row["grad_norm"] > 0 and row["ratio_error"] < 2e-3
            assert row["precision"] == precision and row["pipeline_fps"] > 0


def test_shape_and_ratio_checks_obey_minibatch_bound(tmp_path, monkeypatch):
    from flowrl.canvas import Frame

    seen = []
    original = Frame.compute

    def observe(frame, node):
        if node.kind == "RLLayer" and frame.td.ndim == 2:
            seen.append((frame.phase, node.id, frame.td.shape[0]))
        return original(frame, node)

    monkeypatch.setattr(Frame, "compute", observe)
    g, *_ = simple()
    g.end.node.params.update(minibatch_envs=3)
    run(settings(tmp_path, num_envs=7), graph=Graph(g.root, g.end))
    assert max(n for _, _, n in seen) <= 3, seen
    assert [n for phase, node, n in seen if phase == "check" and node == "actor"] == [
        3,
        3,
        1,
    ]


def test_partition_does_not_advance_sampler_rng_in_preflight(tmp_path):
    batches = []
    for width in (0, 3):
        g, *_ = simple()
        g.end.node.params.update(minibatch_envs=width)
        r = run(settings(tmp_path), graph=Graph(g.root, g.end))
        batches.append(
            torch.load(Path(r["run_dir"]) / "batch.pt", weights_only=True)["data"]
        )
    for key in ("observation", "action", "action_log_prob"):
        torch.testing.assert_close(batches[0][key], batches[1][key], rtol=0, atol=0)


@pytest.mark.parametrize("audit", ["summary", "full", "off"])
def test_minibatch_provenance_survives_truncated_trace(tmp_path, audit):
    # 3 x 6 exceeds the 16-sample scope preview. Time crosses two resets.
    g, *_ = simple()
    g.end.node.params.update(repeats=2, minibatch_envs=3)
    result = run(settings(tmp_path, num_envs=7), graph=Graph(g.root, g.end, audit=audit))
    steps = result["history"][0]["steps"]
    if audit == "off":
        assert not any("env_ids" in step for step in steps)
        return
    for epoch in (1, 2):
        rows = [step for step in steps if step["epoch"] == epoch]
        assert [len(row["env_ids"]) for row in rows] == [3, 3, 1]
        assert sorted(i for row in rows for i in row["env_ids"]) == list(range(7))
        assert all(row["time_steps"] == 6 and row["ordered"] for row in rows)
