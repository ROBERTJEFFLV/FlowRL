"""Counterexamples for explicit h/c ports. FP32 evaluation uses absolute error 1e-5."""

import pytest
import torch
from torch import nn
from examples.differentiable import central_difference, terminal_loss
from flowrl.memory import Memory


@pytest.mark.parametrize("kind", ("gru", "lstm", "cell"))
def test_step_sequence_and_staggered_resets(kind):
    torch.manual_seed(7)
    batch, count, width, hidden, layers = 2, 9, 4, 5, 2
    model = Memory(kind, width, hidden, layers)
    model.initial = -0.125
    x = torch.randn(batch, count, width, requires_grad=True)
    reset = torch.zeros(batch, count, 1, dtype=torch.bool)
    # One timeout and one terminal. Both reset before the next policy call.
    reset[0, 3], reset[1, 6] = True, True
    h = torch.randn(batch, hidden * layers)
    c = torch.randn_like(h) if kind == "lstm" else None
    starts_h, starts_c = [], []
    actor, critic = nn.Linear(hidden, 3), nn.Linear(hidden, 1)
    online = []
    with torch.no_grad():
        for i in range(count):
            starts_h.append(h)
            if c is not None:
                starts_c.append(c)
            y, h, c = model(x[:, i], h, c, reset[:, i])
            online.append((actor(y).softmax(-1), critic(y), h, c))
    # A rollout boundary inside both episodes. Replay each batch from its snapshot.
    for start, end in ((0, 5), (5, count)):
        states = torch.stack(starts_h[start:end], 1)
        cells = torch.stack(starts_c[start:end], 1) if starts_c else None
        y, out_h, out_c = model(x[:, start:end], states, cells, reset[:, start:end])
        for field, actual in enumerate((actor(y).softmax(-1), critic(y), out_h, out_c)):
            if actual is None:
                assert not starts_c
                continue
            reference = torch.stack([o[field] for o in online[start:end]], 1)
            torch.testing.assert_close(actual, reference, atol=1e-5, rtol=0)
    _, hs, cs = model(x, starts_h[0], starts_c[0] if starts_c else None, reset)
    loss = hs[:, -1].sum()
    if cs is not None:
        loss = loss + cs[:, -1].sum()
    full = torch.autograd.grad(loss, x)[0]
    for row, boundary in enumerate((3, 6)):
        assert full[row, :boundary].count_nonzero() == 0
        assert full[row, boundary].norm() > 0
        other = 1 - row
        altered = reset.clone()
        altered[row] = False
        _, replay_h, replay_c = model(
            x, starts_h[0], starts_c[0] if starts_c else None, altered
        )
        torch.testing.assert_close(replay_h[other], hs[other])
        if cs is not None:
            torch.testing.assert_close(replay_c[other], cs[other])
        assert not torch.allclose(replay_h[row, boundary], hs[row, boundary])
    for option in ({"bptt": 7}, {"sequence": 7}):
        _, cut_h, cut_c = model(
            x, starts_h[0], starts_c[0] if starts_c else None, reset, **option
        )
        torch.testing.assert_close(cut_h, hs)
        if cs is not None:
            torch.testing.assert_close(cut_c, cs)
        grad = torch.autograd.grad(cut_h[:, -1].sum(), x)[0]
        assert grad[:, :7].count_nonzero() == 0
        assert (grad[:, 7].norm(dim=-1) > 0).all()


def test_replay_uses_snapshots_only_at_subsequence_boundaries():
    model = Memory("gru", 2, 3)
    x = torch.randn(2, 8, 2, requires_grad=True)
    snapshots = torch.randn(2, 8, 3)
    y = model(x, snapshots, sequence=5, bptt=2)[0]
    snapshots[:, [1, 2, 3, 4, 6, 7]] = float("nan")
    repeated = model(x, snapshots, sequence=5, bptt=2)[0]
    torch.testing.assert_close(y, repeated)
    # The first cut in the second subsequence is at t=7, independent of t=0.
    grad = torch.autograd.grad(repeated[:, 6].sum(), x, retain_graph=True)[0]
    assert grad[:, :5].count_nonzero() == 0
    assert (grad[:, 5].norm(dim=-1) > 0).all()
    final = torch.autograd.grad(repeated[:, 7].sum(), x)[0]
    assert final[:, :7].count_nonzero() == 0


def test_padding_preserves_hidden_and_blocks_gradients():
    model = Memory("lstm", 3, 2)
    x = torch.randn(2, 4, 3)
    x[0, 2:] = float("nan")
    x.requires_grad_()
    valid = torch.ones(2, 4, 1, dtype=torch.bool)
    valid[0, 2:] = False
    y, h, c = model(x, valid=valid)
    assert not y[0, 2:].count_nonzero()
    for seq in h, c:
        torch.testing.assert_close(seq[0, -1], seq[0, 1])
    grad = torch.autograd.grad(y.square().sum(), (x, *model.parameters()))
    assert all(torch.isfinite(g).all() for g in grad)
    assert grad[0][0, 2:].count_nonzero() == 0


def test_cell_matches_pytorch_and_gate_edit_changes_forward_and_backward():
    torch.manual_seed(8)
    reference = nn.GRU(3, 4, num_layers=2, batch_first=True).double()
    editable = Memory("cell", 3, 4, layers=2).double()
    for layer, cell in enumerate(editable.cells):
        cell.load_state_dict(
            {name: getattr(reference, f"{name}_l{layer}") for name in cell.state_dict()}
        )
    x = torch.randn(2, 7, 3, dtype=torch.float64, requires_grad=True)
    h = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    rh = h.view(2, 2, 4).transpose(0, 1).contiguous()
    expected, last = reference(x, rh)
    y, hs, _ = editable(x, h)
    torch.testing.assert_close(y, expected, atol=1e-12, rtol=0)
    torch.testing.assert_close(hs[:, -1], last.transpose(0, 1).reshape(2, -1))
    grads = torch.autograd.grad(y.sum(), (x, h, *editable.parameters()))
    ref = torch.autograd.grad(expected.sum(), (x, h, *reference.parameters()))
    for left, right in zip(grads, ref, strict=True):
        torch.testing.assert_close(left, right, atol=1e-12, rtol=0)

    def different_gate(a, b, prev):
        ir, iz, inn = a.chunk(3, -1)
        hr, hz, hn = b.chunk(3, -1)
        # Reroute the update gate to read the reset projection.
        reset, update = (ir + hr).sigmoid(), (ir + hz).sigmoid()
        return (1 - update) * (inn + reset * hn).tanh() + update * prev

    editable.cell_fn = different_gate
    edited, _, _ = editable(x, h)
    assert not torch.allclose(edited, y)
    assert not torch.allclose(torch.autograd.grad(edited.sum(), x)[0], grads[0])


def test_shape_and_input_errors_are_local():
    model = Memory("gru", 2, 5, layers=2)
    with pytest.raises(ValueError, match="h_in"):
        model(torch.zeros(1, 2), torch.zeros(1, 5))
    with pytest.raises(ValueError, match="x"):
        model(torch.zeros(1, 3))
    with pytest.raises(ValueError, match="c_in"):
        model(torch.zeros(1, 2), c=torch.zeros(1, 10))
    with pytest.raises(ValueError, match="reset"):
        model(torch.zeros(1, 2), reset=torch.ones(2, 1, dtype=torch.bool))
    with pytest.raises(ValueError, match="cell"):
        Memory("cell", 2, 5, cell_fn=lambda a, b, h: a)(torch.zeros(1, 2))


def test_finite_difference_with_fixed_cut_point():
    actions = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    fixed = actions[0].detach()
    for cut, expected in ((False, [6.0, 6.0]), (True, [0.0, 6.0])):
        target = terminal_loss(actions, cut=cut)
        assert target.item() == 9
        grad = torch.autograd.grad(target, actions)[0]
        fn = (lambda a: (fixed + a[1]).square()) if cut else terminal_loss
        torch.testing.assert_close(
            grad, central_difference(fn, actions), atol=1e-8, rtol=0
        )
        assert grad.tolist() == expected


def test_lstm_distinct_carry_and_initial_values():
    model = Memory("lstm", 3, 4)
    model.h_initial = -0.2
    model.c_initial = 0.4
    x = torch.randn(2, 3)
    h, c = torch.randn(2, 4), torch.randn(2, 4)
    reset_h = torch.tensor([[True], [False]])
    reset_c = ~reset_h
    y, _, cells = model(x, h, c, reset_h, reset_c=reset_c)
    expected, target = model.cells[0](
        x, (h.masked_fill(reset_h, -0.2), c.masked_fill(reset_c, 0.4))
    )
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(cells, target)


def test_gate_ports_reuse_frame_operators_and_change_values():
    from flowrl.canvas import Frame, Op
    from flowrl.memory import gru_step

    class Learner:
        def record(self, node, outputs, phase, td=None):
            pass

    fields = Op("parts", "RLGRUFields", {}, {})

    def math(op, a, b=None):
        sources = {"a": a}
        if b is not None:
            sources["b"] = b
        return Op(op, "RLMath", sources, {"op": op})["out"]

    r = math("sigmoid", math("add", fields["ir"], fields["hr"]))
    z_in = math("add", fields["iz"], fields["hz"])
    z = math("sigmoid", z_in)
    n = math("tanh", math("add", fields["inn"], math("multiply", r, fields["hn"])))
    out = math("add", n, math("multiply", z, math("subtract", fields["prev"], n)))
    gates = Frame(Learner(), {}, "test").gate_formula(out)
    a = torch.randn(3, 12, requires_grad=True)
    b = torch.randn_like(a, requires_grad=True)
    h = torch.randn(3, 4, requires_grad=True)
    y = gates(a, b, h)
    ref = gru_step(a, b, h)
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), (a, b, h)),
        torch.autograd.grad(ref.sum(), (a, b, h)),
    )
    z_in.node.inputs["a"] = fields["ir"]
    assert not torch.allclose(gates(a, b, h), ref)


def test_paired_state_replay_and_each_optimizer_path(tmp_path):
    from flowrl import Config, run
    from flowrl.canvas import Graph, Op

    source = Op("src", "RLInput", {}, {})
    gru = Op(
        "gru",
        "RLGRU",
        {"x": source["vector"]},
        dict(hidden=3, layers=2, sequence=4, bptt=2, initial=0.1),
    )
    state = Op("c", "RLState", {}, dict(carry=False, initial=-0.25))
    lstm = Op(
        "lstm",
        "RLLSTM",
        {"x": source["vector"], "c_in": state["state"]},
        dict(hidden=5, layers=1, sequence=0, bptt=3, initial=0.0),
    )
    join = Op("both", "RLJoin", {"a": gru["y"], "b": lstm["y"]}, {})
    actor = Op("a", "RLLayer", {"x": join["out"]}, dict(kind="actor"))
    critic = Op("v", "RLLayer", {"x": join["out"]}, dict(kind="critic"))
    sample = Op(
        "sample",
        "RLSample",
        {"actor": actor["out"], "critic": critic["out"]},
        dict(steps=7, updates=2),
    )
    clip = Op("clip", "RLClip", {"batch": sample["batch"]}, {})
    loss = Op("loss", "RLSum", {"a": clip["policy"], "b": clip["value"]}, {})
    step = Op("update", "RLOptimize", {"loss": loss["out"]}, {})
    graph = Graph(sample["batch"], step["step"])
    cfg = Config(
        env_id="CartPole-v1",
        num_envs=2,
        max_steps=5,
        eval_steps=0,
        output=str(tmp_path),
    )
    report = run(cfg, graph=graph)
    for row in report["history"]:
        assert row["ratio_error"] < 1e-5
        assert set(row["sequence_check"]) == {"gru.h", "lstm.h", "lstm.c", "value"}
        assert max(row["sequence_check"].values()) < 1e-5
        for block in ("gru", "lstm"):
            assert row["steps"][0]["paths"]["clip.policy"][block] > 0
            assert row["steps"][0]["paths"]["clip.value"][block] > 0
            assert row["steps"][0]["delta"][block] > 0
