"""Compare user-edited recurrent steps with PyTorch and real canvas rollouts."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flowrl import Config, run
from flowrl.canvas import Frame, Graph, Op
from flowrl.memory import Memory, lstm_step
from test_canvas import simple


def gate_pair():
    fields = Op("fields", "RLLSTMFields", {}, {})
    count = 0

    def math(kind, a, b=None):
        nonlocal count
        count += 1
        inputs = {"a": a} if b is None else {"a": a, "b": b}
        return Op(f"m{count}", "RLMath", inputs, {"op": kind})["out"]

    def gate(name):
        z = math("add", fields["x" + name], fields["h" + name])
        return math("tanh" if name == "g" else "sigmoid", z)

    i, f, g, o = map(gate, "ifgo")
    c = math("add", math("multiply", f, fields["prev_c"]), math("multiply", i, g))
    return math("multiply", o, math("tanh", c)), c


def test_lstm_script_and_fields_match_stock_gradients():
    torch.manual_seed(9)
    model = Memory("lstm", 3, 4, layers=2).double()
    x = torch.randn(2, 6, 3, dtype=torch.float64, requires_grad=True)
    resets = torch.zeros(2, 6, 1, dtype=torch.bool)
    resets[1, 2] = True

    def compare(fn):
        ys = model(x, reset=resets, cell_fn=fn, bptt=3)
        grads = torch.autograd.grad(sum(v.square().sum() for v in ys), [x, *model.parameters()])
        return (*ys, *grads)

    reference = compare(None)
    native = Frame(SimpleNamespace(record=lambda *args: None), {}, "test")
    custom = native.gate_formula(*gate_pair())
    for fn in (lstm_step, custom):
        torch.testing.assert_close(compare(fn), reference, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="h_out, c_out"):
        model(x, cell_fn=lambda a, b, h, c: h)
    with pytest.raises(ValueError, match="LSTM.c_out"):
        model(x, cell_fn=lambda a, b, h, c: (h, a))


def test_delay_read_write_valid_reset_and_bptt():
    x = torch.arange(1.0, 6.0).reshape(1, 5, 1).requires_grad_()
    delay = Memory("delay", 1, 1)
    assert not list(delay.parameters())
    y, out, c = delay(x)
    assert c is None and y.flatten().tolist() == [0, 1, 2, 3, 4]
    torch.testing.assert_close(out, x)
    valid = torch.tensor([True, False, True, True, True]).reshape(1, 5, 1)
    reset = torch.tensor([False, False, True, False, False]).reshape(1, 5, 1)
    y, out, _ = delay(x, reset=reset, valid=valid, bptt=3, cell_fn=torch.add)
    assert y.flatten().tolist() == [0, 0, 0, 3, 7]
    assert out.flatten().tolist() == [1, 1, 3, 7, 12]
    out[:, -1].sum().backward()
    assert x.grad.flatten().tolist() == [0, 0, 0, 1, 1]
    with pytest.raises(ValueError, match="RLDelay"):
        delay(x, cell_fn=lambda a, h: a.expand(-1, 2))


@pytest.mark.parametrize("kind", ["fields", "script", "delay"])
def test_canvas_recurrent_edit_resume_and_fixed_batch(tmp_path, kind):
    base, trunk, *_ = simple()
    p = dict(initial=0.1, hidden=4, bptt=3, sequence=0)
    inputs = {"x": trunk.inputs["x"]}
    if kind == "delay":
        inputs["cell"] = lambda x, h: x + 0.5 * h
        node = Op("rec", "RLDelay", inputs, p)
    else:
        p["layers"] = 2
        node = Op("rec", "RLLSTM", inputs, p)
        if kind == "fields":
            inputs["cell"], inputs["cell_c"] = gate_pair()
        else:
            inputs["cell"] = lstm_step
    trunk.inputs["x"] = node["y"]
    g = Graph(base.root, base.end)
    cfg = Config(env_id="CartPole-v1", steps=6, num_envs=2, max_steps=4,
                 updates=1, output=str(tmp_path), eval_steps=0)
    result = run(cfg, graph=g)
    path = str(Path(result["run_dir"]) / "batch.pt")
    replay = run(cfg, graph=Graph(base.root, base.end, path, forward=True))
    assert replay["history"][0]["loss"] == result["history"][0]["loss"]
    resume = replace(cfg, checkpoint=result["checkpoint"])
    assert run(resume, graph=g)["restored_update"] == 1
    if kind == "fields":
        del inputs["cell_c"]
        with pytest.raises(ValueError, match="cell_c"):
            Graph(base.root, base.end)
    if kind == "delay":
        inputs["x"] = node["h_out"]
        with pytest.raises(ValueError, match="瞬时环"):
            Graph(base.root, base.end)


@pytest.mark.parametrize("kind", ["RLLSTM", "RLDelay"])
def test_native_memory_isaac_bridge_round_trip(kind, tmp_path):
    from codefy._bridge import prepare, rebuild
    import json

    base, shared, *_ = simple()
    inputs = dict(x=shared.inputs["x"])
    p = dict(hidden=4, bptt=0, sequence=0, initial=0.0)
    if kind == "RLLSTM":
        inputs["cell"], inputs["cell_c"] = gate_pair()
        p["layers"] = 1
    memory = Op("stateful", kind, inputs, p)
    shared.inputs["x"] = memory["y"]
    g = Graph(base.root, base.end)
    encoded = json.loads(json.dumps(prepare(tmp_path, {"graph": g})))
    restored = rebuild(tmp_path, encoded, "cpu")["graph"]
    assert restored.plan == g.plan
    assert restored.width == g.width
    cfg = Config(env_id="CartPole-v1", steps=5, updates=1, output=str(tmp_path), eval_steps=0)
    assert run(cfg, graph=restored)["canvas"]["version"] == 1
