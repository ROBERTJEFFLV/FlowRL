"""Round 2 counterexamples. Direct formulas never consume the recorded trace."""

import json
from pathlib import Path
from dataclasses import replace
import torch
import pytest
from tensordict import TensorDict
from flowrl import run, Config
from flowrl.canvas import Frame, Graph, gae
from test_canvas import simple, op


def config(tmp_path):
    return Config(
        env_id="CartPole-v1", steps=8, updates=1, output=str(tmp_path), eval_steps=0
    )


def test_same_port_twice(tmp_path):
    g, _, _, total = simple()
    total.inputs["b"] = total.inputs["a"]
    total.params.update(a=1.0, b=-1.0)
    row = run(config(tmp_path), graph=g)["history"][0]["steps"][0]
    assert row["loss"] == row["norm"] == 0 and len(row["terms"]) == 2
    assert {r["target"] for r in row["components"]} == {"sum.a", "sum.b"}
    assert {r["weight"] for r in row["components"]} == {1.0, -1.0}


def test_orphan_target_and_privilege(tmp_path):
    g, s, *_ = simple()
    target = op("RLTarget", "orphan", model=s["model"])
    soft = op("RLSoftUpdate", "soft", previous=g.end, target=target["model"])
    soft.params["tau"] = 0.01
    with pytest.raises(ValueError, match="orphan"):
        run(config(tmp_path), mode="preview", graph=Graph(g.root, soft["step"]))
    soft.inputs["second"] = target["model"]
    with pytest.raises(ValueError, match="不同的目标"):
        run(config(tmp_path), mode="preview", graph=Graph(g.root, soft["step"]))
    with pytest.raises(ValueError, match="missing.loss"):
        Graph(g.root, op("RLOptimize", "missing")["step"])
    s.inputs["x"] = s.inputs["x"].node["critic"]
    with pytest.raises(ValueError, match="critic"):
        Graph(g.root, g.end)


def test_own_elapsed_discount():
    ratio = torch.tensor([1.0, 2.0, 0.5, 1.25]).view(1, 4, 1)
    v = torch.tensor([0.2, 0.3, 0.1, 0.7]).view_as(ratio)
    done = torch.tensor([False, True, False, True]).view_as(v)
    term = torch.tensor([False, False, False, True]).view_as(v)
    td = TensorDict(
        dict(
            state_value=v,
            discount=0.99**ratio,
            trace_lambda=0.95**ratio,
            elapsed_ratio=ratio,
            next=dict(state_value=v + 1, reward=v * 2, done=done, terminated=term),
        ),
        [1, 4],
    )
    from types import SimpleNamespace

    frame = Frame(
        SimpleNamespace(record=lambda *a: None, read_port=lambda *a: None), td, "learn"
    )
    batch = op("RLSample", "behavior")["batch"]
    for name, gamma, lam in [("long", 0.9, 0.5), ("short", 0.0, 0.0)]:
        node = op("RLGAE", name, batch=batch)
        node.params.update(gamma=gamma, lam=lam)
        adv = frame.get(node["advantage"])
        tgt = frame.get(node["target"])
        err = op("RLMath", name + "loss", a=node["target"], b=node["advantage"])
        err.params["op"] = "smooth_l1"
        # target minus advantage is V regardless of the chosen decay.
        torch.testing.assert_close(frame.get(err["out"]), 0.5 * v.square().mean())
        prev = 0
        for j in reversed(range(4)):
            g, decay = gamma ** float(ratio[0, j]), lam ** float(ratio[0, j])
            prev = (
                v[0, j]
                + g * (~term[0, j]) * (1 + v[0, j])
                + g * decay * (~done[0, j]) * prev
            )
            torch.testing.assert_close(adv[0, j], prev)
            torch.testing.assert_close(tgt[0, j], prev + v[0, j])
    assert len([n for n in frame.cache if n.kind == "RLGAE"]) == 2
    with pytest.raises(ValueError, match="时间"):
        gae(td.exclude("elapsed_ratio"), {})
    for v in (0.0, float("nan"), -1.0):
        td["elapsed_ratio"][0, 0] = v
        with pytest.raises(ValueError, match="时间"):
            gae(td, {})


def test_causal_normalize():
    graph, s, *_ = simple()
    normal = op("RLMath", "normalize", a=s.inputs["x"])
    normal.params["op"] = "normalize"
    s.inputs["x"] = normal["out"]

    class L:
        graph = None

        def record(self, *args):
            pass

    L.graph = Graph(graph.root, graph.end)
    for last in [2.0, 102.0]:
        v = torch.tensor([[[1.0, 3.0], [last, last + 2]]])
        td = TensorDict(
            dict(observation=v, critic_features=v, goal=v, is_init=v.bool()), [1, 2]
        )
        actual = Frame(L(), td, "check").get(normal["out"])
        torch.testing.assert_close(actual[0, 0], torch.tensor([-1.0, 1.0]))


def test_no_environment_or_source(tmp_path, monkeypatch):
    import flowrl.runner as runner

    g, *_ = simple()
    cfg = config(tmp_path)
    first = run(cfg, graph=g)
    path = Path(first["run_dir"]) / "batch.pt"

    def forbidden(*a, **kw):
        pytest.fail("offline opened external resource")

    for name in ("TargetSource", "make_env", "Sampler"):
        monkeypatch.setattr(runner, name, forbidden)
    for mode in ("backward", "forward", "sandbox"):
        result = run(
            cfg,
            graph=Graph(
                g.root, g.end, str(path), mode == "backward", forward=mode == "forward"
            ),
        )
        assert not result["canvas"]["environment_steps"]
        assert result["canvas"]["offline"]
        assert bool(result["checkpoint"]) == (mode == "sandbox")
        assert result["history"][0]["loss"] == first["history"][0]["loss"]


def test_transfer_and_semantics(tmp_path, monkeypatch):

    cfg = config(tmp_path)
    g, *_ = simple()
    first = run(cfg, graph=g)
    file = Path(first["checkpoint"])
    ck = torch.load(file, weights_only=True)
    new = tmp_path / "mutated.pt"
    for key, value in [
        ("vector", [[5], "torch.float32"]),
        ("control_seconds", 0.25),
        ("fields", {"field": "other"}),
    ]:
        damaged = dict(
            ck,
            semantics=dict(
                ck["semantics"], input=dict(ck["semantics"]["input"], **{key: value})
            ),
        )
        torch.save(damaged, new)
        with pytest.raises(ValueError, match=key):
            run(replace(cfg, checkpoint=str(new)), graph=g)
    preview = run(
        replace(cfg, checkpoint=str(new)),
        graph=Graph(g.root, g.end, restore_mode="transfer_preview"),
    )
    assert preview["restore"]["differences"]
    dest = Path(preview["run_dir"])
    assert preview["canvas"]["intent"] == "transfer_preview"
    assert json.loads((dest / "execution.json").read_text()) == preview["canvas"]
    assert preview["canvas"]["environment_steps"] == 0
    assert not preview["sample"]
    assert not preview["history"] and not list(dest.glob("*.pt"))
    transferred = run(
        replace(cfg, checkpoint=str(new)),
        graph=Graph(g.root, g.end, restore_mode="transfer"),
    )
    assert transferred["restored_update"] == 0 and transferred["checkpoint"] != str(
        file
    )
    assert run(replace(cfg, checkpoint=str(file)), graph=g)["restored_update"] == 1
    ck["optim"]["opt"]["param_groups"][0]["params"].reverse()
    torch.save(ck, new)
    with monkeypatch.context() as m:

        def no_load(*args, **kw):
            pytest.fail("mutated optimizer reached parameter write")

        m.setattr(torch.nn.Module, "load_state_dict", no_load)
        with pytest.raises(ValueError, match="顺序"):
            run(replace(cfg, checkpoint=str(new)), graph=g)


@pytest.mark.parametrize(
    "damage, reason",
    [
        ("empty_semantics", "语义"),
        ("fractional_update", "版本"),
        ("weight_nan", "非有限"),
        ("orphan_moment", "优化器"),
        ("moment_inf", "非有限"),
        ("missing_moment", "优化器"),
        ("scalar_moment", "优化器"),
        ("wrong_dtype", "优化器"),
        ("negative_variance", "优化器"),
        ("fractional_step", "优化器"),
        ("missing_state", "优化器"),
        ("capturable", "capturable"),
    ],
)
def test_corrupt_resume_rejected_before_writes(tmp_path, monkeypatch, damage, reason):
    cfg = config(tmp_path)
    graph, *_ = simple()
    saved = run(cfg, graph=graph)["checkpoint"]
    ck = torch.load(saved, weights_only=True)
    opt = ck["optim"]["opt"]
    if damage == "empty_semantics":
        ck["semantics"] = {}
    elif damage == "fractional_update":
        ck["update"] = 1.5
    elif damage == "weight_nan":
        next(iter(ck["modules"]["shared"].values())).fill_(float("nan"))
    elif damage == "orphan_moment":
        opt["state"][9999] = opt["state"].pop(0)
    elif damage == "moment_inf":
        opt["state"][0]["exp_avg"].fill_(float("inf"))
    elif damage == "missing_moment":
        del opt["state"][0]["exp_avg"]
    elif damage == "scalar_moment":
        opt["state"][0]["exp_avg"] = torch.tensor(0.0)
    elif damage == "wrong_dtype":
        opt["state"][0]["exp_avg"] = opt["state"][0]["exp_avg"].double()
    elif damage == "negative_variance":
        opt["state"][0]["exp_avg_sq"].fill_(-1.0)
    elif damage == "fractional_step":
        opt["state"][0]["step"].fill_(0.5)
    elif damage == "missing_state":
        del opt["state"]
    else:
        opt["param_groups"][0]["capturable"] = True
    path = tmp_path / "bad.pt"
    torch.save(ck, path)
    monkeypatch.setattr(
        torch.nn.Module, "load_state_dict", lambda *_: pytest.fail("partial restore")
    )
    with pytest.raises(ValueError, match=reason):
        run(replace(cfg, checkpoint=str(path)), graph=graph)


def test_fixed_reward_recomputed(tmp_path):
    from flowrl.rewards import WeightedReward

    cfg = config(tmp_path)
    g, *_ = simple()
    first = run(cfg, graph=g, reward_fn=WeightedReward())
    data = Path(first["run_dir"]) / "batch.pt"
    fixed = Graph(g.root, g.end, str(data))
    for weight in (2, 1):
        result = run(cfg, graph=fixed, reward_fn=WeightedReward(base_weight=weight))
        assert (first["history"][0]["loss"] == result["history"][0]["loss"]) == (
            weight == 1
        )
    saved = torch.load(data, weights_only=True)
    del saved["data"]["env_reward"]
    torch.save(saved, tmp_path / "incomplete.pt")
    with pytest.raises(ValueError, match="重.*采"):
        run(cfg, graph=Graph(g.root, g.end, str(tmp_path / "incomplete.pt")))


def test_diagnostics_and_hook(tmp_path):
    from bench_round2 import compare

    compare("cpu", 16, 3)
    g, s, *_ = simple()

    class NonPure(torch.autograd.Function):
        hits = 0

        @staticmethod
        def forward(ctx, x):
            return x

        @staticmethod
        def backward(ctx, grad):
            NonPure.hits += 1
            return grad

    node = op("RLFunction", "custom", fn=lambda a: NonPure.apply(a), a=s["out"])
    g.sample.inputs["actor"].node.inputs["x"] = node["out"]
    with pytest.raises(ValueError, match="backward"):
        run(config(tmp_path), graph=Graph(g.root, g.end))
    assert NonPure.hits == 0


def test_atomic_write_failure(tmp_path, monkeypatch):
    g, *_ = simple()
    first = run(config(tmp_path), graph=g)
    path = Path(first["checkpoint"])
    original = path.read_bytes()

    with monkeypatch.context() as m:

        def fail(*args, **kwargs):
            raise OSError("disk full")

        m.setattr(torch, "save", fail)
        with pytest.raises(OSError, match="disk full"):
            run(replace(config(tmp_path), checkpoint=str(path)), graph=g)
    assert original == path.read_bytes()
    assert (
        run(replace(config(tmp_path), checkpoint=str(path)), graph=g)["restored_update"]
        == 1
    )


def test_injected_execution_faults(monkeypatch):
    """Inject only at the numeric call site, with constant wires and metadata."""
    from types import SimpleNamespace

    x = op("RLInput", "x")
    out = op(
        "RLFunction", "contrast", a=x["vector"], b=x["goal"], fn=lambda a, b: a - 2 * b
    )
    action = op("RLAction", "draw", x=x["vector"])
    action.params["deterministic"] = False
    a = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
    b = torch.tensor([[0.25, 1.75]], dtype=torch.float64)
    td = TensorDict(
        dict(observation=a, goal=b, critic_features=a, is_init=b.bool()), [1]
    )
    learner = SimpleNamespace(
        discrete=False,
        record=lambda *args: None,
        distribution=lambda z: torch.distributions.Independent(
            torch.distributions.Normal(z, torch.ones_like(z)), 1
        ),
    )

    def numeric():
        f = Frame(learner, td, "learn")
        expected = a - 2 * b
        assert torch.equal(f.get(out["out"]), expected), "contrast.out"
        td["goal"] = b + 1
        newer = Frame(learner, td, "learn")
        try:
            assert torch.equal(newer.get(out["out"]), expected - 2), "contrast.v1"
        finally:
            td["goal"] = b
        sampled = f.get(action["action"])
        lp = f.get(action["logp"])
        torch.testing.assert_close(
            learner.distribution(a).log_prob(sampled).unsqueeze(-1), lp, msg="draw.logp"
        )

    original = Frame.compute
    numeric()
    for error in ("contrast.out", "contrast.v1", "draw.logp"):

        def changed(frame, node):
            outputs = original(frame, node)
            if node is action and error == "draw.logp":
                outputs["logp"] = original(frame, node)["logp"]
            if node is out and error == "contrast.v1":
                outputs["out"] = a - 2 * b
            return outputs

        with monkeypatch.context() as patch:
            if error == "contrast.out":
                patch.setitem(out.inputs, "fn", lambda a, b: b - 2 * a)
            else:
                patch.setattr(Frame, "compute", changed)
            with pytest.raises(AssertionError, match=error):
                numeric()
        numeric()
    # Double-precision central difference for both non-symmetric inputs.
    assert torch.autograd.gradcheck(
        out.inputs["fn"], (a.requires_grad_(), b.requires_grad_())
    )


def test_continuous_boundary_and_custom_small_batch(tmp_path):
    from flowrl.canvas import Graph

    g, s, *_ = simple()
    loss = op("RLFunction", "custom", a=s["out"], fn=lambda x: x.square().mean())
    step = op("RLOptimize", "single", loss=loss["out"])
    graph = Graph(g.root, step["step"])
    cfg = replace(config(tmp_path), env_id="InvertedPendulum-v5", steps=1)
    result = run(cfg, graph=graph)
    ck = torch.load(result["checkpoint"], weights_only=True)
    ck["semantics"]["input"]["high"] = [1.0]
    path = tmp_path / "other.pt"
    torch.save(ck, path)
    with pytest.raises(ValueError, match="high"):
        run(replace(cfg, checkpoint=str(path)), graph=graph)


def test_inner_node_first(tmp_path):
    g, s, critic, total = simple()
    bad = op("RLMath", "mismatch", a=s["out"], b=critic["out"])
    bad.params["op"] = "mse"
    total.inputs["b"] = bad["out"]
    with pytest.raises(ValueError, match=r"^RLMath mismatch.out.*同形状.*sum.out"):
        run(config(tmp_path), graph=Graph(g.root, g.end))


def test_direct_privileged_wire():
    graph, shared, *_ = simple()
    graph.sample.inputs["actor"] = shared.inputs["x"].node["critic"]
    with pytest.raises(ValueError, match="critic"):
        Graph(graph.root, graph.end)


def test_reject_axis_alias_and_mask_broadcast():
    from types import SimpleNamespace

    x = op("RLInput", "input")
    td = TensorDict(
        dict(
            observation=torch.ones(2, 3, 4),
            critic_features=torch.zeros(2, 3, 1),
            goal=torch.ones(2, 3, 1),
            is_init=torch.zeros(2, 3, 1, dtype=torch.bool),
        ),
        [2, 3],
    )
    learner = SimpleNamespace(record=lambda *a: None)
    crop = op("RLCrop", "crop", x=x["vector"])
    crop.params.update(top=1, left=0, height=1, width=2)
    with pytest.raises(ValueError, match="空间"):
        Frame(learner, td, "learn").get(crop["out"])
    ret = op(
        "RLReturn", "return", reward=x["goal"], terminated=x["reset"], next=x["vector"]
    )
    ret.params["gamma"] = 0.9
    with pytest.raises(ValueError, match="同形"):
        Frame(learner, td, "learn").get(ret["out"])
    ret.inputs.update(next=x["goal"], terminated=x["critic"])
    with pytest.raises(ValueError, match="bool"):
        Frame(learner, td, "learn").get(ret["out"])


def test_script_captures():
    from flowrl.checkpoint import _function_id

    def make(factor):
        return lambda x: x * factor

    assert _function_id(make(2)) == _function_id(make(2))
    assert _function_id(make(2)) != _function_id(make(3))
    assert _function_id(lambda x, k=2: x * k) != _function_id(lambda x, k=3: x * k)


def test_reparameterized_action_tracks_critic_gradient():
    from types import SimpleNamespace

    src = op("RLInput", "input")
    node = op("RLAction", "draw", x=src["vector"])
    node.params["deterministic"] = False
    x = torch.ones(1, 1, requires_grad=True)
    learner = SimpleNamespace(
        discrete=False,
        record=lambda *args: None,
        distribution=lambda z: torch.distributions.Independent(
            torch.distributions.Normal(z, torch.ones_like(z)), 1
        ),
    )
    td = TensorDict(
        dict(observation=x, critic_features=x, goal=x, is_init=x.bool()), [1]
    )
    frame = Frame(learner, td, "learn")
    a = frame.get(node["action"])
    assert frame.actions == [a]
    (a * 2).sum().backward()
    torch.testing.assert_close(a.grad, torch.tensor([[2.0]]))
