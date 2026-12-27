"""Headless contract tests. GUI evidence uses a separate, real X11 process."""

from contextlib import contextmanager
import json
from types import SimpleNamespace
import time

import numpy as np
import pytest
import torch
from torch import nn

from flowrl import Config, run
from adapters.window import WindowOptions


def options(**kw):
    return WindowOptions(
        target="test",
        actions={"noop": "", "up": "Up"},
        frames_per_action=3,
        step_key="backslash",
        reset_key="p",
        width=16,
        height=16,
        **kw,
    )


def config(folder, **kw):
    return Config(
        backend="window",
        env_id="X11",
        obs_key="signals",
        image_key="pixels",
        shared_visual=True,
        include_target=False,
        window=options().model_dump_json(),
        output=str(folder),
        steps=6,
        updates=1,
        epochs=1,
        hidden=8,
        max_steps=3,
        eval_steps=4,
        **kw,
    )


@pytest.fixture
def visual(monkeypatch):
    from adapters import external

    class Stub:
        win = SimpleNamespace(captured_ns=0, capture_ms=0.5)
        current = SimpleNamespace(paused=False)

        def guard(self):
            pass

        def reset(self):
            self.image = np.zeros((16, 16, 3), np.uint8)
            self.n = 0
            self.win.captured_ns = time.monotonic_ns()
            return {"after": 0, "released": True}

        def step(self, action):
            start = time.monotonic_ns()
            self.n += 3
            self.image = np.full((16, 16, 3), self.n * 10, np.uint8)
            self.win.captured_ns = time.monotonic_ns()
            return {
                "before": self.n - 3,
                "after": self.n,
                "sent_ns": start,
                "next_capture_ns": self.win.captured_ns,
                "released": True,
                "action": action,
            }

    @contextmanager
    def control(opts, cancelled=None):
        yield Stub()

    monkeypatch.setattr(external, "controller", control)
    return Stub


def networks():
    return dict(
        encoder_net=nn.Sequential(nn.Flatten(), nn.Linear(256, 8), nn.Tanh()),
        actor_net=nn.Linear(8, 2),
        critic_net=nn.Linear(8, 1),
    )


def test_window_ppo_contract(tmp_path, visual):
    cfg = config(tmp_path)
    nets = networks()
    before = [next(m.parameters()).clone() for m in nets.values()]
    report = run(cfg, **nets)
    assert report["distribution"] == "Categorical"
    assert report["history"][0]["ratio_error"] < 1e-4
    assert report["history"][0]["truncated"] == 2
    assert report["history"][0]["reward"] == pytest.approx(30 / 255)
    assert report["bindings"]["image"]["consumer"] == "actor+critic"
    assert report["bindings"]["image"]["encoder_dtype"] == "torch.float32"
    assert (
        report["bindings"]["image"]["encoder_mean"]
        == report["bindings"]["image"]["mean"]
    )
    assert all(
        not torch.equal(x, next(m.parameters())) for x, m in zip(before, nets.values())
    )
    assert report["hardware"]["gradient_devices"] == ["cpu"]
    assert len(report["transitions"]) == 10
    assert report["transitions"][0]["after"] == 3
    assert all(
        t["capture_ns"]
        <= t["inference_start_ns"]
        <= t["inference_end_ns"]
        <= t["sent_ns"]
        <= t["next_capture_ns"]
        for t in report["transitions"]
    )
    assert report["evaluation"]["frames"] == 4
    json.dumps(report, allow_nan=False)


def test_encoder_input_matches_image_diagnostics():
    from flowrl.models import encoder_input
    from flowrl.runner import image_binding

    for image in (
        torch.tensor([0, 127, 255], dtype=torch.uint8),
        torch.tensor([0.0, 0.5, 1.0]),
    ):
        x = image.reshape(1, 1, 1, 3)
        before = x.clone()
        y = encoder_input(x)
        info = image_binding(x, "pixels", True)
        assert torch.equal(x, before)
        assert info["consumer"] == "actor+critic"
        assert info["dtype"] == str(x.dtype)
        assert info["encoder_dtype"] == str(y.dtype) == "torch.float32"
        assert info["encoder_maximum"] == y.max().item() == 1.0
        assert info["encoder_mean"] == y.mean().item()
        torch.testing.assert_close(y, x.float() / 255 if x.dtype == torch.uint8 else x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs a CUDA convolution")
def test_cuda_visual_precision_and_restore(tmp_path, visual):
    cfg = config(tmp_path, model="gru", device="cuda:0", inspect_updates=True)
    nets = networks()
    conv = nn.Conv2d(1, 2, 3, 2, 1)
    nets["encoder_net"] = nn.Sequential(conv, nn.Flatten(), nn.Linear(128, 8))
    seen = []
    backend = torch.backends.cudnn.conv
    original = backend.fp32_precision
    conv.register_forward_pre_hook(lambda *_: seen.append(backend.fp32_precision))
    try:
        backend.fp32_precision = "tf32"
        report = run(cfg, **nets)
        assert set(seen) == {"ieee"}
        assert report["hardware"]["cudnn_conv_fp32"] == "ieee"
        assert report["history"][0]["sequence"]["batch_error"] < 1e-5
        assert backend.fp32_precision == "tf32"

        def broken_env(_):
            assert backend.fp32_precision == "ieee"
            raise RuntimeError("window closed")

        with pytest.raises(RuntimeError, match="window closed"):
            run(cfg, env_factory=broken_env, **nets)
        assert backend.fp32_precision == "tf32"
    finally:
        backend.fp32_precision = original


def test_sequential_gradient_and_memory(tmp_path, visual):
    cfg = config(tmp_path, model="gru", inspect_updates=True)
    cfg.steps, cfg.updates = 5, 2
    result = run(cfg, **networks())
    first, second = result["history"]
    one, two = (h["sequence"] for h in (first, second))
    assert [(r["episode"], r["step"]) for r in one["rows"]] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
    ]
    assert one["rows"][3]["in_norm"] == 0
    assert one["rows"][-1]["out_norm"] == two["rows"][0]["in_norm"] > 0
    assert two["rows"][0]["step"] == 2
    assert two["zero_memory_delta"] > 0
    assert two["batch_error"] < 1e-5
    assert two["carry_error"] == 0
    assert two["detached"] is True
    for k in ("actor", "critic", "encoder", "gru"):
        group = second["gradients"][k]
        assert group["norm"] > 0 and group["change"] > 0
    assert "loss_critic" in second["gradients"]["encoder"]["paths"]
    assert "loss_critic" not in second["gradients"]["actor"]["paths"]
    assert second["optimizer_unique"] is True


def test_bptt_gradient_cuts_at_window_and_reset(tmp_path):
    from flowrl.models import PolicyHead

    cfg = config(tmp_path, model="gru")
    head = PolicyHead(cfg, 3, 2, True)
    x = torch.randn(1, 5, 3, requires_grad=True)
    memory = torch.randn(1, 5, 8, requires_grad=True)
    reset = torch.tensor([False, False, True, False, False]).view(1, 5, 1)
    out = head.embed(x, memory, reset)
    out[:, -1].square().sum().backward()
    assert memory.grad is None
    assert x.grad[0, :2].count_nonzero() == 0
    assert (x.grad[0, 2:].norm(dim=1) > 0).all()
    with torch.no_grad():
        h = memory[:, 0]
        for i in range(5):
            h = head.embed(x[:, i], h, reset[:, i])
            torch.testing.assert_close(out[:, i], h)


def test_visual_termination_uses_reset_image_and_keeps_terms(tmp_path, visual):
    from flowrl.rewards import WeightedReward

    cfg = config(tmp_path)
    cfg.window = options(
        measure=(0, 0, 4, 4), end_region=(4, 4, 8, 8), end_threshold=0.2
    ).model_dump_json()
    reward = WeightedReward(
        base_weight=2.0,
        index=3,
        operation="delta",
        feature_weight=3.0,
        end_weight=-2,
        custom_weight=0.1,
        formula=lambda ctx: -ctx["next_observation"][:, 2:3],
    )
    report = run(cfg, reward_fn=reward, **networks())
    first, second, third = report["transitions"][:3]
    assert report["history"][0]["terminated"] == 3
    assert report["history"][0]["truncated"] == 0
    assert first["reward"] == pytest.approx(5 * 30 / 255 - 0.1 * 3 / 60)
    assert second["reward"] == pytest.approx(first["reward"] - 2)
    assert third["reward"] == first["reward"]
    assert third["episode"] == 1 and third["step"] == 0
    assert report["sample"]["terms"]["delta[3]"]["raw"] == pytest.approx(30 / 255)
    assert report["sample"]["terms"]["formula"]["weight"] == pytest.approx(0.1)
    assert second["region_delta"] == pytest.approx(60 / 255)
    assert first["terms"]["terminated"]["value"] == 0
    assert second["terms"]["terminated"]["value"] == -2
    assert report["evaluation"]["mean_score"] is None
    assert report["evaluation"]["score_metric"] == "motion_proxy"


def test_window_occlusion_stops_without_false_terminal(tmp_path, visual, monkeypatch):
    from threading import Event
    from flowrl.checkpoint import window_fields

    cfg = config(tmp_path)
    opts = options(end_region=(0, 0, 16, 16))
    cfg.window = opts.model_dump_json()
    assert window_fields(cfg.window)["end_max_delta"] == 0.5
    with pytest.raises(ValueError, match="变化上限"):
        options(end_region=opts.end_region, end_threshold=0.8)

    step = visual.step
    stopped = visual.current.stopped = Event()

    def occluded(self, action):
        event = step(self, action)
        self.image[:14], self.image[14:] = 203, 0  # ~0.697 change
        return event

    monkeypatch.setattr(visual, "step", occluded)
    with pytest.raises(RuntimeError, match="遮挡"):
        run(cfg, **networks())
    assert stopped.is_set()
    report = json.loads(next(tmp_path.glob("*/report.json")).read_text())
    assert report["status"] == "failed" and not report["transitions"]
    assert report["physics"]["ambiguous_frame"]["region_delta"] > 0.69
    assert not report["checkpoint"]

    # Old saved graphs preserve the raw proxy. Changing to bounded detection
    # changes the checkpoint semantics even if image dimensions are unchanged.
    old = opts.model_dump_json(exclude={"end_max_delta"})
    assert WindowOptions.model_validate_json(old).end_max_delta == 1.0
    assert window_fields(old) == window_fields(
        opts.model_copy(update={"end_max_delta": 1.0}).model_dump_json()
    )
    assert "end_max_delta" not in window_fields(old)
    cfg.window, cfg.eval_score_goal = old, 5.0
    with pytest.raises(ValueError, match="eval_score_goal"):
        run(cfg, **networks())


def test_private_window_fixture_isolates_saves(tmp_path):
    pytest.importorskip("playwright.sync_api")
    from gui_window_trials import emulation_fixture, private_display

    profile = tmp_path / ".fceux"
    profile.mkdir()
    (profile / "test-save").write_bytes(b"fixture")
    game = tmp_path / "empty-input"
    game.touch()
    private = tmp_path / "private"
    private.mkdir()
    command, env = emulation_fixture(
        private,
        dict(FLOWRL_TEST_ROM=str(game), FLOWRL_TEST_PROFILE=str(profile),
             DISPLAY=":0", XAUTHORITY="/invalid"),
    )
    assert command[1].endswith("adapters/fceux-x11.sh")
    assert "DISPLAY" not in env and "XAUTHORITY" not in env
    copy = private / "fceux-home/.fceux/test-save"
    assert copy.read_bytes() == b"fixture"
    copy.write_bytes(b"changed")
    assert (profile / "test-save").read_bytes() == b"fixture"
    with pytest.raises(RuntimeError, match="private display"):
        private_display("FCEUX PID 1\nexport DISPLAY=:0 XAUTHORITY=/invalid", 1)


def test_bad_reward_rejected(tmp_path, visual):
    from flowrl.rewards import WeightedReward

    with pytest.raises(ValueError, match="index"):
        run(
            config(tmp_path),
            reward_fn=WeightedReward(index=17, feature_weight=1),
            **networks(),
        )
    with pytest.raises(ValueError, match="formula"):
        run(
            config(tmp_path),
            reward_fn=WeightedReward(formula=lambda ctx: "1.0"),
            **networks(),
        )


def prediction(nets, **kw):
    from flowrl.models import FeaturePrediction

    return FeaturePrediction(
        nets["encoder_net"], nets["encoder_net"], nn.Linear(10, 8), nn.MSELoss(), **kw
    )


def test_feature_loss_and_resume(tmp_path, visual):
    import dataclasses

    nets = networks()
    cfg = config(tmp_path, model="gru", inspect_updates=True)
    aux = prediction(nets, weight=0.125)
    first = run(cfg, **nets, prediction=aux)
    stats = first["history"][-1]
    assert stats["aux_loss"] > 0
    assert stats["loss"] == pytest.approx(
        stats["loss_critic"] + stats["loss_objective"] + 0.125 * stats["aux_loss"],
        abs=1e-6,
    )
    assert stats["auxiliary"]["target_grad"] is False
    assert stats["auxiliary"]["target_shape"] == [1, 6, 8]
    assert stats["gradients"]["aux"]["change"] > 0
    assert stats["gradients"]["encoder"]["paths"]["aux"] > 0
    assert "aux" not in stats["gradients"]["gru"]["paths"]
    cfg.checkpoint = first["checkpoint"]
    repeat = run(cfg, **nets, prediction=dataclasses.replace(aux, stop_gradient=False))
    assert repeat["history"][-1]["update"] == 2
    assert repeat["history"][-1]["auxiliary"]["target_grad"] is True
    cfg.checkpoint = ""
    detached = run(
        cfg, **nets, prediction=dataclasses.replace(aux, learn_encoder=False)
    )
    assert "aux" not in detached["history"][0]["gradients"]["encoder"]["paths"]
    frozen = run(
        cfg, **nets, prediction=dataclasses.replace(aux, learn_predictor=False)
    )
    assert frozen["history"][0]["gradients"]["aux"]["change"] == 0
    assert all(p.requires_grad for p in aux.predictor.parameters())


def test_auxiliary_wiring_errors(tmp_path, visual):
    import dataclasses

    nets = networks()
    cfg = config(tmp_path)
    aux = prediction(nets)
    for match, kw in (
        ("encoder", dict(target=nn.Identity())),
        ("predictor", dict(predictor=nn.Linear(8, 8))),
        ("gradient", dict(learn_encoder=False, learn_predictor=False)),
        ("reduction", dict(criterion=nn.MSELoss(reduction="none"))),
    ):
        with pytest.raises(ValueError, match=match):
            run(cfg, **nets, prediction=dataclasses.replace(aux, **kw))
    with pytest.raises(ValueError, match="FlowRLAuxLoss"):
        run(cfg, **nets, loss_fn=nn.MSELoss())


def test_checkpoint_actions_image_optimizer_and_preflight(
    tmp_path, visual, monkeypatch
):
    from adapters.external import WindowEnv

    cfg = config(tmp_path)
    nets = networks()
    spec = prediction(nets)
    init = run(cfg, prediction=spec, **nets)
    cfg.checkpoint = init["checkpoint"]

    def no_reset(*args, **kw):
        raise AssertionError("Must check interfaces before external reset")

    monkeypatch.setattr(WindowEnv, "_reset", no_reset)
    base = cfg.window
    opts = options()
    opts.actions = {"up": "Up", "noop": ""}
    cfg.window = opts.model_dump_json()
    with pytest.raises(ValueError, match="动作"):
        run(cfg, mode="eval", prediction=spec, **nets)
    changed = options()
    changed.frames_per_action = 1
    cfg.window = changed.model_dump_json()
    with pytest.raises(ValueError, match="frames_per_action"):
        run(cfg, mode="eval", prediction=spec, **nets)
    opts.actions = {"noop": "", "up": "Down"}
    cfg.window = opts.model_dump_json()
    with pytest.raises(ValueError, match="动作"):
        run(cfg, mode="eval", prediction=spec, **nets)
    cfg.window = base
    cfg.freeze_critic = True
    with pytest.raises(ValueError, match="参数组"):
        run(cfg, prediction=spec, **nets)
    cfg.freeze_critic = False
    cfg.checkpoint = ""
    opts.width = 17
    cfg.window = opts.model_dump_json()
    with pytest.raises(ValueError, match="encoder"):
        run(cfg, prediction=spec, **nets)
    cfg.window = base
    nets["actor_net"] = nn.Linear(8, 3)
    with pytest.raises(ValueError, match="actor"):
        run(cfg, prediction=spec, **nets)


def test_restore_existing_feature_checkpoint(tmp_path, visual):
    cfg = config(tmp_path)
    nets = networks()
    aux = prediction(nets)
    result = run(cfg, prediction=aux, **nets)
    saved = torch.load(result["checkpoint"], weights_only=True)
    saved.pop("aux_kind")
    saved.pop("optimizer_names")
    old = tmp_path / "previous.pt"
    torch.save(saved, old)
    cfg.checkpoint = str(old)
    assert run(cfg, mode="eval", prediction=aux, **nets)["restored_update"] == 1


def test_variable_dt_and_optimizer_cut(tmp_path, visual):
    cfg = config(tmp_path, model="gru", inspect_updates=True)
    cfg.steps, cfg.updates, cfg.max_steps, cfg.eval_steps = 4, 2, 0, 0
    cfg.window = options(timing="realtime", hold_ms=50).model_dump_json()
    d = run(cfg, **networks())
    ts = d["transitions"]
    assert [t["step"] for t in ts] == [0, 1, 2, 3] * 2
    assert [t["episode"] for t in ts] == [0] * 4 + [1] * 4
    assert ts[3]["truncated"] and ts[3]["update_boundary"]
    assert ts[4]["capture_ns"] > ts[3]["next_capture_ns"]
    assert d["history"][1]["sequence"]["rows"][0]["in_norm"] == 0
    for t in ts:
        dt = (t["next_capture_ns"] - t["capture_ns"]) / 1e9
        assert t["elapsed_s"] == pytest.approx(dt)
        assert t["discount"] == pytest.approx(cfg.gamma ** (dt / 0.05))
    assert len(d["physics"]["resets"]) == 2


def test_explicit_preflight_order(tmp_path, visual, monkeypatch):
    from adapters.external import WindowEnv
    from test_canvas import simple
    from flowrl.canvas import Graph
    g,shared,*_=simple()
    shared.inputs["x"]=shared.inputs["x"].node["pixels"]
    shared.params.update(kind="cnn",width=4)
    cfg=config(tmp_path)
    original=options()
    original.actions={"noop":"","up":"Up","down":"Down"}
    cfg.window=original.model_dump_json()
    cfg.checkpoint=run(cfg,graph=Graph(g.root,g.end))["checkpoint"]
    def forbidden(*a,**kwargs):
        pytest.fail("external reset before semantic check")
    with monkeypatch.context() as m:
        m.setattr(WindowEnv,"_reset",forbidden)
        for field,value in [
            ("actions",{"noop":"","up":"Down","down":"Up"}),
            ("actions",{"noop":"","down":"Down","up":"Up"}),
            ("divisor",128.),
            ("crop",(1,0,16,16)),
        ]:
            cfg.window=original.model_copy(update={field:value}).model_dump_json()
            with pytest.raises(ValueError,match=field):
                run(cfg,graph=Graph(g.root,g.end))
    cfg.window=original.model_copy(update={"target":"a different window"}).model_dump_json()
    assert run(cfg,graph=Graph(g.root,g.end))["restored_update"]==1
