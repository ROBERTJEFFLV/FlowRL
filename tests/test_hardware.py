"""Device checks. A CPU-only test never pretends to execute CUDA kernels."""

from contextlib import ExitStack
import json
import sys

import pytest
import torch

from flowrl import Config, run
from flowrl.__main__ import main
from flowrl.hardware import check_device, cuda_image_precision, verify_placement
from flowrl.models import Learner
from flowrl.rollout import make_env
from flowrl.runner import restore, snapshot


def test_reject_invalid_device():
    for value in ["gpu", "cuda:", "cuda:-1", "cuda:0:0", "cpu:0"]:
        with pytest.raises(RuntimeError, match="Invalid FlowRL"):
            check_device(value)
    with pytest.raises(RuntimeError, match="device mismatch"):
        verify_placement([torch.zeros(1, device="cpu")], "cuda:0", "bad")


def test_overlapping_visual_runs_restore_precision(monkeypatch):
    from types import SimpleNamespace

    conv = SimpleNamespace(fp32_precision="tf32")
    monkeypatch.setattr(torch.backends.cudnn, "conv", conv)
    with ExitStack() as first, ExitStack() as second:
        assert first.enter_context(cuda_image_precision()) == "ieee"
        assert second.enter_context(cuda_image_precision()) == "ieee"
        first.close()
        assert conv.fp32_precision == "ieee"
    assert conv.fp32_precision == "tf32"


def test_doctor_device_priority(monkeypatch, capsys, tmp_path):
    file = tmp_path / "saved.json"
    file.write_text('{"device":"cpu"}')
    monkeypatch.setenv("FLOWRL_DEVICE", "cuda:9999")
    argv = ["flowrl", "doctor", "--config", str(file)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        main()
    report = json.loads(capsys.readouterr().out)
    assert exc.value.code != 0
    assert report["requested_device"] == "cuda:9999" and report["status"] == "failed"
    monkeypatch.setattr(sys, "argv", argv + ["--device", "cpu"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["device"] == "cpu" and report["status"] == "passed"
    assert not report["hardware"]["cuda_smoke"]


def test_cpu_placement(tmp_path):
    report = run(
        Config(
            env_id="CartPole-v1",
            steps=8,
            updates=1,
            epochs=1,
            eval_steps=0,
            output=str(tmp_path),
        )
    )
    h = report["hardware"]
    assert h["device"] == h["loss_device"] == h["observation_device"] == "cpu"
    assert (
        h["parameter_devices"]
        == h["loss_buffer_devices"]
        == h["gradient_devices"]
        == ["cpu"]
    )
    assert report["physics"]["device"] == "cpu"


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires a physical NVIDIA GPU"
)
def test_cuda_rng_and_training(tmp_path):
    cfg = Config(
        device="cuda:0",
        env_id="CartPole-v1",
        steps=8,
        updates=1,
        epochs=1,
        eval_steps=0,
        output=str(tmp_path),
    )
    report = run(cfg)
    h = report["hardware"]
    assert h["cuda_smoke"]
    assert h["loss_device"] == cfg.device
    assert (
        h["parameter_devices"]
        == h["loss_buffer_devices"]
        == h["gradient_devices"]
        == [cfg.device]
    )
    env = make_env(cfg)
    try:
        learner = Learner(cfg, 5, 5, env.action_spec)
        path = tmp_path / "rng.pt"
        snapshot(path, learner, cfg, 1)
        expected = torch.rand(64, device=cfg.device)
        restore(path, learner, cfg, True)
        assert torch.equal(torch.rand(64, device=cfg.device), expected)
    finally:
        env.close()
