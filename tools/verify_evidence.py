"""Check the release's recorded observations, updates and GUI exports offline.

No model execution, network access, graph writes or display access. This checks
the consistency of the evidence. Use tests/gui_external.py for a new live trial.
"""

import hashlib
import json
from math import hypot, isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
FINAL = EVIDENCE / "acceptance"
GPU = ROOT / "verification" / "cuda"
CUDA = GPU / "acceptance"


def read_run(suffix, suite="acceptance"):
    (path,) = (EVIDENCE / suite / "runs").glob(f"*-{suffix}/report.json")
    return json.loads(path.read_text(encoding="utf-8"))


def check_steps(d):
    cfg = json.loads(d["config"]["window"])
    expected = cfg["initial"]
    for t in d["transitions"]:
        assert t["released"] and t["before"] == expected
        last = t["after"]
        assert t["observed"] == list(range(t["before"] + 1, last + 1))
        assert len(t["observed"]) == cfg["frames_per_action"]
        assert list(cfg["actions"])[t["action"]] == t["name"]
        assert (
            t["capture_ns"]
            <= t["inference_start_ns"]
            <= t["inference_end_ns"]
            <= t["sent_ns"]
            <= t["next_capture_ns"]
            <= t["release_ns"]
        )
        assert isclose(t["elapsed_s"], cfg["frames_per_action"] / cfg["fps"])
        if t.get("terms"):
            assert isclose(
                t["reward"], sum(v["value"] for v in t["terms"].values()), abs_tol=1e-6
            )
            for e in t["terms"].values():
                assert isclose(e["raw"] * e["weight"], e["value"], abs_tol=1e-6)
        expected = cfg["initial"] if t["terminated"] or t["truncated"] else last


def check_learning(report, device="cpu"):
    hardware = report["hardware"]
    assert hardware["device"] == hardware["loss_device"] == device
    assert hardware["gradient_devices"] == [device]
    assert report["history"]
    for h in report["history"]:
        assert isfinite(h["loss"]) and 0 < h["grad_norm"] < float("inf")
        assert h["ratio_error"] < 1e-4 and h["optimizer_unique"]
        if "auxiliary" in h:
            a = h["auxiliary"]
            assert a["source_grad"] and not a["target_grad"] and a["predictor_grad"]
            assert a["criterion"] == "MSELoss" and a["stop_gradient"]
            assert isclose(h["weighted_aux"], h["aux_loss"] * a["weight"])
            assert isclose(
                h["loss"],
                h["loss_objective"] + h["loss_critic"] + h["weighted_aux"],
                abs_tol=1e-6,
            )
            assert h["gradients"]["encoder"]["paths"]["aux"] > 0
        if "sequence" in h:
            seq = h["sequence"]
            assert (
                seq["detached"]
                and seq["carry_error"] < 1e-5
                and seq["batch_error"] < 1e-5
            )
            assert seq["zero_memory_delta"] > 0
            assert all(row["in_norm"] == 0 for row in seq["rows"] if row["reset"])


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the numerical checks are active")
    # The latest clean run includes the device selection and precision fixes.
    for filename in (
        CUDA / "source.sha256",
        FINAL / "driver.sha256",
        GPU / "example/models.sha256",
    ):
        lines = filename.read_text().splitlines()
        for line in lines:
            sha, path = line.split("  ", 1)
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha, path
        print(f"{filename.relative_to(ROOT)} matched {len(lines)} files")
    for p in (ROOT / "examples").glob("*.json"):
        graph = json.loads(p.read_text())
        assert graph["name"] == p.stem
        if p.stem == "Window_CNN_PPO":
            assert p.read_bytes() == (EVIDENCE / "portability" / p.name).read_bytes()
            raw = json.loads((FINAL / p.name).read_text())
            assert {
                k for k in raw.keys() | graph.keys() if raw.get(k) != graph.get(k)
            } == {"name"}
        elif (FINAL / p.name).exists():
            assert p.read_bytes() == (FINAL / p.name).read_bytes()
        elif p.name.startswith("Window_CUDA_"):
            assert p.read_bytes() == (GPU / "example" / p.name).read_bytes()
        for n in graph["nodes"]:
            params = n["data"]["params"]
            if n["type"] == "FlowRLEnv":
                assert not json.loads(params["window"])["target"]
            if n["type"] == "FlowRLRun":
                assert params["checkpoint"] in (
                    "",
                    "examples/Window_Paddle_Target.pt",
                    "examples/External_Simulator_RL_Demo.pt",
                    "examples/Window_CUDA_Target.pt",
                    "verification/cuda/acceptance/External_Simulator_RL_Demo.pt",
                )
    check_gui(FINAL, "cpu", ROOT / "examples")
    check_gui(GPU / "gui", "cuda:0", GPU / "gui")
    check_gui(CUDA, "cuda:0", CUDA)
    check_additional()
    check_precision()
    check_target()


def check_gui(directory, device, models):
    checkpoint = models / "External_Simulator_RL_Demo.pt"
    assert (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        in (directory / "optimizer-restore.log").read_text().splitlines()[0]
    )
    graph = json.loads((directory / "External_Simulator_RL_Demo.json").read_text())
    assert graph["name"] == "External_Simulator_RL_Demo"
    assert len(graph["nodes"]) == 11 and len(graph["edges"]) == 12
    params = {n["type"]: n["data"]["params"] for n in graph["nodes"]}
    assert not json.loads(params["FlowRLEnv"]["window"])["target"]
    assert not params["FlowRLRun"]["checkpoint"]
    reports = sorted((directory / "runs").glob("*/report.json"))
    assert len(reports) == 13
    runs = []
    for p in reports:
        d = json.loads(p.read_text())
        runs.append(d)
        assert d["status"] == "completed", p
        hw = d["hardware"]
        assert hw["device"] == d["config"]["device"] == device
        assert hw["parameter_devices"] == [device]
        assert hw["observation_device"] == hw["image_device"] == device
        if device.startswith("cuda"):
            assert hw["cuda_available"] and hw["cuda_smoke"]
            assert hw["torch"] == "2.11.0+cu128" and hw["cuda_runtime"] == "12.8"
            assert hw["loss_buffer_devices"] == [device]
            assert d["process_peak_cuda_mib"] > 0
            if directory == CUDA:
                assert hw["cudnn_conv_fp32"] == "ieee"
        if d["config"]["backend"] == "window":
            check_steps(d)
            image = d["bindings"]["image"]
            assert (
                image["shape"] == [1, 1, 84, 84]
                and image["dtype"] == "torch.float32"
                and image["mean"] == image["encoder_mean"]
            )
            if device.startswith("cuda"):
                size = 4 * (84 * 84 + len(d["physics"]["signals"]))
                for t in d["transitions"]:
                    assert t["h2d_bytes"] == size and t["transfer_ms"] > 0
        if d["mode"] == "train":
            check_learning(d, device)
    # Chronological order follows build, restore and transfer in gui_external.py.
    preview, cnn, gru, light, heavy, aux, train, a, b, resumed, step, camera, ev = runs
    assert preview["mode"] == step["mode"] == "preview"
    assert cnn["trainable"] == 876968 and len(cnn["history"]) == 1
    assert gru["trainable"] == 1271720 and len(gru["history"]) == 2
    assert "auxiliary" in aux["history"][-1]
    low, high = light["sample"], heavy["sample"]
    for key in ("observation", "next_observation", "action", "log_prob", "value"):
        assert low[key] == high[key], key
    dr = high["reward"] - low["reward"]
    assert isclose(dr, 0.2 * low["next_observation"][3], abs_tol=1e-6)
    print(device, "change in reward", dr)
    tr = train["transitions"]
    assert len(tr) == 39 and sum(t["terminated"] for t in tr) == 3
    assert sum(len(t["observed"]) for t in tr) == 1170
    assert [x["update"] for x in train["history"]] == [1, 2, 3]
    assert all(x["sequence"]["rows"][0]["in_norm"] > 0 for x in train["history"][1:])
    h = train["history"][-1]
    assert sum(g["trainable"] for g in h["gradients"].values()) == 1339304
    assert all(g["change"] > 0 and not g["unused"] for g in h["gradients"].values())
    for k in (
        "capture_ms",
        "preprocess_ms",
        "inference_ms",
        "data_age_ms",
        "step_ms",
        "duration_ms",
    ):
        print("Mean", k, mean(t[k] for t in tr))
    print("Mean update_ms", 1000 * mean(x["update_seconds"] for x in train["history"]))
    if device.startswith("cuda"):
        print("Mean transfer_ms", mean(t["transfer_ms"] for t in tr))
        print("Peak CUDA MiB", train["process_peak_cuda_mib"])
    assert a["evaluation"] == b["evaluation"] and a["evaluation"]["frames"] == 32
    assert len(a["transitions"]) == len(b["transitions"]) == 32
    assert not a["history"] and not b["history"]
    assert a["restored_update"] == b["restored_update"] == 3
    for x, y in zip(a["transitions"], b["transitions"], strict=True):
        for k in ("action", "observed", "reward", "terms", "terminated", "truncated"):
            assert x[k] == y[k], k
    assert resumed["restored_update"] == 3 and resumed["history"][0]["update"] == 4
    image = camera["bindings"]["image"]
    assert image["shape"] == [1, 3, 64, 64] and isclose(
        image["encoder_mean"], image["mean"] / 255, abs_tol=1e-6
    )
    assert (
        camera["distribution"] == "TanhNormal"
        and camera["physics"]["device"] == "cpu"
        and ev["evaluation"]["frames"] == 8
    )
    assert all(
        line.startswith("HTTP 204 ")
        for line in (directory / "browser.log").read_text().splitlines()
    )
    print(
        f"PASS {directory.relative_to(ROOT)} {device}: 13 GUI runs, "
        "1170 advances, replay, resume and MuJoCo"
    )


def check_precision():
    # Keep the failing long-run control separate from accepted runs.
    old = read_run("342cf90e", GPU / "target")
    fixed = read_run("a17e7f9e", GPU / "retry-precision")
    assert old["config"] == fixed["config"]
    for experiment in (old, fixed):
        check_steps(experiment)
        assert len(experiment["transitions"]) == 432
        assert len(experiment["history"]) == 18
        for h in experiment["history"]:
            assert h["sequence"]["carry_error"] == 0
            clipped = hypot(*(g["norm"] for g in h["gradients"].values()))
            assert isclose(clipped, min(h["grad_norm"], h["grad_clip"]), rel_tol=2e-6)
    before, after = [
        max(h["sequence"]["batch_error"] for h in report["history"])
        for report in (old, fixed)
    ]
    assert before > 1e-5 > after
    assert fixed["hardware"]["cudnn_conv_fp32"] == "ieee"
    check_learning(fixed, "cuda:0")
    old_model = GPU / "target/Window_Lower_Target.pt"
    assert (
        hashlib.sha256(old_model.read_bytes()).hexdigest()
        in (GPU / "target/metrics-check.log").read_text()
    )
    print("PASS CUDA GRU replay max absolute error", before, "->", after)


def check_target():
    runs = [
        json.loads(p.read_text())
        for p in sorted((GPU / "example/runs").glob("*/report.json"))
    ]
    preview, before, start, training, after, end, portable = runs
    for report in runs:
        assert report["status"] == "completed"
        assert report["hardware"]["device"] == "cuda:0"
        assert report["hardware"]["cudnn_conv_fp32"] == "ieee"
        check_steps(report)
    assert preview["mode"] == "preview"
    check_learning(training, "cuda:0")
    assert len(training["transitions"]) == 432
    assert sum(len(t["observed"]) for t in training["transitions"]) == 3456
    assert training["config"]["lr"] == 0.0001
    assert training["restored_update"] == before["restored_update"] == 3
    assert training["history"][-1]["update"] == after["restored_update"] == 21
    assert before["evaluation"]["mean_return"] == 0
    assert after["evaluation"]["mean_return"] > 0
    assert start["transitions"][-1]["after"] == end["transitions"][-1]["after"]
    for short, full in ((start, before), (end, after)):
        assert len(short["transitions"]) == 4 and len(full["transitions"]) == 24
        for x, y in zip(short["transitions"], full["transitions"][:4], strict=True):
            for key in ("name", "observed", "reward", "terms"):
                assert x[key] == y[key]
    assert start["transitions"][-1]["reward"] == 0 < end["transitions"][-1]["reward"]
    assert portable["config"]["checkpoint"] == "examples/Window_CUDA_Target.pt"
    assert after["evaluation"] == portable["evaluation"]
    print(
        "PASS CUDA target, 3456 advances, 24-step return",
        before["evaluation"]["mean_return"],
        "->",
        after["evaluation"]["mean_return"],
    )


def check_additional():
    for line in (EVIDENCE / "additional/models.sha256").read_text().splitlines():
        sha, path = line.split("  ", 1)
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha
    before, extra, after = [
        read_run(s, "additional") for s in ("8d0566ba", "3c2bfb7e", "bdd17e8b")
    ]
    for d in (before, extra, after):
        check_steps(d)
    check_learning(extra)
    assert before["evaluation"]["mean_return"] == 0
    assert after["evaluation"]["mean_return"] > 0
    assert extra["restored_update"] == 3 and after["restored_update"] == 21
    assert len(extra["transitions"]) == 432
    vector = read_run("05d05cc0", "additional")
    assert vector["trainable"] == 963 and vector["bindings"]["image"] is None
    check_learning(vector)
    live = read_run("ecb619eb", "development")
    assert len(live["transitions"]) == 12
    for t in live["transitions"]:
        assert isclose(t["elapsed_s"], (t["next_capture_ns"] - t["capture_ns"]) * 1e-9)
        assert t["frames_advanced"] == t["after"] - t["before"]
        assert isclose(
            t["discount"],
            live["config"]["gamma"] ** (t["elapsed_s"] / live["control_dt"]),
            abs_tol=1e-6,
        )
    assert (
        sum(
            t["duplicate_frame"]
            for t in read_run("d1de4090", "development")["transitions"]
        )
        == 6
    )
    assert (
        read_run("f6427ce4", "development")["transitions"][0]["frames_advanced"] is None
    )
    print("PASS recorded CPU target, MLP and real-time controls")


if __name__ == "__main__":
    main()
