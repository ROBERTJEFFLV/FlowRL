"""Offline multi-window updates must never acquire an X11 control lease."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from flowrl import run
from flowrl.canvas import Graph
from flowrl.checkpoint import artifact_id
from tools.join_window_batches import join
from test_canvas import simple
from test_external import config, options, visual as visual


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.fixture
def runs(tmp_path, visual, monkeypatch):
    base, shared, *_ = simple()
    shared.inputs["x"] = shared.inputs["x"].node["pixels"]
    shared.params.update(kind="cnn", width=4)
    g = Graph(base.root, base.end)
    cfg = config(tmp_path)
    cfg.eval_steps = 0
    step = visual.step

    def other_scene(self, action):
        event = step(self, action)
        self.image += 12
        return event

    first = run(cfg, graph=g)
    monkeypatch.setattr(visual, "step", other_scene)
    other = options().model_copy(update={"target": "isolated-second-client"})
    second = run(replace(cfg, window=other.model_dump_json()), graph=g)
    return cfg, g, [Path(r["run_dir"]) for r in (first, second)]


def test_one_offline_update_from_two_window_captures(tmp_path, runs, monkeypatch):
    from flowrl import runner

    cfg, g, paths = runs
    output = tmp_path / "joined"
    batch_path = join(paths, output)
    merged = load(batch_path)
    assert merged["shape"] == [2, cfg.steps]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["identity"] == artifact_id(output / "initial.pt", batch_path)
    for i, src in enumerate(paths):
        single = load(src / "batch.pt")["data"]
        assert manifest["sources"][i]["run"] == src.name
        assert merged["data"]["env_id"][i].eq(i).all()
        assert merged["data"]["behavior_version"][i].eq(0).all()
        for key in ("action", "pixels", "episode_id", "step_id", "action_log_prob"):
            assert torch.equal(merged["data"][key][i], single[key][0])

    def forbidden(*args, **kwargs):
        pytest.fail("offline join attempted a live device or sampler")

    for name in ("make_env", "TargetSource", "Sampler"):
        monkeypatch.setattr(runner, name, forbidden)
    joint = replace(cfg, num_envs=2)
    with pytest.raises(ValueError, match="窗口"):
        run(joint, graph=g)
    # The window UI always supplies num_envs=1. Only a valid offline manifest
    # can replace that value with the actual number of source windows.
    update = run(cfg, graph=Graph(g.root, g.end, str(batch_path)))
    assert update["canvas"]["environment_steps"] == 0
    assert update["history"][0]["frames"] == 2 * cfg.steps
    assert update["history"][0]["ratio_error"] < 1e-5
    assert update["canvas"]["version"] == 1
    saved = load(Path(update["checkpoint"]))
    before = load(output / "initial.pt")
    assert any(
        not torch.equal(tensor, saved["modules"][name][key])
        for name, state in before["modules"].items() for key, tensor in state.items()
    )
    with pytest.raises(FileExistsError):
        join(paths, output)
    assert manifest["identity"] == artifact_id(output / "initial.pt", batch_path)
    manifest["identity"]["batch"] = "0" * 64
    (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        run(cfg, graph=Graph(g.root, g.end, str(batch_path)))


def test_refuse_duplicate_mismatch_and_wrong_pair(tmp_path, runs):
    _, _, paths = runs
    dest = tmp_path / "rejected"
    with pytest.raises(ValueError, match="Duplicate"):
        join([paths[0], paths[0]], dest)
    initial = paths[1] / "initial.pt"
    report_file = paths[1] / "report.json"
    report = json.loads(report_file.read_text())
    original = initial.read_bytes()
    for field in ("modules", "version", "optim", "reward", "training"):
        initial.write_bytes(original)
        ck = load(initial)
        if field == "modules":
            ck["modules"]["shared"]["0.weight"].add_(1)
        elif field == "version":
            ck["version"] += 1
        elif field == "optim":
            ck["optim"]["opt"]["param_groups"][0]["lr"] = 42.0
        else:
            ck["semantics"][field] = "incompatible"
        torch.save(ck, initial)
        report["canvas"]["identity"] = artifact_id(initial, paths[1] / "batch.pt")
        report_file.write_text(json.dumps(report))
        with pytest.raises(ValueError, match=field):
            join(paths, dest)
        assert not dest.exists()
    initial.write_bytes(original)
    with pytest.raises(ValueError, match="report.json"):
        join(paths, dest)
    assert not dest.exists()
