"""Isolated CPU tensors, corrupt pairs and stdlib-only snapshot browsing."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from flowrl.env_snapshot import list_variables, read_variable, write_snapshot


def test_write_once_noncontiguous_data_and_stdlib_reader(tmp_path):
    t = torch.arange(24, dtype=torch.float32, requires_grad=True).reshape(6, 4).T
    before = t.detach().clone()
    metadata = {
        "state/speed": {"unit": "m/s", "frame": "body", "source": "state", "reward_allowed": True}
    }
    report = write_snapshot(
        tmp_path, {"state/speed": t, "done": torch.tensor([True, False])}, metadata
    )
    assert list_variables(tmp_path) == report["variables"]
    assert "values" not in json.dumps(report, allow_nan=False)
    v = read_variable(tmp_path, "state/speed", offset=6, limit=5)
    assert v["shape"] == [4, 6] and v["dtype"] == "float32" and v["unit"] == "m/s"
    assert v["values"] == [1, 5, 9, 13, 17] and v["next_offset"] == 11
    assert v["preview"] == before.flatten()[:8].tolist()
    assert v["min"] == 0 and v["max"] == 23 and v["mean"] == 11.5
    assert v["finite_count"] == 24 and v["available"] and v["reward_allowed"]
    done = read_variable(tmp_path, "done")
    assert done["values"] == [True, False] and done["unit"] is None and done["frame"] is None
    assert not done["reward_allowed"]
    assert done["mean"] == 0.5 and type(done["min"]) is int and type(done["max"]) is int
    assert t.requires_grad and torch.equal(t, before)
    with pytest.raises(ValueError):
        write_snapshot(tmp_path, {"replacement": torch.ones(1)}, {})
    code = """
import sys
from flowrl.env_snapshot import read_variable
assert read_variable(sys.argv[1], 'state/speed', 6, 2)['values']==[1,5]
assert not {'torch','numpy','tensordict'} & sys.modules.keys()
"""
    subprocess.run(
        [sys.executable, "-B", "-S", "-c", code, str(tmp_path)],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )


def test_masks_and_nonfinite_values_are_distinct_from_real_zeros(tmp_path):
    name = "next/clearance"
    x = torch.tensor([[0.0, float("nan")], [91.0, 92.0], [float("inf"), 2.0]])
    mask = torch.tensor([True, False, True])
    meta = {
        name: {
            "mask": mask,
            "unit": "m/s²",
            "source": "provider/clearance",
            "reward_allowed": True,
        },
        "state/unavailable": {"available": False},
    }
    write_snapshot(tmp_path, {name: x}, meta)
    v = read_variable(tmp_path, name)
    assert v["values"] == [0.0, None, None, None, None, 2.0]
    assert v["valid"] == [True, True, False, False, True, True]
    assert v["finite_count"] == v["nonfinite_count"] == v["missing_count"] == 2
    assert v["mean"] == 1 and v["min"] == 0 and v["max"] == 2
    assert v["available"] and not v["reward_allowed"]
    assert x[1].tolist() == [91.0, 92.0]
    assert not read_variable(tmp_path, "state/unavailable")["available"]
    assert read_variable(tmp_path, name, offset=6)["values"] == []


@pytest.mark.parametrize(
    "dtype",
    [
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.bfloat16,
    ],
)
def test_scalar_and_numeric_dtype_roundtrip(tmp_path, dtype):
    t = torch.tensor(37, dtype=dtype)
    write_snapshot(tmp_path, {"scalar": t}, {})
    v = read_variable(tmp_path, "scalar")
    assert v["values"] == [37] and v["shape"] == [] and v["mean"] == 37


def test_finite_statistics_cover_overflow_and_all_invalid_masks(tmp_path):
    high = torch.finfo(torch.float64).max
    write_snapshot(
        tmp_path,
        {"max": torch.tensor([high, high], dtype=torch.float64), "missing": torch.arange(3)},
        {"missing": {"mask": torch.zeros(3, dtype=torch.bool)}},
    )
    assert read_variable(tmp_path, "max")["mean"] == high
    v = read_variable(tmp_path, "missing")
    assert not v["available"] and v["finite_count"] == 0 and v["mean"] is None


@pytest.mark.parametrize(
    "name",
    [
        "../x",
        "/etc/path",
        "a//b",
        "a\\b",
        "state/.secret",
        "state/token",
        "_private",
        "provider/ghp_" + "x" * 12,
        "info/sk-" + "x" * 12,
        "state/github_pat_" + "x" * 12,
        "auth/cookie",
        "a\n",
    ],
)
def test_invalid_or_sensitive_names_never_create_artifacts(tmp_path, name):
    with pytest.raises(ValueError):
        write_snapshot(tmp_path, {name: torch.ones(1)}, {})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("offset", "limit"), [(-1, 3), (False, 1), (2, 1), (0, 1025), (0, False), (0, 0)]
)
def test_paging_bounds(tmp_path, offset, limit):
    write_snapshot(tmp_path, {"x": torch.ones(1)}, {})
    with pytest.raises(ValueError):
        read_variable(tmp_path, "x", offset, limit)


@pytest.mark.parametrize(
    "damage",
    [
        "flip",
        "truncate",
        "append",
        "duplicate_key",
        "duplicate_variable",
        "shape",
        "offset",
        "dtype",
        "path",
        "summary",
    ],
)
def test_corruption_and_structural_errors_fail_closed(tmp_path, damage):
    write_snapshot(tmp_path, {"x": torch.tensor([3.0, 4.0])}, {})
    binary = tmp_path / "environment.bin"
    manifest = tmp_path / "environment.json"
    data = binary.read_bytes()
    if damage == "flip":
        binary.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    elif damage == "truncate":
        binary.write_bytes(data[:-1])
    elif damage == "append":
        binary.write_bytes(data + b"x")
    elif damage == "duplicate_key":
        manifest.write_bytes(b'{"schema":1,' + manifest.read_bytes()[1:])
    else:
        doc = json.loads(manifest.read_bytes())
        row = doc["variables"][0]
        if damage == "duplicate_variable":
            doc["variables"].append({**row, "offset": len(data)})
            binary.write_bytes(data * 2)
            doc["sha256"] = hashlib.sha256(data * 2).hexdigest()
        elif damage == "shape":
            row["shape"] = [999999999]
        elif damage == "offset":
            row["offset"] = 1
        elif damage == "dtype":
            row["dtype"] = "object"
        elif damage == "path":
            row["name"] = "../bad"
        else:
            row["preview"] = [-1, -2]
        doc.pop("catalog_sha256")
        doc["catalog_sha256"] = hashlib.sha256(
            json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()
        ).hexdigest()
        manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        list_variables(tmp_path)
    with pytest.raises(ValueError):
        read_variable(tmp_path, "x")


def test_no_links_or_fifos_and_no_overwrite(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(run, target_is_directory=True)
    with pytest.raises(ValueError):
        write_snapshot(alias, {"x": torch.ones(1)}, {})
    write_snapshot(run, {"x": torch.ones(1)}, {})
    with pytest.raises(ValueError):
        list_variables(alias)
    data = run / "environment.bin"
    original = tmp_path / "original"
    data.rename(original)
    data.symlink_to(original)
    with pytest.raises(ValueError):
        list_variables(run)
    data.unlink()
    os.link(original, data)
    with pytest.raises(ValueError):
        list_variables(run)
    data.unlink()
    os.mkfifo(data)
    with pytest.raises(ValueError):
        list_variables(run)


@pytest.mark.parametrize(
    "meta",
    [
        {"mask": torch.zeros(1)},
        {"mask": torch.ones(3, dtype=torch.bool)},
        {"unit": "../file"},
        {"unit": "ghp_" + "x" * 12},
        {"source": "session/token"},
        {"reward_allowed": "no"},
    ],
)
def test_reject_invalid_metadata(tmp_path, meta):
    with pytest.raises(ValueError):
        write_snapshot(tmp_path, {"x": torch.ones(2)}, {"x": meta})
    assert not list(tmp_path.iterdir())
