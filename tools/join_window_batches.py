"""Join isolated synchronous window captures for one OFFLINE fixed-batch update.

python tools/join_window_batches.py --output NEW_DIR RUN_A RUN_B [RUN_C ...]

Use trusted, completed single-window explicit runs with audit=full and different
trajectories from the same policy. Keep report.json, initial.pt and batch.pt
together (also targets.csv for CSV sources). Reopen the original graph, clear
checkpoint, set updates=1 and select NEW_DIR/batch.pt. The source order sets
the environment axis. The first checkpoint supplies the update RNG. Rewards
are recomputed on the combined environment batch, so a custom reward that
reduces across environments can change. Never opens a window or sends input.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import torch
from tensordict import TensorDict

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowrl.checkpoint import artifact_id, window_fields


def same(a, b, path):
    """Fail at the first differing metadata key, optimizer slot or parameter."""
    if type(a) is type(b):
        if torch.is_tensor(a):
            if a.dtype == b.dtype and torch.equal(a, b):
                return
        elif isinstance(a, dict):
            if a.keys() == b.keys():
                for k in a:
                    same(a[k], b[k], f"{path}.{k}")
                return
        elif isinstance(a, (tuple, list)):
            if len(a) == len(b):
                for i, (x, y) in enumerate(zip(a, b)):
                    same(x, y, f"{path}[{i}]")
                return
        elif a == b:
            return
    raise ValueError(f"Window batches differ at {path}")


def read_run(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    cfg, canvas = report["config"], report["canvas"]
    if (
        report["status"] != "completed" or report["mode"] != "train"
        or report["engine"] != "explicit" or canvas["offline"]
        or canvas["audit"] != "full" or cfg["backend"] != "window"
        or cfg["num_envs"] != 1 or cfg["source"] not in ("constant", "csv")
    ):
        raise ValueError("Expected full online single-window training captures")
    window = json.loads(cfg["window"])
    target = window.pop("target", "")
    if not target or window.get("timing", "sync") != "sync":
        raise ValueError("Only identified synchronous windows are supported")
    ids = {}

    def load(name):
        payload = (folder / (name + ".pt")).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != canvas["identity"].get(name):
            raise ValueError(f"{folder.name}/{name}.pt does not match report.json")
        ids[name] = digest
        return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)

    ck, batch = load("initial"), load("batch")
    steps = cfg["steps"]
    if (
        ck["format"] != "canvas1" or ck["replay"] is not None
        or any(n["op"] == "RLReplay" for n in canvas["plan"])
        or batch["shape"] != [1, steps] or steps < 1
    ):
        raise ValueError("Expected one explicit on-policy [1,T] window batch")
    spec = batch["spec"]
    same(spec, ck["semantics"]["input"], "input")
    settings = spec["settings"]
    if settings["backend"] != "window" or settings["timing"] != "sync":
        raise ValueError("Expected synchronous window input")
    for key, value in window_fields(cfg["window"]).items():
        same(value, settings.get(key), f"input.settings.{key}")
    # The semantic plan also binds function signatures and parameter selections.
    for key in ("training", "policy", "reward", "tracking"):
        if key not in ck["semantics"]:
            raise ValueError(f"Missing {key} in checkpoint")
    contract = {k: ck[k] for k in ("version", "update", "semantics", "modules", "optim", "schedule")}
    contract.update(steps=steps, plan=canvas["plan"], window=window)
    if cfg["source"] == "csv":
        contract["csv"] = hashlib.sha256((folder / "targets.csv").read_bytes()).hexdigest()
    else:
        contract["constant"] = cfg["target"]

    td = TensorDict(batch["data"], batch_size=[1, steps])
    age, episode = td["step_id"], td["episode_id"]
    done = td["next", "done"]
    if not torch.equal(done, td["next", "terminated"] | td["next", "truncated"]):
        raise ValueError("Inconsistent end flags")
    if (
        age.shape != (1, steps, 1) or age[0, 0].item() != 0
        or not torch.equal(age == 0, td["is_init"])
        or not torch.equal(age[:, 1:], (age[:, :-1] + 1).masked_fill(done[:, :-1], 0))
        or not torch.equal(episode[:, 1:], episode[:, :-1] + done[:, :-1].long())
    ):
        raise ValueError("Discontinuous window trajectory")
    for key, value in (("env_id", 0), ("behavior_version", ck["version"])):
        expected = torch.full_like(age, value)
        if key in td:
            same(expected, td[key], key)
        td[key] = expected
    layout = {}
    for key, tensor in td.items(True, True):
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite data in {key}")
        layout[key] = (tensor.dtype, tuple(tensor.shape))
    contract["layout"] = layout
    source = dict(run=Path(report["run_dir"]).name, hashes=ids, original_env_id=0)
    return target, source, contract, ck, td


def join(runs, output):
    """Create a fresh, provenance-labelled [environment,time] pair."""
    if len(runs) < 2:
        raise ValueError("Provide at least two different window runs")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    sources, rows, targets, captures = [], [], set(), set()
    for i, folder in enumerate(runs):
        target, source, contract, ck, td = read_run(Path(folder))
        if target in targets or source["hashes"]["batch"] in captures:
            raise ValueError("Duplicate window or recorded batch")
        targets.add(target)
        captures.add(source["hashes"]["batch"])
        if i == 0:
            baseline, initial = contract, ck
        else:
            same(baseline, contract, "contract")
        td["env_id"].fill_(i)
        rows.append(td)
        sources.append(dict(env_id=i, **source))
    data = torch.cat(rows, dim=0)
    shape = list(data.batch_size)
    output.mkdir(parents=True, exist_ok=False)
    start, batch = output / "initial.pt", output / "batch.pt"
    with start.open("xb") as stream:
        torch.save(initial, stream)
    with batch.open("xb") as stream:
        torch.save(dict(shape=shape, spec=initial["semantics"]["input"], data=data.to_dict()), stream)
    manifest = dict(
        mode="offline_window_join", shape=shape, rng_source_env=0,
        behavior_version=initial["version"], sources=sources,
        identity=artifact_id(start, batch),
    )
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    return batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        print(join(args.runs, args.output))
    except (ValueError, KeyError, OSError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))
