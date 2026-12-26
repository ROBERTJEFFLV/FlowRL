"""Cross-check real UI reports after the fact. No imports of the trainer or controller."""

import argparse
import json
from pathlib import Path
import statistics
import torch


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def state_pairs(a, b, prefix=""):
    assert a.keys() == b.keys()
    for key in a:
        tag = prefix + str(key)
        if isinstance(a[key], dict):
            yield from state_pairs(a[key], b[key], tag + ".")
        elif torch.is_tensor(a[key]):
            assert a[key].shape == b[key].shape
            yield tag, a[key], b[key]


def workers(paths):
    rows = {}
    for path in sorted(paths.iterdir()):
        if not (path / "report.json").is_file():
            continue
        r = json.loads((path / "report.json").read_text())
        cfg = r["config"]
        if cfg["env_id"] == "InvertedPendulum-v5" and r["mode"] == "train":
            rows.setdefault((cfg["num_envs"], cfg["workers"]), (path, r))
    result = []
    for n in (1, 2, 4):
        left, serial = rows[n, "serial"]
        right, parallel = rows[n, "process"]
        p = parallel["physics"]
        assert (
            len(set(p["worker_pids"])) == n and serial["physics"]["seeds"] == p["seeds"]
        )
        assert len(set(p["seeds"])) == n
        stat = dict(
            serial=left.name,
            process=right.name,
            n=n,
            pids=p["worker_pids"],
            seeds=p["seeds"],
            loss=parallel["history"][0]["loss"],
            ratio_error=parallel["history"][0]["ratio_error"],
        )
        a, b = (load(root / "batch.pt")["data"] for root in (left, right))
        stat["differences"] = {}
        for name, x, y in state_pairs(a, b):
            d = (x.double() - y.double()).abs()
            stat["differences"][name] = dict(max=d.max().item(), index=int(d.argmax()))
            assert d.max() < 1e-5, (name, d.max())
        done = b["next"]["done"][:, :-1]
        assert torch.equal(done, b["is_init"][:, 1:])
        assert torch.equal(
            b["memory"][:, 1:], b["memory_out"][:, :-1].masked_fill(done, 0)
        )
        assert torch.equal(
            b["episode_id"][:, 1:], b["episode_id"][:, :-1] + done.long()
        )
        assert torch.equal(
            b["step_id"][:, 1:], (b["step_id"][:, :-1] + 1).masked_fill(done, 0)
        )
        assert torch.equal(
            b["observation"][:, 1:][~done.squeeze(-1)],
            b["next"]["observation"][:, :-1][~done.squeeze(-1)],
        )
        stat["partial_reset"] = torch.nonzero(done.any(0) & ~done.all(0))[:, 0].tolist()
        stat["reset_indices"] = done.squeeze(-1).nonzero().tolist()
        stat["actions_shape"] = list(a["action"].shape)
        stat["memory_shape"] = list(a["memory"].shape)
        stat["zero_inputs"] = int((b["memory"].norm(dim=-1) == 0).sum())
        stat["weights_max"] = max(
            (x.double() - y.double()).abs().max().item()
            for k, x, y in state_pairs(
                load(left / "latest.pt")["modules"],
                load(right / "latest.pt")["modules"],
            )
        )
        assert stat["weights_max"] < 1e-5
        result.append(stat)
    return result


def distribution(values):
    t = torch.tensor(values, dtype=torch.float64)
    return dict(
        mean=statistics.mean(values),
        sd=statistics.stdev(values) if len(values) > 1 else None,
        p50=t.quantile(0.5).item(),
        p95=t.quantile(0.95).item(),
    )


def performance(paths, output):
    rows = []
    for timing in sorted(output.glob("hot-*.json")):
        event = json.loads(timing.read_text())
        p = paths / event["path"]
        r = json.loads((p / "report.json").read_text())
        history = r["history"][0]
        steps = r["transitions"]
        n = len(steps)
        assert n == 8
        frames = [i for t in steps for i in t["observed"]]
        assert frames == list(range(4523, 4763))
        assert all(t["released"] for t in steps)
        wall = event["end"] - event["begin"]
        collect = history["sample_seconds"]
        item = dict(
            run=p.name,
            warmup=not rows,
            samples=n,
            frames=len(frames),
            wall_s=wall,
            ui_rate=n / wall,
            frame_rate=30 * n / wall,
            collect_rate=n / collect,
            collect_s=collect,
            update_ms=1000 * history["update_seconds"],
            rss_mib=r["process_peak_rss_mib"],
            cuda_mib=r["process_peak_cuda_mib"],
            resets=len(r["physics"]["resets"]),
            action=[t["name"] for t in steps],
            reward=[t["reward"] for t in steps],
            identity=r["canvas"]["identity"],
        )
        for k in (
            "duration_ms",
            "step_ms",
            "capture_ms",
            "preprocess_ms",
            "inference_ms",
            "transfer_ms",
            "data_age_ms",
        ):
            item[k] = distribution([t[k] for t in steps])
        item["h2d_bytes"] = sum(t["h2d_bytes"] for t in steps)
        item["files"] = {f.name: f.stat().st_size for f in p.glob("*.pt")}
        rows.append(item)
    assert len(rows) >= 4
    assert all(
        i["action"] == rows[0]["action"] and i["reward"] == rows[0]["reward"]
        for i in rows
    )
    return dict(
        trials=rows,
        summary={
            k: distribution([i[k] for i in rows[1:]])
            for k in (
                "wall_s",
                "ui_rate",
                "frame_rate",
                "collect_rate",
                "collect_s",
                "update_ms",
                "cuda_mib",
            )
        },
    )


def wiring(
    paths, out, graph="blind/Round2_Blind.json", reference="offline/replay.json"
):
    graph = json.loads((out / graph).read_text())
    replay = json.loads((out / reference).read_text())
    base = paths / replay[0]["base"]
    r = json.loads((base / "report.json").read_text())
    reads = r["canvas"]["reads"]
    edges = {
        (x["source"], x["sourceHandle"], x["target"], x["targetHandle"])
        for x in graph["edges"]
    }
    actual = {(x["source"], x["port"], x["target"], x["input"]) for x in reads}
    assert actual <= edges
    plan = {
        (v.rsplit(".", 1)[0], v.rsplit(".", 1)[1], op["id"], k)
        for op in r["canvas"]["plan"]
        for k, v in op["inputs"].items()
        if "." in v
    }
    assert actual <= plan and plan <= edges
    declarations = [
        dict(
            source=s,
            port=a,
            target=t,
            input=b,
            read=(s, a, t, b) in actual,
            planned=(s, a, t, b) in plan,
        )
        for s, a, t, b in sorted(edges)
    ]
    identity = r["canvas"]["identity"]
    start = load(base / "latest.pt")
    rows = []
    for item in replay[1:]:
        dest = paths / item["run"]
        current = json.loads((dest / "report.json").read_text())
        assert current["canvas"]["identity"] == identity
        assert current["canvas"]["environment_steps"] == 0
        after = load(dest / "latest.pt")
        assert torch.equal(start["rng"], after["rng"]) and torch.equal(
            start["cuda"], after["cuda"]
        )
        details = {"run": dest.name, "cut": item["cut"], "weights": {}}
        for name, x, y in state_pairs(start["modules"], after["modules"]):
            diff = (x.double() - y.double()).abs()
            details["weights"][name] = dict(
                max=diff.max().item(), index=int(diff.argmax())
            )
        for i, (x, y) in enumerate(
            zip(r["history"][0]["steps"], current["history"][0]["steps"], strict=True)
        ):
            assert i or x["loss"] == y["loss"]
            details["loss_" + str(i + 1)] = y["loss"]
        assert any(w["max"] > 0 for w in details["weights"].values()) == item["cut"]
        rows.append(details)
    return dict(
        base=base.name,
        identity=identity,
        total=len(edges),
        reads=len(actual),
        plan=len(plan),
        edges=declarations,
        paths=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    for name, value in (
        ("workers", workers(a.runs)),
        ("wiring", wiring(a.runs, a.output)),
        ("timing", performance(a.runs, a.output / "blind")),
    ):
        (a.output / (name + ".json")).write_text(json.dumps(value, indent=2))
