"""Inspect frozen trials and manually labelled external UI frames with NumPy."""

import argparse
import collections
import json
from pathlib import Path
import numpy as np
from PIL import Image


def stats(numbers):
    a = np.array(numbers)
    return dict(
        mean=float(a.mean()),
        sd=float(a.std(ddof=1)),
        p50=float(np.percentile(a, 50)),
        p95=float(np.percentile(a, 95)),
    )


def timing(root):
    data = []
    for n in (1, 2, 4):
        raw = json.loads((root / "window-controls" / f"frozen-{n}.json").read_text())
        for mode in ("total", "per_window", "wall"):
            rows = [s for s in raw if s["mode"] == mode]
            assert len(rows) == 3
            controls = [c for r in rows for step in r["steps"] for c in step["rows"]]
            assert all(
                c["observed"] == list(range(c["first"] + 1, c["first"] + 31))
                for c in controls
            )
            data.append(
                dict(
                    n=n,
                    mode=mode,
                    rate=stats([r["rate"] for r in rows]),
                    latency_ms=stats([c["hold_ms"] for c in controls]),
                    max_reward_error=max(c["delta_reward"] for c in controls),
                    reset_s=stats([r["reset_s"] for r in rows]),
                    frames_sec=stats([r["frames_s"] for r in rows]),
                )
            )
    speed = json.loads((root / "isolated" / "speed.json").read_text())
    template = speed[0]["samples"]
    assert all(
        [(v["hash"], v["reward"], v["observed"]) for v in row["samples"]]
        == [(v["hash"], v["reward"], v["observed"]) for v in template]
        for row in speed
    )
    return dict(
        windows=data,
        speed={
            mode: stats(
                [
                    v["hold_ms"]
                    for row in speed
                    if row["repeat"] and row["mode"] == mode
                    for v in row["samples"]
                ]
            )
            for mode in ("normal", "fast", "restore")
        },
    )


def labels(root):
    folder = root / "isolated" / "labels"
    rows = json.loads((folder / "manual.json").read_text())["manual_observations"]
    baseline = np.asarray(Image.open(folder / "4522.png").convert("RGB")).astype(float)

    def detect(frame):
        return float(np.abs(frame - baseline)[38:56, 432:448].mean() / 255)

    annotated = []
    for row in rows:
        a = np.asarray(
            Image.open(folder / (str(row["frame"]) + ".png")).convert("RGB")
        ).astype(float)
        level = detect(a)
        annotated.append(
            dict(
                frame=row["frame"],
                label=row["player2"] == 1,
                changed=level >= 0.05,
                delta=level,
            )
        )
    tp = sum(x["label"] and x["changed"] for x in annotated)
    fp = sum(not x["label"] and x["changed"] for x in annotated)
    fn = sum(x["label"] and not x["changed"] for x in annotated)

    # Numeric perturbations on already captured observations. No additional UI trials.
    def delta(y, x, size, value):
        a = baseline.copy()
        a[y : y + size, x : x + size] = value
        return detect(a)

    negatives = dict(
        paddle=delta(254, 24, 16, 0),
        background_flash=delta(180, 160, 130, 255),
        frame_counter=delta(412, 6, 48, 0),
        reset=detect(baseline),
        score_occlusion=delta(38, 432, 16, 255),
    )
    assert negatives["score_occlusion"] >= 0.05
    return dict(
        annotations=annotated,
        precision=tp / (tp + fp),
        recall=tp / (tp + fn),
        artificial=negatives,
    )


def policies(root):
    folder = root / "isolated" / "quality"
    summaries = []
    for ep in json.loads((folder / "episodes.json").read_text()):
        samples = ep["samples"]
        assert ep["steps"] == 8 and ep["reason"] == "horizon"
        entropy = []
        for row in samples:
            if row["probs"]:
                p = np.asarray(row["probs"])
                entropy.append(float(-(p * np.log(p)).sum()))
        summaries.append(
            dict(
                policy=ep["policy"],
                opening=ep["opening"],
                proxy=ep["proxy"],
                duration=ep["seconds"],
                actions=dict(collections.Counter(row["key"] for row in samples)),
                entropy=stats(entropy) if entropy else None,
                reason=ep["reason"],
            )
        )
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    (root / "window-summary.json").write_text(
        json.dumps(
            dict(**timing(root), scores=labels(root), policies=policies(root)), indent=2
        )
    )
