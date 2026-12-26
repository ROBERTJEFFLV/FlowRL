"""Offline regression of continuous expert actions. No environment is created."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from flowrl.models import mlp


def read_split(path, features, actions, group="episode", holdout=0.2):
    """Reserve the last groups in first-appearance order, before shuffling samples."""
    columns = [*features, *actions]
    if not features or not actions or not all(columns) or len(set(columns)) != len(columns):
        raise ValueError("Features and actions must be nonempty, unique and disjoint")
    if not 0 < holdout < 1:
        raise ValueError("holdout must lie strictly between 0 and 1")
    rows, groups = [], []
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = [k for k in columns + ([group] if group else []) if k not in fields]
        if missing or len(fields) != len(set(fields)):
            raise ValueError(f"Missing columns {missing} or duplicate header in {path}")
        if group in columns:
            raise ValueError("Split group must not be a feature or label")
        for row in reader:
            try:
                values = [float(row[k]) for k in columns]
                gid = row[group].strip() if group and row[group] else None
                if (group and not gid) or not all(math.isfinite(v) for v in values):
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: bad numeric value or group") from exc
            groups.append(gid if group else len(groups))
            rows.append(values)
    ids = list(dict.fromkeys(groups))
    if len(ids) < 2:
        raise ValueError("Need at least two groups, or select --group '' to split rows chronologically")
    n = min(len(ids) - 1, math.ceil(len(ids) * holdout))
    kept = set(ids[-n:])
    test = torch.tensor([g in kept for g in groups])
    data = torch.tensor(rows, dtype=torch.float32)
    if not data.isfinite().all():
        raise ValueError("Sample exceeds float32 range")
    return data[~test], data[test]


def fit(train, test, features, actions, *, epochs=40, hidden=32, batch=32, lr=0.005, seed=7):
    """Return a portable weight bundle. Statistics use the training partition only."""
    if min(epochs, hidden, batch, lr) <= 0 or not math.isfinite(lr):
        raise ValueError("epochs, hidden, batch and lr must be positive and finite")
    torch.manual_seed(seed)
    d = len(features)
    mu = train[:, :d].mean(0)
    sd = train[:, :d].std(0, correction=0)
    sd = torch.where(sd > 1e-6, sd, torch.ones_like(sd))
    loader = DataLoader(TensorDataset((train[:, :d] - mu) / sd, train[:, d:]),
                        batch_size=batch, shuffle=True)
    model = mlp(d, hidden, len(actions))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = mse(model(x), y)
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        def error(data):
            pred = model((data[:, :d] - mu) / sd)
            result = mse(pred, data[:, d:]).item()
            if not math.isfinite(result):
                raise FloatingPointError("Nonfinite evaluation loss")
            return result
        metrics = {"train_n": len(train), "heldout_n": len(test),
                   "train_mse": error(train), "heldout_mse": error(test)}
    return {"features": list(features), "actions": list(actions), "hidden": hidden,
            "mean": mu, "std": sd, "seed": seed, "state_dict": model.state_dict(),
            "metrics": metrics}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=Path(__file__).with_name("offline.csv"))
    p.add_argument("--features", nargs="+", default=["position", "velocity", "target"])
    p.add_argument("--actions", nargs="+", default=["action"])
    p.add_argument("--group", default="episode", help="Group ID column, or '' to withhold trailing rows")
    p.add_argument("--holdout", type=float, default=0.2)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--output", type=Path, help="Optional path for new weights file")
    args = p.parse_args(argv)
    if args.output and args.output.exists():
        p.error("Output exists; choose a new path")
    features, actions = ([s.strip() for pair in fields for s in pair.split(",")]
                         for fields in (args.features, args.actions))
    try:
        train, test = read_split(args.csv, features, actions, args.group, args.holdout)
        result = fit(train, test, features, actions, epochs=args.epochs, hidden=args.hidden,
                     batch=args.batch, lr=args.lr, seed=args.seed)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as f:
                torch.save(result, f)
    except (OSError, ValueError, FloatingPointError) as exc:
        p.error(str(exc))
    print(json.dumps(result["metrics"], allow_nan=False))


if __name__ == "__main__":
    main()
