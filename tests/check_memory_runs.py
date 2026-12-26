"""Audit the GUI runs without creating or executing a workflow."""

import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchrl.modules import TanhNormal


def read(path):
    return json.loads(path.read_text())


def load(root, name):
    return torch.load(next(root.glob(name)), map_location="cpu", weights_only=True)


def distance(a, b):
    assert a.keys() == b.keys() and a
    assert all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype for k in a)
    errors = torch.stack([(a[k].double() - b[k].double()).abs().max() for k in a])
    assert errors.isfinite().all()
    return errors.max().item()


def compare(a, b):
    # Nesting the GRU adds its parent path, but preserves all leaf IDs.
    def weights(path, file):
        return {
            (k.split("/")[-1], name): v
            for k, mod in load(path, file)["modules"].items()
            for name, v in mod.items()
        }

    def grads(path, update):
        items = load(path, f"grad-{update}-*.pt")
        return {
            (k.split("/")[-1], name): d[name]
            for k, d in items.items()
            for name in ("raw", "clipped", "delta")
        }

    x, y = [load(p, "batch.pt")["data"] for p in (a, b)]
    result = {
        key: distance({key: x[key]}, {key: y[key]})
        for key in ("pixels", "memory_out", "state_value", "action_log_prob", "action")
    }
    for key in ("initial", "latest"):
        result[key] = distance(*(weights(p, key + ".pt") for p in (a, b)))
    for i in (1, 2):
        result[f"grad_clipped_delta_{i}"] = distance(*(grads(p, i) for p in (a, b)))
    return result


@torch.no_grad()
def independent(path, name):
    """Independent PyTorch evaluation of the seven recorded policy calls."""
    data = load(path, "batch.pt")["data"]
    weights = load(path, "initial.pt")["modules"]
    layers = {
        n["params"].get("kind", n["op"]): weights[n["id"]]
        for n in read(path / "plan.json")
        if n["id"] in weights
    }
    reset = data["is_init"][0, :, 0]
    terminal, timeout = [data["next"][k][0, :, 0] for k in ("terminated", "truncated")]
    assert reset[0] and reset[1:].any()
    assert torch.equal((terminal | timeout)[:-1], reset[1:])
    before, after = [data[k][0] for k in ("memory", "memory_out")]
    assert torch.equal(before[1:][~reset[1:]], after[:-1][~reset[1:]])
    image = data["pixels"][0].float() / 255
    cnn = layers["cnn"]
    features = (
        F.conv2d(image, cnn["0.weight"], cnn["0.bias"], 2, 1).relu().mean((-2, -1))
    )
    states, heads = [], []
    if "RLGRU" in layers:
        x = features if name == "GRU" else data["observation"][0]
        for i in range(2):
            cell = nn.GRUCell(x.size(-1), 8)
            cell.load_state_dict(
                {k: layers["RLGRU"][f"cells.{i}.{k}"] for k in cell.state_dict()}
            )
            if name == "GateEdit":
                # Feed ir into z by substituting the input projection rows.
                for tensor in (cell.weight_ih, cell.bias_ih):
                    tensor[8:16].copy_(tensor[:8])
            x = cell(x, before[:, i * 8 : i * 8 + 8].masked_fill(reset[:, None], 0))
            states.append(x)
        heads.append(x)
    if "RLLSTM" in layers:
        cell = nn.LSTMCell(features.size(-1), 12)
        cell.load_state_dict(
            {k: layers["RLLSTM"]["cells.0." + k] for k in cell.state_dict()}
        )
        h, c = before[:, -24:].chunk(2, -1)
        h, c = cell(
            features,
            (h.masked_fill(reset[:, None], 0), c.masked_fill(reset[:, None], 0.125)),
        )
        states.extend([h, c])
        heads.append(h)

    def head(kind):
        return F.linear(torch.cat(heads, -1), **layers[kind])

    loc, raw = head("actor").chunk(2, -1)
    # The InvertedPendulum-v5 slider motor has fixed control limits [-3,3].
    dist = TanhNormal(loc, F.softplus(raw) + 1e-4, low=-3.0, high=3.0, event_dims=1)
    expected = {
        "memory_out": torch.cat(states, -1),
        "state_value": head("critic"),
        "action_log_prob": dist.log_prob(data["action"][0]),
    }
    error = distance(expected, {k: data[k][0] for k in expected})
    assert error < 1e-5, (name, error)
    return dict(
        max_error=error, terminals=int(terminal.sum()), timeouts=int(timeout.sum())
    )


def verify(path):
    result = {}
    for name in ("GRU", "LSTM", "Fusion", "Cell", "GateEdit"):
        preview, train, evaluation = [
            read(path / f"P2_{name}-{mode}" / "report.json")
            for mode in ("preview", "train", "eval")
        ]
        assert all(r["status"] == "completed" for r in (preview, train, evaluation))
        assert (
            evaluation["restored_update"] == 2
            and evaluation["evaluation"]["frames"] == 6
        )
        hardware = train["hardware"]
        assert (
            hardware["device"]
            == hardware["image_device"]
            == hardware["loss_device"]
            == "cuda:0"
        )
        assert (
            hardware["gradient_devices"] == hardware["parameter_devices"] == ["cuda:0"]
        )
        rows = train["history"]
        assert len(rows) == 2
        for row in rows:
            assert row["optimizer_unique"]
            assert len(row["sequence_check"]) == {"GRU": 2, "LSTM": 3}.get(name, 4)
            for k in row["sequence_check"]:
                if k != "value":
                    node = k.rsplit(".", 1)[0]
                    for parts in row["steps"][0]["paths"].values():
                        assert parts[node] > 0
                    assert row["steps"][0]["delta"][node] > 0
        ratio = max(row["ratio_error"] for row in rows)
        replay = max(max(row["sequence_check"].values()) for row in rows)
        assert max(ratio, replay) < 1e-5
        result[name] = dict(
            max_ratio_error=ratio,
            max_replay_error=replay,
            independent=independent(path / f"P2_{name}-train", name),
        )
    base, cell, edit = [
        path / f"P2_{name}-train" for name in ("Fusion", "Cell", "GateEdit")
    ]
    equal = compare(base, cell)
    assert equal["initial"] == 0 and max(equal.values()) < 1e-5
    c, e = [{n["id"]: n for n in read(p / "plan.json")} for p in (cell, edit)]
    assert c.keys() == e.keys()
    (changed,) = [k for k in c if c[k] != e[k]]
    previous = c[changed]["inputs"]["a"]
    assert previous.endswith(".iz")
    c[changed]["inputs"]["a"] = previous[:-2] + "ir"
    assert c == e
    diff = compare(cell, edit)
    assert (
        diff["initial"] == 0
        and diff["memory_out"] > 1e-5
        and diff["grad_clipped_delta_1"] > 1e-5
    )
    return dict(result, equivalent_max_abs=equal, edited_max_abs=diff)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
