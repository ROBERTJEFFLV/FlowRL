"""Replay the exported P1 CNNs directly in PyTorch against UI-collected evidence."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path("evidence/p0p4/vision")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def cnn(raw, left, state):
    weight, bias, proj, offset = state.values()
    x = raw[:, :, :, left : left + 32].float() / 255
    hidden = F.conv2d(x, weight, bias, stride=4).relu().flatten(1)
    return F.linear(hidden, proj, offset).relu()


def compare(x, ref):
    torch.testing.assert_close(x, ref, atol=2e-6, rtol=2e-5)
    return float((x - ref).abs().max().detach())


def audit(folder, shared=False, only_a=False):
    run = ROOT / folder
    tape = json.loads((run / "execution.json").read_text())
    nodes = tape["plan"]
    calls = sorted(
        (n for n in nodes if n["op"] == "RLCall"),
        key=lambda n: next(
            c["params"]["left"] for c in nodes if c["id"] + ".out" == n["inputs"]["x"]
        ),
    )
    assert len(calls) == 2
    for call in calls:
        observed = {
            row["phase"]: row["calls"]
            for row in tape["counts"]
            if row["node"] == call["id"]
        }
        assert observed == {"collect": 8, "bootstrap": 8, "check": 1, "learn": 1}
    a, b = [x["inputs"]["model"].removesuffix(".model") for x in calls]
    assert (a == b) == shared
    if folder == "17-duplicated":
        assert (
            a.count("/") == b.count("/") == 2
            and a.split("/", 1)[1] == b.split("/", 1)[1]
        )
    init = load(run / "initial.pt")["modules"]
    if folder == "final/13-only-A":
        graph = json.loads((run.parent / "P1_Copy.json").read_text())
        layers = {
            node["data"]["label"]: node["data"]["params"]["layers"]
            for node in graph["nodes"]
            if node["type"] == "SequentialModel"
        }
        assert layers["CNN A"] == layers["CNN Copy"] != layers["CNN B"]
        assert list(init[a]) == list(init[b])
        for key in init[a]:
            assert init[a][key].data_ptr() != init[b][key].data_ptr()
    updated = load(run / "latest.pt")
    chosen = updated["schedule"][0][2]
    assert len(set(chosen)) == len(chosen)
    ids = {k for k, n in chosen}
    changed = {
        k
        for k, m in init.items()
        if any(not torch.equal(x, updated["modules"][k][key]) for key, x in m.items())
    }
    assert changed == ids == ({a} if only_a else set(init))
    for k in {a, b}:
        assert sum(x.numel() for x in init[k].values()) == 8404
        if k in ids:
            assert sum(mid == k for mid, _ in chosen) == 4
    losses = load(next(run.glob("grad-*.pt")))
    value = next(n["id"] for n in nodes if n["op"] == "RLClip") + ".value"
    mse = next(n["id"] for n in nodes if n["op"] == "RLMath") + ".out"
    critic = next(n["id"] for n in nodes if n["params"].get("kind") == "critic")
    pred = next(n["id"] for n in nodes if n["params"].get("kind") == "linear")
    if not only_a:
        assert losses[pred + ".weight"]["paths"][mse].norm() > 0
    params = {
        k + "." + n: v.requires_grad_()
        for k in sorted({a, b} & ids)
        for n, v in init[k].items()
    }
    assert all(losses[k]["paths"][mse] is None for k in params)
    obs = load(run / "batch.pt")["data"]
    now = obs["state_value"]
    nxt = obs["next"]
    advantage = torch.zeros_like(now)
    carry = 0
    for t in reversed(range(now.shape[1])):
        delta = (
            nxt["reward"][:, t]
            + 0.99 * (~nxt["terminated"][:, t]) * nxt["state_value"][:, t]
            - now[:, t]
        )
        carry = delta + 0.99 * 0.95 * (~nxt["done"][:, t]) * carry
        advantage[:, t] = carry
    pixels = obs["pixels"][0]
    assert pixels.shape == (8, 3, 64, 64) and pixels.dtype == torch.uint8
    assert not torch.equal(pixels[:, :, :, :32], pixels[:, :, :, 32:])
    xa = cnn(pixels, 0, init[a])
    xb = cnn(pixels, 32, init[b])

    def grad(x, y):
        z = torch.cat([x + 2 * y, 3 * x - y, obs["observation"][0]], -1)
        v = F.linear(z, *init[critic].values())
        compare(v, now[0])
        cost = F.smooth_l1_loss(v, now[0] + advantage[0])
        return torch.autograd.grad(cost, tuple(params.values()), retain_graph=True)

    actual = grad(xa, xb)
    result = dict(
        models=[a, b],
        calls_each=observed,
        updated=sorted(changed),
        registered=len(chosen),
        max_gradient_error=max(
            compare(g, losses[k]["paths"][value]) for k, g in zip(params, actual)
        ),
    )
    if not only_a:
        z = torch.cat([xa + 2 * xb, 3 * xa - xb, obs["observation"][0]], -1).detach()
        predict = [q.requires_grad_() for q in init[pred].values()]
        cost = F.mse_loss(F.linear(z, *predict), nxt["observation"][0])
        dp = torch.autograd.grad(cost, predict)
        result["max_aux_error"] = max(
            compare(x, losses[pred + "." + name]["paths"][mse])
            for x, name in zip(dp, init[pred])
        )
    if shared:
        first, second = grad(xa, xb.detach()), grad(xa.detach(), xb)
        result["contributions"] = [
            torch.cat([g.flatten() for g in grads]).norm().item()
            for grads in (first, second)
        ]
        assert min(result["contributions"]) > 0
        result["sum_error"] = max(
            compare(g, u + v) for g, u, v in zip(actual, first, second)
        )
    return result


def perturbations():
    base = ROOT / "final"
    init = load(base / "train/initial.pt")["modules"]
    graph = json.loads((base / "P1_Camera.json").read_text())
    ids = {
        item["data"].get("label", item["type"]): item["id"] for item in graph["nodes"]
    }
    rows = {}
    raw = (
        torch.tensor(np.array(Image.open(base / "09-reference/first_frame.png")))
        .permute(2, 0, 1)
        .unsqueeze(0)
    )
    compare(raw, load(base / "train/batch.pt")["data"]["pixels"][:, 0])
    assert raw.shape == (1, 3, 64, 64) and raw.max() > 0
    for path, left, right in (
        ("09-reference", 0, 32),
        ("10-A", 4, 32),
        ("11-B", 0, 27),
        ("12-swapped", 0, 32),
    ):
        assert (base / path / "first_frame.png").read_bytes() == (
            base / "09-reference/first_frame.png"
        ).read_bytes()
        execution = json.loads((base / path / "execution.json").read_text())
        calls = {
            item["node"]: item["calls"]
            for item in execution["counts"]
            if item["phase"] == "evaluate"
        }
        nodes = {n["id"]: n for n in execution["plan"]}
        trace = {
            (n["node"], n["port"]): n
            for n in execution["trace"]
            if n["phase"] == "evaluate"
        }
        means = {}
        errors = []

        def verify(label, tensor, port="out"):
            key = ids[label]
            assert calls[key] == 1
            sample = trace[key, port]
            assert tuple(sample["shape"]) == tuple(tensor.shape)
            vals = torch.tensor(sample["values"])
            errors.append(compare(vals, tensor.flatten()[: len(vals)]))
            for attr in ("min", "max", "mean"):
                errors.append(
                    compare(torch.tensor(sample[attr]), getattr(tensor, attr)())
                )
            means[label + "." + port] = sample["mean"]

        routed = {}
        for branch, x in (("A", left), ("B", right)):
            crop = "Crop" + branch
            call = "Encode" + branch
            verify(crop, raw[:, :, :, x : x + 32].float() / 255)
            assert nodes[ids[crop]]["params"]["left"] == x
            routed[call] = cnn(raw, x, init[ids["Model" + branch]])
            verify(call, routed[call])
        order = ["EncodeA", "EncodeB"]
        if path == "12-swapped":
            order.reverse()
        i = nodes[ids["Mix"]]["inputs"]
        exported = json.loads((base / path / "graph.json").read_text())
        wiring = {
            edge["targetHandle"]: edge["source"] + "." + edge["sourceHandle"]
            for edge in exported["edges"]
            if edge["target"] == ids["Mix"]
        }
        for pin in ("a", "b"):
            assert wiring[pin] == i[pin]
        for item in exported["nodes"]:
            if item["type"] == "RLCrop":
                assert item["data"]["params"] == nodes[item["id"]]["params"]
        assert [i["a"], i["b"]] == [ids[label] + ".out" for label in order]
        a, b = [routed[n] for n in order]
        verify("Mix", a + 2 * b)
        verify("Mix", 3 * a - b, "second")
        verify("Vision", torch.cat([a + 2 * b, 3 * a - b], -1))
        rows[path] = dict(
            means=means, order=order, max_error=max(errors), calls_per_node=1
        )
    ref = rows["09-reference"]["means"]
    for key in ("EncodeA.out", "EncodeB.out"):
        assert (rows["10-A"]["means"][key] != ref[key]) == (key == "EncodeA.out")
        assert (rows["11-B"]["means"][key] != ref[key]) == (key == "EncodeB.out")
        assert rows["12-swapped"]["means"][key] == ref[key]
    return rows


def device_and_restore():
    base = ROOT / "final"
    trained = json.loads((base / "train/report.json").read_text())
    evaluated = json.loads((base / "eval/report.json").read_text())
    assert trained["bindings"]["image"]["consumer"] == "RLInput.pixels"
    assert trained["bindings"]["image"]["encoder_transform"] == "÷ 255"
    assert evaluated["restored_update"] == 1
    assert evaluated["evaluation"]["frames"] == 16
    hardware = trained["hardware"]
    assert hardware["parameter_devices"] == hardware["gradient_devices"] == ["cuda:0"]
    assert (
        hardware["image_device"]
        == hardware["loss_device"]
        == hardware["observation_device"]
        == "cuda:0"
    )
    return {
        "gpu": hardware["gpu_name"],
        "loss": trained["history"][-1]["loss"],
        "restored": evaluated["restored_update"],
        "evaluation": {
            k: evaluated["evaluation"][k] for k in ("frames", "episodes", "mean_return")
        },
    }


if __name__ == "__main__":
    result = {
        folder: audit(
            folder, shared=folder == "14-shared", only_a=folder.endswith("-only-A")
        )
        for folder in (
            "train",
            "14-shared",
            "15-only-A",
            "16-nested",
            "17-duplicated",
            "final/train",
            "final/13-only-A",
        )
    }
    result["perturbations"] = perturbations()
    result["device_and_restore"] = device_and_restore()
    print(json.dumps(result, indent=2))
