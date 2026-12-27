"""Independent PyTorch replay of the round-two camera UI experiments.

Read only the user-visible graph export, fixed input, saved initialization and
optimizer probes. Never create an environment, execute a graph, or invoke GAE.
"""

import csv
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from torchrl.modules import TanhNormal
from check_memory_runs import read, load


def unpack(graph):
    names = {}
    for n in graph["nodes"]:
        names[n["id"]] = n["data"].get("label") or n["type"]
    for g in graph.get("subgraphs", []):
        names.update(unpack(g))
    return names


def features(x, w):
    x = F.conv2d(x.flatten(0, 1), w["0.weight"], w["0.bias"], 2, 1)
    return F.adaptive_avg_pool2d(F.relu(x), 1).flatten(1)


def sequence(x, weights, reset, prior, *, lstm=False, changed=False, maps=False):
    n, t = x.shape[:2]
    out = []
    chunks = 5 if lstm else 4
    for j in range(t):
        if j % chunks == 0:
            h, c = prior[:, j].chunk(2, -1) if lstm or not maps else (prior[:, j], None)
        elif (j % chunks) % (3 if lstm else 2) == 0:
            h, c = h.detach(), c.detach() if c is not None else None
        mask = reset[:, j]
        a = x[:, j]
        prev = (h.masked_fill(mask, -0.25 if lstm and not maps else 0.0),)
        if c is not None:
            prev = (*prev, c.masked_fill(mask, 0.125 if lstm and not maps else 0.0))

        def project(v, level, side):
            keys = weights
            key = f"cells.{level}."
            return F.linear(v, keys[key + "weight_" + side], keys[key + "bias_" + side])

        if lstm:
            i, f, g, o = (project(a, 0, "ih") + project(prev[0], 0, "hh")).chunk(4, -1)
            c = f.sigmoid() * prev[1] + i.sigmoid() * g.tanh()
            h = o.sigmoid() * c.tanh()
        else:
            states = []
            for level, hidden in enumerate(prev):
                ir, iz, inn = project(a, level, "ih").chunk(3, -1)
                hr, hz, hn = project(hidden, level, "hh").chunk(3, -1)
                z = ((ir if changed else iz) + hz).sigmoid()
                candidate = (inn + (ir + hr).sigmoid() * hn).tanh()
                a = candidate + z * (hidden - candidate)
                states.append(a)
            h, c = (states[0], None) if maps else states
        out.append(torch.cat((h, c), -1) if c is not None else h)
    result = torch.stack(out, 1)
    return (result[..., :12] if lstm else result[..., -8:]), result


def advantage(d):
    nxt = d["next"]
    value = d["state_value"]
    gae = torch.zeros_like(value)
    rem = 0.0
    for t in reversed(range(value.size(1))):
        delta = (
            nxt["reward"][:, t]
            + 0.99 * (~nxt["terminated"][:, t]) * nxt["state_value"][:, t]
            - value[:, t]
        )
        rem = delta + 0.99 * 0.95 * (~nxt["done"][:, t]) * rem
        gae[:, t] = rem
    return (gae - gae.mean()) / gae.std(correction=0).clamp_min(1e-6), gae + value


def map_input(modules, data, case):
    n, t = data.batch_size
    left = 4 if case == "AChanged" else 0
    right = 28 if case == "BChanged" else 32
    pixels = data["pixels"].float() / 255.0

    def conv(x, key, stride):
        w = modules[key]
        (kernel,) = [v for v in w.values() if v.ndim == 4]
        (bias,) = [v for v in w.values() if v.ndim == 1]
        return F.conv2d(x.flatten(0, 1), kernel, bias, stride).unflatten(0, (n, t))

    crop1 = pixels[..., left : left + 32]
    crop2 = pixels[..., right : right + 32]
    a = conv(crop1, "ModelA", 4).relu()
    b = conv(crop2, "ModelB" if "ModelB" in modules else "ModelA", 4).relu()
    assert not torch.equal(a, b)
    pred = conv(a, "Predictor", 1)
    target = b.detach()
    x, y = (b, a) if case == "Swapped" else (a, b)
    first = x + 2 * y
    second = 3 * x - y
    inputs = [
        features(f, modules[k]).reshape(n, t, -1)
        for f, k in ((first, "TailA"), (second, "TailB"))
    ]
    goal = data["goal"]
    z = torch.cat(
        [
            *inputs,
            data["observation"],
            goal * (0 if case in ("GoalChanged", "ZeroGoal") else 1),
        ],
        -1,
    )
    return (
        z,
        F.mse_loss(pred, target),
        {
            ("CropA", "out"): crop1,
            ("CropB", "out"): crop2,
            ("EncodeA", "out"): a,
            ("EncodeB", "out"): b,
            ("Mix", "out"): first,
            ("Mix", "second"): second,
            ("Predict", "out"): pred,
            ("Stop", "out"): target,
            ("Features", "out"): z,
        },
    )


def check(root, origin, case):
    folder = root / case
    report = read(folder / "report.json")
    step = report["history"][0]["steps"][0]
    assert report["status"] == "completed"
    assert report["hardware"]["cudnn_conv_fp32"] == "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    canvas = report["canvas"]
    compare_only = canvas.get("intent") == "compare"
    assert report["hardware"]["gradient_devices"] == ([] if compare_only else ["cuda:0"])
    graph = read(root / (origin + ".json"))
    names = unpack(graph)

    def label(owner):
        return names[owner.split("/")[-1]]

    init = load(root / origin, "initial.pt")
    raw = load(root / origin, "batch.pt")
    from tensordict import TensorDict

    data = TensorDict(raw["data"], raw["shape"], device="cuda:0")
    n, t = data.batch_size
    # The wire destination can change the serialized state order. Read the
    # saved per-instance slices and compare every element in reference order.
    slots = raw["spec"]["state"]
    if slots:
        widths = {
            ("RLGRU", "h"): 8 if "ModelA" in names.values() else 16,
            ("RLLSTM", "h"): 12,
            ("RLLSTM", "c"): 12,
        }
        spans = {
            (label(owner), key): list(range(start, end))
            for owner, key, start, end in slots
        }
        assert len(spans) == len(slots)
        assert all(len(v) == widths[k] for k, v in spans.items())
        order = [index for k in widths for index in spans.get(k, [])]
        for field in ("memory", "memory_out"):
            assert sorted(order) == list(range(data[field].shape[-1]))
            data[field] = data[field][..., order]
    probe = None if compare_only else load(folder, "grad-1*.pt")
    if case == "SelectA":
        rates = {"ModelA": 0.001}
    elif case.endswith("-only"):
        rates = {"RL" + origin.split("_")[-1]: 0.001}
    elif case == "R2_Rates":
        rates = {"CNN": 0.0001, "RLGRU": 0.0002, "Actor": 0.0003, "RLLSTM": 0.0004}
    else:
        rates = {
            label(k): 0.001
            for k in init["modules"]
            if case != "Frozen" or label(k) != "RLGRU"
        }
    modules = {}
    params = {}
    for key, state in init["modules"].items():
        name = label(key)
        modules[name] = {}
        for q, v in state.items():
            uid = key + "." + q
            x = v.cuda().requires_grad_(not compare_only and name in rates)
            if probe is not None:
                assert probe[uid]["selected"] == (name in rates)
                assert probe[uid]["frozen"] == (case == "Frozen" and name == "RLGRU")
            modules[name][q] = x
            params[uid] = x
    errors = {}

    def eq(key, x, y):
        if x is None or y is None:
            assert x is y, (case, key, x is None, y is None)
            return
        x, y = (torch.as_tensor(a).detach().cpu() for a in (x, y))
        assert x.shape == y.shape, (key, x.shape, y.shape)
        diff = (x.double() - y.double()).abs()
        largest = diff.max().item()
        errors[key] = [largest, diff.argmax().item()]
        assert largest <= 1e-5, (case, key, largest, diff.argmax().item())

    maps = "ModelA" in modules
    changed = case in (
        "GateChanged",
        "AChanged",
        "BChanged",
        "GoalChanged",
        "ZeroGoal",
        "Swapped",
    )
    trace = read(folder / "execution.json")["trace"]

    def observe(op, port, tensor):
        row = next(
            r
            for r in trace
            if r["phase"] == "learn"
            and r["port"] == port
            and r["node"].split("/")[-1] in names
            and label(r["node"]) == op
        )
        assert list(tensor.shape) == row["shape"]
        assert str(tensor.device) == row["device"] and str(tensor.dtype) == row["dtype"]
        eq(op + "." + port, tensor.flatten()[: len(row["values"])], row["values"])
        eq(op + "." + port + ".mean", tensor.mean(), row["mean"])

    if maps:
        if origin in {"R2_Goal", "R2_MLP"}:
            with Path("examples/round2/goal_probe.csv").open() as f:
                source = list(csv.DictReader(f))
            for k in range(t):
                entry = source[int(data["step_id"][0, k, 0])]
                eq(
                    "source.time_s." + str(k),
                    data["time_s"][0, k, 0],
                    float(entry["time_s"]),
                )
                eq(
                    "source.goal." + str(k),
                    data["goal"][0, k, 0],
                    float(entry["target_x_m"]),
                )
        x, local, observed = map_input(modules, data, case)
        for (op, port), tensor in observed.items():
            observe(op, port, tensor)
        err = (data["next", "observation"][..., :1] - data["goal"]).square()
        weight = 0.75 if case == "RewardChanged" else 0.2
        reward = data["env_reward"] - weight * err
        if case != "RewardChanged":
            eq("score", reward, data["next", "reward"])
        data["next", "reward"] = reward
    else:
        x = features(data["pixels"].float() / 255.0, modules["CNN"]).reshape(n, t, -1)
    if case == "Cut":
        x = x.detach()
    ys = []
    states = []
    if "RLGRU" in modules:
        y, h = sequence(
            x if maps or "RLLSTM" not in modules else data["observation"],
            modules["RLGRU"],
            data["is_init"],
            data["memory"][..., : 8 if maps else 16],
            changed=case == "GateChanged",
            maps=maps,
        )
        ys.append(y)
        states.append(h)
    if "RLLSTM" in modules:
        y, h = sequence(
            x,
            modules["RLLSTM"],
            data["is_init"],
            data["memory"][..., -24:],
            lstm=True,
            maps=maps,
        )
        ys.append(y)
        states.append(h)
    trunk = (
        torch.cat(ys, -1)
        if ys
        else F.linear(
            x, modules["Dense"]["0.weight"], modules["Dense"]["0.bias"]
        ).tanh()
    )
    if states and not changed:
        eq("h/c", torch.cat(states, -1), data["memory_out"])
    value = F.linear(trunk, **modules["Critic"])
    raw_actor = F.linear(trunk, **modules["Actor"])
    observe("Actor", "out", raw_actor)
    observe("Critic", "out", value)
    loc, s = raw_actor.chunk(2, -1)
    dist = TanhNormal(loc, F.softplus(s) + 1e-4, low=-3.0, high=3.0, event_dims=1)
    logp = dist.log_prob(data["action"])
    if not changed:
        eq("value", value, data["state_value"])
        eq("old_logp", logp, data["action_log_prob"])
    ratio = (logp - data["action_log_prob"]).exp().unsqueeze(-1)
    adv, target = advantage(data)
    torch.cuda.set_rng_state(init["cuda"])
    entropy = dist.log_prob(dist.rsample((1,))).mean()
    terms = dict(
        policy=-torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean(),
        value=F.smooth_l1_loss(value, target),
        entropy=entropy,
    )
    total = terms["policy"] + 0.5 * terms["value"] + 0.01 * entropy
    if maps:
        terms["out"] = local
        total = total + 0.15 * local
    eq("loss", total, step["loss"])
    for port, number in step["terms"].items():
        eq(port, terms[port.split(".")[-1]], number)
    if compare_only:
        # Current fixed-policy comparisons are forward-only. Recompute the
        # intervention on the exact source batch and require zero writes.
        assert changed or case in ("ARestored", "BRestored", "GoalRestored", "Original")
        assert canvas["offline"] and canvas["version"] == canvas["environment_steps"] == 0
        assert canvas["identity"] == read(root / origin / "report.json")["canvas"]["identity"]
        assert step["order"] == ["forward"] and step["real_steps"] == 0
        assert step["norm"] is step["clip"] is None and not step["paths"] and not step["delta"]
        assert not report["checkpoint"] and not list(folder.glob("*.pt"))
        gap = (logp - data["action_log_prob"]).expm1().abs().max().item()
        eq("ratio_error", gap, step["ratio_error"])
        # The original targets.csv is zero throughout this short batch.
        assert gap > 1e-7 if changed and case != "GoalChanged" else gap < 1e-5
        return dict(
            peak=max(errors.values()), parameter_count=len(params), max_abs_and_flat_index=errors,
            details=dict(intent="compare", loss=step["loss"], terms=step["terms"], real_steps=0),
            change_from_baseline=dict(max_ratio_error=gap),
        )
    chosen = [(k, x) for k, x in params.items() if x.requires_grad]
    selected = [x for _, x in chosen]
    for port in step["terms"]:
        term = terms[port.split(".")[-1]]
        grads = (
            torch.autograd.grad(term, selected, allow_unused=True, retain_graph=True)
            if term.requires_grad
            else [None] * len(selected)
        )
        for (name, _), grad in zip(chosen, grads):
            eq(name + "." + port, grad, probe[name]["paths"][port])
    opt = torch.optim.Adam(
        [dict(params=list(modules[k].values()), lr=v) for k, v in rates.items()]
    )
    total.backward()
    for key, x in params.items():
        eq(key + ".raw", x.grad, probe[key]["raw"])
    torch.nn.utils.clip_grad_norm_(selected, 0.25)
    for key, x in params.items():
        eq(key + ".clip", x.grad, probe[key]["clipped"])
    opt.step()
    for key, x in params.items():
        eq(key + ".delta", x.cpu() - probe[key]["before"], probe[key]["delta"])
    if (folder / "latest.pt").exists():
        latest = load(folder, "latest.pt")
        by_key = next(iter(latest["optim"].values()))
        assert len(by_key["state"]) == len(opt.state)
        signature = latest["schedule"][0][2]
        groups = by_key["param_groups"]
        schedules = [signature] if len(groups) == 1 else [pair[1] for pair in signature]
        owners = set()
        for g, named in zip(groups, schedules, strict=True):
            for idx, (key, q) in zip(g["params"], named, strict=True):
                uid = key + "." + q
                assert uid not in owners and g["lr"] == rates[label(key)]
                owners.add(uid)
                expected = opt.state.get(params[uid])
                actual = by_key["state"].get(idx)
                if expected is None:
                    assert actual is None
                else:
                    assert expected.keys() == actual.keys()
                    for field, tensor in expected.items():
                        eq(uid + "." + field, tensor, actual[field])
        assert owners == set(k for k, _ in chosen)
        for owner, state in latest["modules"].items():
            for q, v in state.items():
                eq(owner + "." + q + ".value", modules[label(owner)][q], v)
    details = dict(
        resets=data["is_init"].squeeze(-1).nonzero().tolist(),
        loss=step["loss"],
        trace_mean={
            label(r["node"]) + "." + r["port"]: r["mean"]
            for r in trace
            if r.get("phase") == "learn"
            and "mean" in r
            and r["op"]
            in (
                "RLGRU",
                "RLLSTM",
                "RLLayer",
                "RLCall",
                "RLFunction",
                "RLMath",
                "RLJoin",
            )
        },
        terms={key.rsplit(".", 1)[1]: v for key, v in step["terms"].items()},
        paths={
            key.rsplit(".", 1)[1]: {label(k): v for k, v in path.items()}
            for key, path in step["paths"].items()
        },
        delta={label(k): v for k, v in step["delta"].items()},
        status={label(k): v for k, v in step["status"].items()},
        learning_rates=step["learning_rates"],
    )
    return dict(
        peak=max(errors.values(), default=[0.0, 0]),
        parameter_count=len(params),
        details=details,
        max_abs_and_flat_index=errors,
    )


def compare(path, origin, case):
    """Require identical parameter initialization and measure a one-variable intervention."""
    old, new = [load(path / name, "grad-1*.pt") for name in (origin, case)]
    names = unpack(read(path / (origin + ".json")))

    def flat(x):
        return {k.split("/")[-1]: v for k, v in x.items()}

    old, new = flat(old), flat(new)
    assert old.keys() == new.keys()
    peak = {}
    for k, a in old.items():
        key = names[k.split(".")[0]]
        b = new[k]
        assert torch.equal(a["before"], b["before"])
        row = peak.setdefault(key, {})
        for field in ("raw", "clipped", "delta"):
            x, y = a[field], b[field]
            if (x is None) != (y is None):
                row[field] = None
            elif field not in row or row[field] is not None:
                diff = 0.0 if x is None else (x - y).abs().max().item()
                row[field] = max(diff, row.get(field, 0.0))
    restored = case.endswith(("Restored", "-all")) or case in (
        "Thawed",
        "Rejoined",
        "R2_SingleRate",
        "Original",
        "ResetGoal",
        "GoalChanged",
    )
    if restored:
        assert all(
            d is not None and d < 1e-5 for row in peak.values() for d in row.values()
        )
    if case == "Cut":
        assert peak["CNN"]["raw"] is None
        assert all(row["raw"] < 1e-5 for name, row in peak.items() if name != "CNN")
    if case in (
        "GateChanged",
        "AChanged",
        "BChanged",
        "RewardChanged",
        "Swapped",
        "ZeroGoal",
    ):
        assert peak["Actor"]["raw"] > 1e-7
    return peak


def nested_instances(path):
    checks = {}
    for case, active in (("R2_Instances", "Active"), ("R2_Rerouted", "Dormant")):
        exported = read(path / (case + ".json"))
        named = {
            n["data"].get("label"): n["id"]
            for n in exported["nodes"]
            if n["type"].startswith("subgraph:")
        }
        assert set(named) == {"Active", "Dormant"}
        run = read(path / case / "report.json")
        paths = [k for k in run["history"][0]["steps"][0]["delta"] if "/" in k]
        assert len(paths) == 1 and paths[0].split("/")[0] == named[active]
        checks[case] = check(path, case, case)
        checks[case]["active_path"] = paths[0]
        print(case, checks[case]["peak"], paths[0])
    changed = compare(path, "R2_Instances", "R2_Rerouted")
    assert all(
        d is not None and d < 1e-5 for row in changed.values() for d in row.values()
    )
    checks["R2_Rerouted"]["change_from_baseline"] = changed
    return checks


def audit(path):
    if (path / "R2_Instances.json").exists():
        return nested_instances(path)
    checks = {}
    for group, cases in (
        {
            "R2_GRU": [
                "R2_GRU",
                "R2_GRU-only",
                "R2_GRU-all",
                "Frozen",
                "Thawed",
                "Cut",
                "Rejoined",
            ],
            "R2_LSTM": ["R2_LSTM", "R2_LSTM-only", "R2_LSTM-all"],
            "R2_Fusion": ["R2_Fusion", "R2_Rates", "R2_SingleRate"],
            "R2_Cell": ["R2_Cell", "GateChanged", "GateRestored"],
        }
        if (path / "R2_GRU.json").exists()
        else {
            "R2_Maps": [
                "R2_Maps",
                "AChanged",
                "ARestored",
                "BChanged",
                "BRestored",
                "GoalChanged",
                "GoalRestored",
                "Swapped",
                "Original",
                "RewardChanged",
                "RewardRestored",
                "SelectA",
            ],
            "R2_Shared": ["R2_Shared"],
            "R2_Goal": ["R2_Goal", "ZeroGoal", "ResetGoal"],
            "R2_MLP": ["R2_MLP"],
        }
    ).items():
        for case in cases:
            checks[case] = check(path, group, case)
            if case != group and "change_from_baseline" not in checks[case]:
                checks[case]["change_from_baseline"] = compare(path, group, case)
            print(case, checks[case]["peak"], flush=True)
    if "R2_Cell" in checks:
        checks["R2_Cell"]["expanded_vs_native"] = compare(path, "R2_Fusion", "R2_Cell")
        assert all(
            d < 1e-5
            for row in checks["R2_Cell"]["expanded_vs_native"].values()
            for d in row.values()
        )
    return checks


if __name__ == "__main__":
    source = Path(sys.argv[1])
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else source / "comparison.json"
    output.write_text(json.dumps(audit(source), indent=2))
