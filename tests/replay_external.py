"""CPU reference for the round 2 explicit window graph. Read-only on UI artifacts.

Only raw PyTorch, no FlowRL imports. Parameter identity comes from this run's plan.
A changed architecture or gradient boundary invalidates the reference until matched.
"""

import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


class Frozen:
    def __init__(self, path, checkpoint="initial.pt"):
        self.plan = json.loads((path / "plan.json").read_text())
        nodes = {n["id"]: n for n in self.plan}
        self.ids = {
            k: n["id"]
            for n in self.plan
            if (k := n["params"].get("kind", n["op"]))
            in ("RLNetwork", "RLGRU", "actor", "critic", "linear")
        }
        self.cut = (
            nodes[nodes[self.ids["critic"]]["inputs"]["x"].split(".")[0]]["op"]
            == "RLDetach"
        )
        self.mods = load(path / checkpoint)["modules"]
        self.params = {
            k + "." + n: t for k, m in self.mods.items() for n, t in m.items()
        }
        self.hidden = self.op("RLGRU")["params"]
        self.reset()

    def op(self, kind):
        (row,) = [n for n in self.plan if n["op"] == kind]
        return row

    def get(self, name):
        return self.mods[self.ids[name]]

    def encode(self, x):
        cw, cb, lw, lb = self.get("RLNetwork").values()
        return F.relu(
            F.linear(F.relu(F.conv2d(x, cw, cb, stride=6)).flatten(1), lw, lb)
        )

    def gru(self, x, h):
        wi, wh, bi, bh = self.get("RLGRU").values()
        ir, iz, ic = F.linear(x, wi, bi).chunk(3, -1)
        hr, hz, hc = F.linear(h, wh, bh).chunk(3, -1)
        candidate = (ic + (ir + hr).sigmoid() * hc).tanh()
        return candidate + (h - candidate) * (iz + hz).sigmoid()

    def head(self, name, x):
        return F.linear(x, **self.get(name))

    def reset(self):
        self.state = torch.zeros(1, self.hidden["hidden"])

    @torch.no_grad()
    def decide(self, rgb):
        from PIL import Image
        import numpy as np

        pixels = (
            Image.fromarray(rgb[30:406, 16:496])
            .resize((84, 84), Image.Resampling.BILINEAR)
            .convert("L")
        )
        z = self.encode(torch.tensor(np.array(pixels))[None, None].float() / 255)
        self.state = self.gru(z, self.state)
        probs = self.head("actor", self.state).softmax(-1)
        return int(probs.argmax()), probs.flatten().tolist()


def compare(t, ref):
    if ref is None or t is None:
        assert ref is None and t is None
        return None
    assert t.shape == ref.shape
    diff = (t.detach().double() - ref.double()).abs()
    return dict(
        max=diff.max().item(), index=int(diff.argmax()), norm=t.detach().norm().item()
    )


def replay(base, run):
    model = Frozen(base)
    cfg = json.loads((run / "report.json").read_text())
    plan = json.loads((run / "plan.json").read_text())
    by_id = {n["id"]: n for n in plan}
    cut = (
        by_id[by_id[model.ids["critic"]]["inputs"]["x"].split(".")[0]]["op"]
        == "RLDetach"
    )
    sample = load(base / "batch.pt")["data"]
    td = sample["next"]
    gae = model.op("RLGAE")["params"]
    clip = next(n["params"]["k"] for n in plan if n["params"].get("op") == "clip")
    summation = next(n for n in plan if n["op"] == "RLSum")
    settings = model.op("RLOptimize")["params"]
    params = model.params
    for t in params.values():
        t.requires_grad_()
    adam = torch.optim.Adam(params.values(), lr=settings["lr"])
    v = sample["state_value"][0]
    delta = (
        td["reward"][0]
        + gae["gamma"] * td["state_value"][0] * (~td["terminated"][0])
        - v
    )
    adv = delta.clone()
    for t in range(len(delta) - 2, -1, -1):
        adv[t] += gae["gamma"] * gae["lam"] * (~td["done"][0, t]) * adv[t + 1]
    target = adv + v
    norm = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-6)
    a = sample["action"][0]
    out = dict(base=base.name, run=run.name, cut=cut, ids=model.ids, steps=[])
    for step, truth in enumerate(cfg["history"][0]["steps"], 1):
        trace = load(next(run.glob(f"grad-{step}-*.pt")))
        adam.zero_grad(set_to_none=True)
        before = {k: x.detach().clone() for k, x in params.items()}
        z = model.encode(sample["pixels"][0])
        h = sample["memory"][0, 0]
        states = []
        for j, x in enumerate(z):
            if sample["is_init"][0, j]:
                h = torch.zeros_like(h)
            if j % model.hidden["bptt"] == 0:
                h = h.detach()
            h = model.gru(x, h)
            states.append(h)
        states = torch.stack(states)
        logits = model.head("actor", states)
        values = model.head("critic", states.detach() if cut else states)
        logs = logits.log_softmax(-1)
        logp = logs.gather(1, a[:, None])
        ratio = (logp - sample["action_log_prob"][0, :, None]).exp()
        pi = torch.minimum(ratio * norm, ratio.clamp(1 - clip, 1 + clip) * norm).mean()
        entropy = -(logs.exp() * logs).sum(-1).mean()
        prediction = model.head("linear", torch.cat((z, a[:, None].float()), -1))
        future = model.encode(td["pixels"][0])
        terms = dict(
            a=pi,
            b=F.smooth_l1_loss(values, target),
            c=entropy,
            d=F.mse_loss(prediction, future.detach()),
        )
        assert torch.autograd.grad(
            terms["d"], future, retain_graph=True, allow_unused=True
        ) == (None,)
        loss = sum(terms[k] * v for k, v in summation["params"].items())
        measured = {
            k: dict(before=compare(t, trace[k]["before"]), paths={})
            for k, t in params.items()
        }
        for which, value in terms.items():
            grads = torch.autograd.grad(
                value, list(params.values()), allow_unused=True, retain_graph=True
            )
            for key, g in zip(params, grads, strict=True):
                measured[key]["paths"][which] = compare(
                    g, trace[key]["paths"][summation["inputs"][which]]
                )
        loss.backward()
        for k, t in params.items():
            measured[k]["raw"] = compare(t.grad, trace[k]["raw"])
        grad = torch.nn.utils.clip_grad_norm_(list(params.values()), settings["clip"])
        for k, t in params.items():
            measured[k]["clipped"] = compare(t.grad, trace[k]["clipped"])
        adam.step()
        for k, t in params.items():
            measured[k]["delta"] = compare(t.detach() - before[k], trace[k]["delta"])
        item = dict(
            loss=loss.item(),
            reported=truth["loss"],
            grad=grad.item(),
            terms={k: y.item() for k, y in terms.items()},
            parameters=measured,
        )
        if step == 1:
            item["collection"] = dict(
                memory=compare(states, sample["memory_out"][0]),
                logp=compare(logp[:, 0], sample["action_log_prob"][0]),
                value=compare(values, v),
            )
        out["steps"].append(item)
    final = load(run / "latest.pt")
    out["weights"] = {
        k + "." + name: compare(params[k + "." + name], t)
        for k, m in final["modules"].items()
        for name, t in m.items()
    }
    actual = next(iter(final["optim"].values()))["state"]
    out["moments"] = {
        k: {
            field: compare(value, actual[i][field])
            for field, value in adam.state_dict()["state"][i].items()
        }
        for i, k in enumerate(params)
    }

    def errors(item):
        if isinstance(item, list):
            for x in item:
                yield from errors(x)
        elif isinstance(item, dict):
            if "max" in item:
                yield item["max"]
            for v in item.values():
                yield from errors(v)

    out["worst"] = max(
        max(errors(out)), max(abs(s["loss"] - s["reported"]) for s in out["steps"])
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("runs", type=Path, nargs="*")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    records = [replay(args.base, p) for p in [args.base] + args.runs]
    args.out.write_text(json.dumps(records, indent=2))
    for item in records:
        print(
            item["run"],
            item["cut"],
            item["worst"],
            [(s["reported"], s["loss"]) for s in item["steps"]],
        )
    assert all(item["worst"] < 1e-5 for item in records)
