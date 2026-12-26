"""Independent FP32 reference for GUI snapshots. Never creates a graph or calls an environment."""

import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

E = Path(__file__).resolve().parents[1] / "evidence/p0p4"
R = E / "runs"
device = "cuda:0"


def load(path):
    return torch.load(path, map_location=device, weights_only=True)


def report(name):
    return json.loads((R / name / "report.json").read_text())


def names(name):
    g = json.loads((E / "ui" / (name + ".json")).read_text())
    return {n["data"].get("label", n["type"]): n["id"] for n in g["nodes"]}


def check(a, b):
    err = float((a.detach() - b).abs().max())
    assert err < 1e-5, err
    return err


def detach(historical=True):
    ids = names("P0")
    cases = (
        "base",
        "cut",
        "frozen",
        "scale0.0",
        "scale0.5",
        "scale1.0",
        "zero",
        "omitted",
    )
    rows = {case: report("P0-" + case)["history"][0]["steps"][0] for case in cases}
    results = {
        case: load(sorted((R / ("P0-" + case)).glob("grad-*.pt"))[0]) for case in cases
    }
    for case in cases[1:6]:
        assert rows[case]["terms"] == rows["base"]["terms"]
        assert rows[case]["loss"] == rows["base"]["loss"]
    assert rows["zero"]["loss"] == rows["omitted"]["loss"]
    differences = {}
    for key, record in results["base"].items():
        group = key.split(".")[0]
        path_errors = {}
        for case in cases[1:]:
            other = results[case][key]
            check(record["before"], other["before"])
            for path, raw in record["paths"].items():
                label = path.split(".")[-1]
                if case == "omitted" and label == "value":
                    assert path not in other["paths"]
                    continue
                actual = other["paths"][path]
                if group == ids["Critic"] and case == "frozen":
                    assert other["frozen"] and not other["selected"]
                    assert actual is None and not torch.count_nonzero(other["delta"])
                    continue
                if group == ids["Shared"] and label == "value":
                    if case == "cut":
                        assert actual is None
                        continue
                    if case.startswith("scale"):
                        raw = raw * float(case[5:])
                if raw is None:
                    assert actual is None
                else:
                    path_errors[case + "." + label] = check(actual, raw)
        if group == ids["Critic"]:
            assert not torch.count_nonzero(results["zero"][key]["raw"])
            assert results["omitted"][key]["raw"] is None
        differences[key] = path_errors
    if not historical:
        return differences
    custom = E / "final" / "runs"
    for case in ("custom", "custom-reconnected"):
        r = json.loads((custom / case / "report.json").read_text())
        assert all(x["op"] != "RLClip" for x in r["canvas"]["plan"])
        row = r["history"][0]["steps"][0]
        assert list(row["terms"].values()) == [row["loss"]]
    return differences


def audit(name, case, details=None):
    folder = R / case
    main = R / (name + "-train")
    if case == "P3-resume":
        main = folder
    ck = load(main / "initial.pt")
    if case == "P3-resume":
        previous = load(R / "P3-train" / "latest.pt")
        assert previous["schedule"] == ck["schedule"]
        for key in ["modules", "optim", "version", "update"]:
            torch.testing.assert_close(previous[key], ck[key], rtol=0, atol=0)
    end = load(folder / "latest.pt")
    batch = load(main / "batch.pt")["data"]
    steps = report(case)["history"][0]["steps"]
    ids = names(name)
    errors = {}
    nets = {}
    optim = {}
    for label, idx in ids.items():
        if idx in ck["modules"]:
            w = ck["modules"][idx]["weight"]
            m = nn.Linear(w.shape[1], w.shape[0], device=device)
            m.load_state_dict(ck["modules"][idx])
            nets[label] = m

    def step(i, loss, *selected):
        row = steps[i]
        ref = load(next(folder.glob(f"grad-{ck['version'] + i + 1}-*.pt")))
        ps = {
            ids[label] + "." + k: p
            for label in selected
            for k, p in nets[label].named_parameters()
        }
        if selected not in optim:
            opt = torch.optim.Adam(ps.values(), lr=0.001)
            if case == "P3-resume":
                opt.load_state_dict(ck["optim"][row["id"]])
            optim[selected] = opt
        opt = optim[selected]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        actual = (
            details.setdefault("step" + str(i + 1), {}) if details is not None else {}
        )

        def compare(key, a, b):
            b = b.to(a.device)
            err = check(a, b)
            if details is not None:
                diff = (a.detach() - b).abs().flatten()
                j = int(diff.argmax())
                actual[key] = dict(
                    max_abs=err,
                    index=j,
                    expected=float(a.detach().flatten()[j]),
                    actual=float(b.flatten()[j]),
                    max_relative=float(
                        (diff / a.detach().abs().flatten().clamp_min(1e-6)).max()
                    ),
                )
            return err

        result = {"loss": abs(loss.item() - row["loss"])}
        assert result["loss"] < 1e-5, result
        for key, v in ps.items():
            result[key + ".raw"] = compare(key + ".raw", v.grad, ref[key]["raw"])
        nn.utils.clip_grad_norm_(ps.values(), 1.0)
        for key, v in ps.items():
            result[key + ".clip"] = compare(key + ".clip", v.grad, ref[key]["clipped"])
        opt.step()
        for key, v in ps.items():
            result[key + ".change"] = compare(
                key + ".change", v - ref[key]["before"], ref[key]["delta"]
            )
        assert row["order"] == ["zero_grad", "backward", "clip", "step"]
        if details is not None and not any(
            s["id"] == row["id"] for s in steps[i + 1 :]
        ):
            state = end["optim"][row["id"]]["state"]
            for j, (key, v) in enumerate(ps.items()):
                for field, value in opt.state[v].items():
                    result[key + "." + field] = compare(
                        key + "." + field, value, state[j][field]
                    )
        errors["step" + str(i + 1)] = result

    def sample(x, a=None):
        mu, raw = nets["Actor"](x).chunk(2, -1)
        scale = F.softplus(raw) + 1e-4
        law = Normal(mu, scale)
        z = law.rsample() if a is None else (a / 3).atanh()
        # Analytic change of variables through the scaled tanh.
        action = 3 * z.tanh()
        lp = law.log_prob(z) - (3 * (1 - z.tanh().square())).log()
        return action, lp.sum(-1, True)

    torch.cuda.set_rng_state(ck["cuda"].cpu())
    torch.set_rng_state(ck["rng"].cpu())
    x, a = batch["observation"], batch["action"]
    nxt = batch["next"]
    r = nxt["reward"]
    if name == "P4_PPO":
        adv = torch.zeros_like(r)
        diff = (
            r + 0.99 * (~nxt["terminated"]) * nxt["state_value"] - batch["state_value"]
        )
        prev = 0
        for j in reversed(range(r.shape[1])):
            prev = diff[:, j] + 0.99 * 0.95 * (~nxt["done"][:, j]) * prev
            adv[:, j] = prev
        target = adv + batch["state_value"]
        adv = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-6)
        clip = 0.0001 if case.endswith("-clip") else 0.2
        for i in range(2):
            _, lp = sample(x, a)
            ratio = (lp - batch["action_log_prob"].unsqueeze(-1)).exp()
            if details is not None:
                details["ratio" + str(i + 1)] = {
                    "min": ratio.min().item(),
                    "max": ratio.max().item(),
                    "crossings": int((ratio.sub(1).abs() > clip).sum()),
                }
            actor = -torch.minimum(
                ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv
            ).mean()
            value = 0.5 * F.smooth_l1_loss(nets["Critic"](x), target)
            entropy = -sample(x)[1].mean()
            loss = actor + value - 0.01 * entropy
            if "Aux" in ids:
                if i == 0:
                    check(ratio, torch.ones_like(ratio))
                if case.endswith("-clip") and i == 1:
                    assert (ratio.sub(1).abs() > clip).any()
                loss = loss + 0.03 * F.mse_loss(nets["Critic"](x), r)
            step(i, loss, "Actor", "Critic")
    elif name == "P4_SAC":
        assert not any(
            n["op"] in ("RLGAE", "RLClip") for n in report(case)["canvas"]["plan"]
        )
        indices = torch.randint(x.size(1), (8,), device=device)
        x, a, y = x[0, indices], a[0, indices], nxt["observation"][0, indices]
        with torch.no_grad():
            other, lp = sample(y)
            ya = torch.cat([y, other], -1)
            q = torch.minimum(nets["Slow1"](ya), nets["Slow2"](ya))
            target = r[0, indices] + 0.99 * (~nxt["terminated"][0, indices]) * (
                q - 0.2 * lp
            )
        xa = torch.cat([x, a], -1)
        loss = sum(F.mse_loss(nets[k](xa), target) for k in ("Q1", "Q2"))
        step(0, loss, "Q1", "Q2")
        action, lp = sample(x)
        xa = torch.cat([x, action], -1)
        step(
            1,
            (0.2 * lp - torch.minimum(nets["Q1"](xa), nets["Q2"](xa))).mean(),
            "Actor",
        )
        tau = 0.1 if case.endswith("-tau") else 0.005
        for j in ["1", "2"]:
            for t, p in zip(
                nets["Slow" + j].parameters(), nets["Q" + j].parameters(), strict=True
            ):
                with torch.no_grad():
                    t.copy_((1 - tau) * t + tau * p)
    else:
        xa = torch.cat([x, a], -1)
        n = 2 if case.endswith("-two") else 5
        for i in range(n):
            pred = nets["Dynamics"](xa)
            step(i, F.mse_loss(pred, nxt["observation"]), "Dynamics")
            assert steps[i]["delta"][ids["Actor"]] == 0
        nets["Dynamics"].requires_grad_(False)
        states = []
        z = x
        for _ in range(3):
            action = 3 * nets["Actor"](z)[..., :1].tanh()
            z = nets["Dynamics"](torch.cat([z, action], -1))
            states.append(z)
        step(n, torch.stack(states, -2).square().mean(), "Actor")
        assert steps[n]["action_grad"] > 0 and steps[n]["delta"][ids["Dynamics"]] == 0
        assert all(
            row["real_steps"]
            == (
                0 if report(case)["canvas"].get("offline", case.endswith("-two")) else 8
            )
            for row in steps
        )
        with torch.no_grad():
            # Evaluate one- and three-step prediction against the same held batch
            # of real observations. Do not cross episode boundaries.
            errors["prediction"] = {}
            for horizon in (1, 3):
                z = x[:, : x.size(1) + 1 - horizon]
                mask = torch.ones_like(z[..., 0], dtype=torch.bool)
                for j in range(horizon):
                    act = a[:, j : j + z.size(1)]
                    if j:
                        mask &= ~nxt["done"][:, j - 1 : j - 1 + z.size(1), 0]
                    z = nets["Dynamics"](torch.cat([z, act], -1))
                errors["prediction"][str(horizon)] = dict(
                    mse=F.mse_loss(
                        z[mask], nxt["observation"][:, horizon - 1 :][mask]
                    ).item(),
                    valid=int(mask.sum()),
                )
    errors["updated"] = {
        label + "." + key: check(value, end["modules"][ids[label]][key])
        for label, m in nets.items()
        for key, value in m.named_parameters()
    }
    return errors


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = {"P0": detach()}
    for name, extra in [
        ("P3", "two"),
        ("P4_World", None),
        ("P4_PPO", "clip"),
        ("P4_SAC", "tau"),
    ]:
        for variant in (
            ["train"]
            + ([extra] if extra else [])
            + (["resume"] if name == "P3" else [])
        ):
            case = name + "-" + variant
            out[case] = audit(name, case)
            print(
                case,
                max(
                    v
                    for key, vals in out[case].items()
                    if key != "prediction"
                    for v in vals.values()
                ),
                flush=True,
            )
    (args.output or E / "numeric.json").write_text(json.dumps(out, indent=2) + "\n")
