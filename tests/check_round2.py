"""Independent numerical checks on exported, flat Round 2 projects. No trainer imports."""

import json
import os
from pathlib import Path
import statistics
from collections import Counter
import time
import hashlib

import torch
import torch.nn.functional as F

import check_canvas as ref
from check_execution import ROUND2

E = ref.E = ROUND2 / "algorithms"
OUTPUT = Path(os.environ.get("FLOWRL_CHECK_OUTPUT", "runs/check-round2"))
R = ref.R = E / "runs"
load = ref.load


def snapshot(case, key="latest"):
    return load(R / case / (key + ".pt"))


def same(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def recovery(name):
    train = snapshot(name + "-train")
    initial = snapshot(name + "-resume", "initial")
    for key in ("modules", "optim", "replay", "version", "update"):
        same(train[key], initial[key])
    for case in ["base", "back"]:
        other = snapshot(name + "-" + case)
        for key in ["modules", "optim", "version", "replay"]:
            same(train[key], other[key])
    return {
        "version": train["version"],
        "restored": initial["version"],
        "fixed_max_error": 0,
        "eval": ref.report(name + "-eval")["evaluation"],
    }


def replay():
    prev = None
    rows = []
    for case in ("train", "resume", "wrap"):
        base = "P4_SAC-" + case
        if prev:
            same(prev, snapshot(base, "initial")["replay"])
        new = snapshot(base)["replay"]
        real = snapshot(base, "batch")["data"]
        if case == "train":
            cursor = 0
        else:
            cursor = int(prev["writer"]["_cursor"])
        slots = new["slots"]
        for field in ("action", "observation"):
            if prev is None:
                expected = real[field].flatten(0, 1)
            else:
                expected = slots[field].new_empty(slots[field].shape)
                expected[: prev["size"]] = prev["slots"][field]
                expected[(cursor + torch.arange(16)) % 24] = real[field].flatten(0, 1)
            same(slots[field], expected)
        assert int(new["writer"]["_cursor"]) == (cursor + 16) % 24
        rows.append([new["size"], int(new["writer"]["_cursor"])])
        prev = new
    return rows


def world():
    name = "P4_World"
    data = snapshot(name + "-eval", "evaluation_batch")
    model = snapshot(name + "-train")["modules"][ref.names(name)["Dynamics"]]
    x, a, y = data["observation"], data["action"], data["next"]
    starts = x.size(1) - 4
    ok = data["valid_next"].squeeze(-1).unfold(1, 5, 1).all(-1)
    ok &= ~y["done"].squeeze(-1).unfold(1, 5, 1)[..., :4].any(-1)
    assert ok.any()
    pred = x[:, :starts]
    results = {}
    for j in range(5):
        pred = F.linear(torch.cat([pred, a[:, j : j + starts]], -1), **model)
        if j in (0, 2, 4):
            truth = y["observation"][:, j : j + starts]
            error = (pred - truth)[ok].square()
            hold = (x[:, :starts] - truth)[ok].square()
            assert torch.isfinite(error).all() and torch.isfinite(hold).all()
            results[j + 1] = dict(
                mse=error.mean().item(), count=len(error),
                hold_mse=hold.mean().item(), beats_hold=bool(error.mean() < hold.mean()),
                wins=int((error.mean(-1) < hold.mean(-1)).sum()),
                mse_by_feature=error.mean(0).tolist(),
                hold_by_feature=hold.mean(0).tolist(),
            )
    return results


def discrete(directory=R / "P0-train", ids=None):
    """Separate categorical PPO derivation, two writes and all Adam moments."""
    ids = ids or ref.names("P0")
    initial = load(directory / "initial.pt")
    batch = load(directory / "batch.pt")["data"]
    final = load(directory / "latest.pt")
    report = json.loads((directory / "report.json").read_text())
    ps = {
        k + "." + name: w.detach().clone().requires_grad_()
        for k, d in initial["modules"].items()
        for name, w in d.items()
    }

    def project(label, x, sub=""):
        key = ids[label] + "." + sub
        return F.linear(x, ps[key + "weight"], ps[key + "bias"])

    x = batch["observation"]
    nxt = batch["next"]
    old = batch["state_value"]
    delta = nxt["reward"] + 0.99 * (~nxt["terminated"]) * nxt["state_value"] - old
    adv = delta.clone()
    for j in range(x.size(1) - 2, -1, -1):
        adv[:, j] += 0.99 * 0.95 * (~nxt["done"][:, j]) * adv[:, j + 1]
    target = old + adv
    adv = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-6)
    opt = torch.optim.Adam(ps.values(), lr=0.001)
    errors = {}
    for j in (1, 2):
        measured = load(next(directory.glob(f"grad-{j}-*.pt")))
        z = project("Shared", x, "0.").tanh()
        law = torch.distributions.Categorical(logits=project("Actor", z))
        lp = law.log_prob(batch["action"])
        if j == 1:
            ref.check(lp, batch["action_log_prob"])
        ratio = (lp - batch["action_log_prob"]).exp().unsqueeze(-1)
        policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        value = F.smooth_l1_loss(project("Critic", z), target)
        loss = policy + 0.5 * value - 0.01 * law.entropy().mean()
        opt.zero_grad()
        loss.backward()
        errors[j] = {
            "loss": abs(loss.item() - report["history"][0]["steps"][j - 1]["loss"])
        }
        assert errors[j]["loss"] < 1e-5
        for key, p in ps.items():
            errors[j][key + ".raw"] = ref.check(p.grad, measured[key]["raw"])
        torch.nn.utils.clip_grad_norm_(ps.values(), 1.0)
        opt.step()
        for key, p in ps.items():
            errors[j][key + ".clip"] = ref.check(p.grad, measured[key]["clipped"])
            errors[j][key + ".change"] = ref.check(
                p - measured[key]["before"], measured[key]["delta"]
            )
            if j == 2:
                errors[j][key + ".end"] = ref.check(
                    p, final["modules"][key.split(".")[0]][key.split(".", 1)[1]]
                )
    state = final["optim"][ids["RLOptimize"]]["state"]
    for i, (key, p) in enumerate(ps.items()):
        for field, value in opt.state[p].items():
            errors[2][key + "." + field] = ref.check(value, state[i][field])
    return errors


def paired():
    import gymnasium as gym
    import numpy as np

    rows = []
    means = []
    ids = ref.names("P0")
    for seed in (7, 17, 27):
        name = "P0-seed" + str(seed)
        assert ref.report(name)["config"]["seed"] == seed
        files = [R / name / (f + ".pt") for f in ("latest", "initial")]

        def digest():
            return [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]

        before = digest()
        rng = torch.get_rng_state().clone()
        models = {
            stage: torch.load(file, map_location="cpu", weights_only=True)["modules"]
            for file, stage in zip(files, ["after", "before"])
        }

        def choose(z, stage):
            m = models[stage]
            hidden = F.linear(
                torch.from_numpy(z), **{k[2:]: v for k, v in m[ids["Shared"]].items()}
            ).tanh()
            return int(F.linear(hidden, **m[ids["Actor"]]).argmax())

        env = gym.make("CartPole-v1")
        differences = []
        try:
            for start in range(91000, 91010):
                results = {}
                for stage in ("left", "right", "random", "before", "after"):
                    rng_action = np.random.default_rng(start + 600)
                    z, _ = env.reset(seed=start)
                    begin = time.perf_counter()
                    actions = Counter()
                    total = 0.0
                    for t in range(500):
                        a = (
                            choose(z, stage)
                            if stage in models
                            else (
                                int(rng_action.integers(2))
                                if stage == "random"
                                else int(stage == "right")
                            )
                        )
                        actions[a] += 1
                        z, reward, done, timeout, _ = env.step(a)
                        total += reward
                        if done or timeout:
                            break
                    assert done or timeout
                    rows.append(
                        dict(
                            seed=seed,
                            opening=start,
                            policy=stage,
                            actions=dict(actions),
                            steps=t + 1,
                            episode_return=total,
                            seconds=time.perf_counter() - begin,
                            reason="pole/cart limit" if done else "time limit",
                        )
                    )
                    results[stage] = total
                differences.append(results["after"] - results["before"])
        finally:
            env.close()
        same(rng, torch.get_rng_state())
        assert before == digest()
        means.append(statistics.mean(differences))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "pairs.json").write_text(json.dumps(rows, indent=2))
    return dict(
        delta_per_seed=means,
        mean_delta=statistics.mean(means),
        median_seed_delta=statistics.median(means),
        improved_seeds=sum(d > 0 for d in means),
        training_seeds=len(means),
        sd_across_seeds=statistics.stdev(means),
        means={
            stage: statistics.mean(
                r["episode_return"] for r in rows if r["policy"] == stage
            )
            for stage in results
        },
    )


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out = {}
    details = {}
    for name, variant in [
        ("P0", None),
        ("P4_World", "two"),
        ("P4_PPO", "clip"),
        ("P4_SAC", "tau"),
    ]:
        out[name] = recovery(name)
        if variant:
            for case in ("train", variant):
                out[name][case] = ref.audit(
                    name, name + "-" + case, details.setdefault(name + "-" + case, {})
                )
        else:
            out[name]["detach"] = ref.detach(historical=False)
            out[name]["categorical"] = discrete()
            cancel = ref.report("P0-cancel")["history"][0]["steps"][0]
            assert (
                cancel["norm"] == cancel["loss"] == 0 and len(cancel["components"]) == 2
            )
            assert len(set(c["source"] for c in cancel["components"])) == 1
            out[name]["signed"] = cancel["components"]
        print(name, "ok")
    (OUTPUT / "parameter-errors.json").write_text(json.dumps(details, indent=2) + "\n")
    out["heldout"] = world()
    out["slots"] = replay()
    out["screen"] = paired()
    (OUTPUT / "numeric.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )
    print(out["heldout"], out["slots"], out["screen"])
