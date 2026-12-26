"""Profile TorchRL process overhead without modifying production rollouts.

Run from the repository root with PYTHONPATH=. .venv/bin/python tests/bench_envs.py OUT.
One frozen FlowRL CUDA policy owns all decisions. Gym runs on the CPU in both modes.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs import GymEnv, ParallelEnv, SerialEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type

from flowrl import Config
from flowrl.models import Learner

SEED = 417
GPU = "cuda:0"


def make_pendulum():
    return GymEnv(
        "InvertedPendulum-v5",
        device="cpu",
        categorical_action_encoding=True,
        max_episode_steps=40,
    )


def fingerprint(model):
    h = hashlib.sha256()
    for weight in model.parameters():
        h.update(weight.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def summary(values):
    return dict(
        n=len(values),
        avg=float(np.mean(values)),
        p50=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


@torch.inference_mode(False)
def bench(cls, count):
    parallel = (
        {"mp_start_method": "spawn", "serial_for_single": False}
        if cls is ParallelEnv
        else {}
    )
    t = time.monotonic()
    with closing(cls(count, make_pendulum, device="cpu", **parallel)) as env:
        env.set_seed(SEED)
        state = env.reset()
        startup = time.monotonic() - t
        assert len(torch.unique(state["observation"], dim=0)) == count
        torch.manual_seed(7)
        policy = Learner(
            Config(device=GPU, num_envs=count, include_target=False, model="gru"),
            4,
            4,
            env.action_spec,
        )
        version = fingerprint(policy.actor)

        @torch.no_grad()
        def gather(steps=None, seconds=None):
            env.set_seed(SEED)
            td = env.reset()
            memory = torch.zeros((count, 64), device=GPU)
            init = torch.ones((count, 1), dtype=torch.bool, device=GPU)
            verify = []
            ticks = []
            torch.cuda.synchronize()
            t0 = time.monotonic()
            while len(ticks) < steps if steps else time.monotonic() - t0 < seconds:
                start = time.monotonic()
                features = td["observation"].to(device=GPU, dtype=torch.float32)
                data = TensorDict(
                    dict(
                        features=features,
                        memory=memory,
                        is_init=init,
                        critic_features=features,
                    ),
                    [count],
                )
                with set_exploration_type(ExplorationType.DETERMINISTIC):
                    policy.actor(data)
                policy.value(data)
                td["action"] = data["action"].cpu()
                transition, td = env.step_and_maybe_reset(td)
                nxt = transition["next"]
                init = nxt["done"].to(GPU)
                memory = data["memory_out"].masked_fill(init, 0)
                verify.append((data, nxt.clone(), td["observation"].clone()))
                ticks.append((time.monotonic() - start) * 1e3)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t0
            batch = torch.stack([row[0] for row in verify], dim=1)
            ends = torch.stack([row[1] for row in verify], dim=1)
            reset_obs = torch.stack([row[2] for row in verify], dim=1)
            done = ends["done"].squeeze(-1)
            assert torch.equal(ends["observation"][~done], reset_obs[~done])
            assert torch.equal(
                batch["is_init"][:, 1:, :].cpu(), ends["done"][:, :-1, :]
            )
            carry = batch["memory_out"][:, :-1, :].masked_fill(
                ends["done"][:, :-1, :].to(GPU), 0
            )
            assert torch.equal(batch["memory"][:, 1:, :], carry)
            assert fingerprint(policy.actor) == version
            ratio = policy.check_ratio(batch)
            assert ratio < 1e-5
            h = hashlib.sha256()
            for v in (
                batch["action"],
                batch["action_log_prob"],
                batch["memory_out"],
                reset_obs,
                ends["observation"],
                ends["reward"],
                ends["done"],
            ):
                h.update(v.cpu().numpy().tobytes())
            partial = done.any(0) & ~done.all(0)
            return dict(
                samples=count * len(ticks),
                elapsed_s=elapsed,
                fps=count * len(ticks) / elapsed,
                decision_ms=summary(ticks),
                episodes=int(done.sum()),
                partial_resets=int(partial.sum()),
                raw_reward=float(ends["reward"].sum()),
                ratio_max_abs_error=ratio,
                trace=h.hexdigest(),
            )

        warmup = gather(steps=12)
        rounds = {}
        for label, opts in (
            ("total_128", dict(steps=128 // count)),
            ("per_env_64", dict(steps=64)),
            ("wall_0.3", dict(seconds=0.3)),
        ):
            rows = [gather(**opts) for _ in range(3)]
            if label != "wall_0.3":
                assert len(set(row["trace"] for row in rows)) == 1
            rounds[label] = dict(fps=summary([row["fps"] for row in rows]), rows=rows)
        if count > 1:
            assert rounds["per_env_64"]["rows"][0]["partial_resets"] > 0
        t = time.monotonic()
    return dict(
        startup_s=startup,
        shutdown_s=time.monotonic() - t,
        warmup=warmup,
        rounds=rounds,
        policy=version,
        env_seed=SEED,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, runs={})
    for n in (1, 2, 4):
        runs = result["runs"][n] = {}
        for cls in (SerialEnv, ParallelEnv):
            run = runs[cls.__name__] = bench(cls, n)
            print(
                n,
                cls.__name__,
                run["startup_s"],
                {k: round(r["fps"]["p50"], 2) for k, r in run["rounds"].items()},
                flush=True,
            )
            args.out.write_text(json.dumps(result, indent=2) + "\n")
        for k in ("total_128", "per_env_64"):
            assert len({r["rounds"][k]["rows"][0]["trace"] for r in runs.values()}) == 1


if __name__ == "__main__":
    main()
