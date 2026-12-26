"""Bounded synthetic optimizer benchmark. No simulator, editor project or live action."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import torch
from tensordict import TensorDict
from torchrl.data import Categorical

from flowrl import Config
from flowrl.canvas import CanvasLearner, Graph
from test_canvas import simple


def benchmark(device, mode, dest, width=1024, steps=100):
    torch.manual_seed(70)
    cfg = Config(device=device)
    g, shared, _, total = simple()
    shared.params["width"] = width
    g = Graph(g.root, g.end, audit=mode, limit=1)
    x = torch.randn(1, 8, width, device=device)
    zeros = x.new_zeros(1, 8, 1)
    sim = SimpleNamespace(
        obs=x[:, 0],
        critic=x[:, 0],
        goal=zeros[:, 0],
        actor_dim=width,
        env=SimpleNamespace(action_spec=Categorical(2, device=device)),
        image=None,
        dt=0.02,
        source=SimpleNamespace(info={}),
        reward_fn=None,
    )
    learner = CanvasLearner(g, cfg, sim, dest)
    batch = TensorDict(
        dict(
            observation=x,
            critic_features=x,
            goal=zeros,
            is_init=zeros.bool(),
            action=zeros[..., 0].long(),
            action_log_prob=zeros[..., 0] - 0.69,
            state_value=zeros,
            next=dict(
                observation=x,
                reward=zeros + 0.02,
                terminated=zeros.bool(),
                done=zeros.bool(),
                state_value=zeros,
            ),
        ),
        [1, 8],
        device=device,
    )

    def update():
        return learner.optimize(g.steps[0], batch)

    g.audit = "off"
    for _ in range(5):
        update()
    g.audit = mode
    learner.invocation = 0
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    norms = []
    for _ in range(steps):
        norms.append(update()["norm"])
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    report = dict(
        seconds=perf_counter() - start,
        updates=steps,
        parameters=sum(p.numel() for p in learner.params),
        files=len(list(dest.iterdir())),
        bytes=learner.audit_bytes,
        dropped=learner.dropped,
        peak=torch.cuda.max_memory_allocated() if device.startswith("cuda") else None,
    )
    state = dict(
        params=[p.detach() for p in learner.params],
        grads=[p.grad for p in learner.params],
        rng=torch.get_rng_state(),
        norms=norms,
        optim=learner.optimizers["opt"].state_dict(),
    )
    if device.startswith("cuda"):
        state["cuda"] = torch.cuda.get_rng_state()
    assert report["files"] == int(mode == "full")
    return report, torch.utils._pytree.tree_map(
        lambda x: x.cpu() if torch.is_tensor(x) else x, state
    )


def compare(device, width=1024, steps=100):
    rows = {}
    for mode in ["off", "summary", "full"]:
        with tempfile.TemporaryDirectory() as d:
            rows[mode], state = benchmark(device, mode, Path(d), width, steps)
        if mode == "off":
            before = state
        else:
            torch.testing.assert_close(before, state, rtol=0, atol=0)
    return rows


if __name__ == "__main__":
    print(json.dumps(compare("cuda:0"), indent=2))
