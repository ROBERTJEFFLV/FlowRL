"""Pure PyTorch BPTT through x[t+1] = x[t] + action[t]. No simulator or PPO."""
import argparse
import json

import torch

from flowrl.config import Config, example_csv
from flowrl.signals import TargetSource


def terminal_loss(actions, *, cut=False):
    """Cut only x1's gradient, retaining its numeric value for the second step."""
    a0, a1 = actions
    x1 = torch.zeros_like(a0) + a0
    x2 = (x1.detach() if cut else x1) + a1
    return x2.square()


@torch.no_grad()
def central_difference(fn, point, eps=1e-6):
    """Finite differences check the full, smooth forward function.

    Detach does not change this function's values. Matching a truncated
    derivative would require holding the state at the cut fixed.
    """
    result = torch.empty_like(point)
    for i in range(point.numel()):
        delta = torch.zeros_like(point)
        delta.view(-1)[i] = eps
        result.view(-1)[i] = (fn(point + delta) - fn(point - delta)) / (2 * eps)
    return result


def check_gradients():
    actions = torch.tensor([1., 2.], dtype=torch.float64, requires_grad=True)
    full = terminal_loss(actions)
    cut = terminal_loss(actions, cut=True)
    (grad,) = torch.autograd.grad(full, actions)
    (truncated,) = torch.autograd.grad(cut, actions)
    numerical = central_difference(terminal_loss, actions)
    torch.testing.assert_close(grad, numerical, rtol=0, atol=1e-8)
    torch.testing.assert_close(grad, actions.new_tensor([6., 6.]))
    torch.testing.assert_close(truncated, actions.new_tensor([0., 6.]))
    torch.testing.assert_close(full, cut)
    return {"loss": full.item(), "full": grad.tolist(), "cut_x1": truncated.tolist(),
            "central_difference": numerical.tolist(), "max_error": (grad - numerical).abs().max().item()}


def track(gain, goals):
    """One scalar feedback policy. Actions are displacements limited to 0.1 m."""
    x = goals.new_zeros(())
    positions = []
    for goal in goals:
        action = 0.1 * torch.tanh(gain * (goal - x) / 0.1)
        x = x + action
        positions.append(x)
    return torch.stack(positions)


def optimize(goals, updates=40):
    """Train one shared gain by the mean squared post-step tracking error."""
    if goals.ndim != 1 or goals.numel() == 0 or not goals.isfinite().all() or updates < 1:
        raise ValueError("Expected finite nonempty 1D goals and positive updates")
    gain = torch.nn.Parameter(goals.new_tensor(0.2))
    optimizer = torch.optim.Adam([gain], lr=0.05)

    def loss():
        return (track(gain, goals) - goals).square().mean()

    initial = loss().item()
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        loss().backward()
        optimizer.step()
    with torch.no_grad():
        return {"initial_mse": initial, "final_mse": loss().item(), "gain": gain.item(),
                "steps": goals.numel(), "updates": updates}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=example_csv(), help="time_s,target_x_m (first 2 seconds)")
    parser.add_argument("--updates", type=int, default=40)
    args = parser.parse_args(argv)
    diagnostics = check_gradients()
    # The same zero-order hold as in the sampler. One goal per 100 ms control step.
    with TargetSource(Config(source="csv", csv_path=args.csv)) as source:
        goals = source.get(torch.arange(20, dtype=torch.float64) / 10)
    print(json.dumps({"gradients": diagnostics, "tracking": optimize(goals, args.updates)},
                     allow_nan=False))


if __name__ == "__main__":
    main()
