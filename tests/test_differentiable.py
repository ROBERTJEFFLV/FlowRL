"""Deterministic time-gradient and trajectory optimization checks in float64."""
import unittest

import torch

from examples.differentiable import central_difference, optimize, terminal_loss, track


class DifferentiableTests(unittest.TestCase):
    def test_cut_only_severs_the_early_action(self):
        actions = torch.tensor([1., 2.], dtype=torch.float64, requires_grad=True)
        for cut, expected in [(False, [6., 6.]), (True, [0., 6.])]:
            loss = terminal_loss(actions, cut=cut)
            self.assertEqual(loss.item(), 9.)
            (grad,) = torch.autograd.grad(loss, actions)
            self.assertEqual(grad.tolist(), expected)
        numerical = central_difference(terminal_loss, actions)
        torch.testing.assert_close(numerical, actions.new_tensor([6., 6.]), rtol=0, atol=1e-8)
        self.assertIsNone(actions.grad)

    def test_nonlinear_feedback_gradient_matches_central_difference(self):
        goals = torch.tensor([0., 0.15, 0.15, -0.1, 0.05], dtype=torch.float64)
        gain = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)

        def mse(k):
            x_next = track(k, goals)
            return (x_next - goals).square().mean()

        (grad,) = torch.autograd.grad(mse(gain), gain)
        self.assertGreater(grad.abs().item(), 1e-5)
        torch.testing.assert_close(grad, central_difference(mse, gain), rtol=0, atol=1e-9)

    def test_step_target_and_optimization(self):
        goals = torch.tensor([0., 0.15, -0.1, 0.05, 0.], dtype=torch.float64).repeat_interleave(4)
        x_next = track(goals.new_tensor(0.2), goals)
        self.assertTrue((x_next[:4] == 0).all())
        self.assertGreater(x_next[4].item(), 0)
        result = optimize(goals)
        self.assertLess(result["final_mse"], 0.5 * result["initial_mse"])


if __name__ == "__main__":
    unittest.main()
