"""Offline-only behavior cloning smoke, held-out group and failure checks."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from examples.behavior_clone import main, read_split
from flowrl.models import mlp


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "offline.csv"


class OfflineTests(unittest.TestCase):
    def test_smoke_and_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder) / "weights.pt"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                main(["--csv", str(EXAMPLE), "--features", "position,velocity,target",
                      "--actions", "action", "--output", str(dst)])
            summary = json.loads(stdout.getvalue())
            self.assertEqual((summary["train_n"], summary["heldout_n"]), (64, 16))
            self.assertLess(summary["heldout_mse"], 0.01)
            result = torch.load(dst, map_location="cpu", weights_only=True)
            _, test = read_split(EXAMPLE, result["features"], result["actions"])
            model = mlp(3, result["hidden"], 1)
            model.load_state_dict(result["state_dict"])
            with torch.no_grad():
                pred = model((test[:, :3] - result["mean"]) / result["std"])
                self.assertAlmostEqual((pred - test[:, 3:]).square().mean().item(),
                                       summary["heldout_mse"], places=7)

    def test_interleaved_groups_and_missing_values(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "toy.csv"
            data.write_text("episode,x,u,v\na,1,0,1\nb,100,3,4\na,2,2,3\nb,200,0,0\n")
            tr, te = read_split(data, ["x"], ["u", "v"])
            self.assertEqual(tr[:, 0].tolist(), [1., 2.])
            self.assertEqual(te[:, 0].tolist(), [100., 200.])
            with self.assertRaises(ValueError):
                read_split(data, ["x", "u"], ["u"])
            with self.assertRaises(ValueError):
                read_split(data, ["x"], ["missing"])
            data.write_text("episode,x,u\na,1,0\nb,nan,1\n")
            with self.assertRaisesRegex(ValueError, "bad numeric"):
                read_split(data, ["x"], ["u"])


if __name__ == "__main__":
    unittest.main()
