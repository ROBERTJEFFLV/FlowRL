import copy
import json
import os
import unittest
from pathlib import Path

from flowrl_mcp.diagnostics import _conflicts, _diagnose, _step, _verify, register


def fixture():
    return {
        "status": "completed",
        "canvas": {
            "audit": "full",
            "offline": True,
            "graph_id": "d" * 64,
            "identity": {"initial": "a" * 64, "batch": "b" * 64, "rng": "c" * 64},
            "plan": "PRIVATE",
        },
        "history": [
            {
                "steps": [
                    {
                        "id": "opt",
                        "invocation": 1,
                        "version": 1,
                        "order": ["zero_grad", "backward", "clip", "step"],
                        "status": {"head": "已求导", "frozen": "冻结"},
                        "delta": {"head": 0.2},
                        "loss": 1.5,
                        "norm": 2,
                        "clip": 1,
                        "clipped": 0.999,
                        "paths": {
                            "value": {"head": 2, "frozen": None},
                            "actor": {"head": 3},
                        },
                        "components": [
                            {"label": "value", "weight": -0.5, "final": True},
                            {"label": "actor", "weight": 1, "final": True},
                        ],
                        "conflicts": [
                            {
                                "module": "head",
                                "left": "value",
                                "right": "actor",
                                "cosine": -0.5,
                            }
                        ],
                    }
                ]
            }
        ],
    }


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.base = fixture()
        self.cut = copy.deepcopy(self.base)
        self.cut["canvas"]["graph_id"] = "e" * 64
        self.step = _step(self.cut, 0, 0)
        self.step["paths"]["value"]["head"] = None

    def verdict(self, kind="path_removed"):
        return _verify(self.base, self.cut, "head", "value", kind)["verdict"]

    def test_path_cut_restore_and_zero(self):
        self.assertEqual(self.verdict(), "supported")
        self.assertEqual(
            _verify(self.cut, self.base, "head", "value", "path_restored")["verdict"],
            "supported",
        )
        self.step["paths"]["value"]["head"] = 0
        self.assertEqual(self.verdict(), "contradicted")
        self.assertEqual(_diagnose(self.step)["paths"][0]["state"], "zero")
        self.step["status"]["head"] = "未选"
        self.assertEqual(self.verdict(), "inconclusive")

    def test_strict_identity_and_reproduction(self):
        self.assertEqual(self.verdict("reproduced"), "inconclusive")
        self.cut = copy.deepcopy(self.base)
        self.assertEqual(self.verdict("reproduced"), "supported")
        self.assertEqual(self.verdict(), "inconclusive")
        for key in ("rng", "initial", "batch"):
            self.cut = copy.deepcopy(self.base)
            self.cut["canvas"]["identity"].pop(key)
            self.assertEqual(self.verdict("reproduced"), "inconclusive")
        self.cut = copy.deepcopy(self.base)
        self.cut["canvas"]["offline"] = False
        self.assertEqual(self.verdict("reproduced"), "inconclusive")

    def test_changed_loss_and_missing_measurements(self):
        self.step["loss"] += 0.2
        self.assertEqual(self.verdict(), "inconclusive")
        self.step["loss"] -= 0.2
        self.step["paths"]["value"].pop("head")
        self.assertEqual(self.verdict(), "inconclusive")
        self.assertFalse(_diagnose(_step(self.cut, 3, 1))["available"])

    def test_weight_sign_and_magnitude(self):
        step = _step(self.base, 0, 0)
        result = _conflicts(step)
        self.assertEqual(result["negative_raw"], 1)
        self.assertEqual(result["negative_weighted"], 0)
        self.assertEqual(result["pairs"][0]["weighted_dot"], 1.5)
        step["components"][0]["weight"] = 0
        self.assertEqual(_conflicts(step)["weighted_pairs"], 0)
        self.assertIsNone(_conflicts(self.step)["pairs"][0]["weighted_cosine"])

    def test_registered_read_only_bounded_and_scrubbed(self):
        registry = {}

        def tool():
            def add(fn):
                registry[fn.__name__] = fn
                return fn

            return add

        self.report = lambda _: self.base
        register(None, self, tool)
        _step(self.base, 0, 0)["conflicts"] *= 100
        out = registry["analyze_conflicts"]("one")
        self.assertEqual(len(out["pairs"]), 16)
        self.assertNotIn("PRIVATE", json.dumps(out))
        with self.assertRaises(ValueError):
            registry["verify_hypothesis"]("one", "one", "head", "actor", "reproduced")

    @unittest.skipUnless(
        os.environ.get("FLOWRL_PCGRAD_AUDIT"), "Trusted local audit opt-in required"
    )
    def test_optional_torchjd_on_real_audit(self):
        import torch

        from tools.offline_pcgrad import compare

        folder = Path(os.environ["FLOWRL_PCGRAD_AUDIT"])
        report = json.loads((folder / "report.json").read_text())
        (path,) = folder.glob("grad-1-*.pt")
        audit = torch.load(path, map_location="cpu", weights_only=True)
        before = torch.random.get_rng_state()
        output = compare(report, audit)
        self.assertEqual(output, compare(report, audit))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(output["coordinates"], 131)
        self.assertAlmostEqual(output["cosine"], 0.98366236, places=5)
        self.assertLess(output["max_abs_reconstruction_error"], 1e-6)
        next(iter(audit.values()))["raw"].add_(1)
        with self.assertRaises(ValueError):
            compare(report, audit)
