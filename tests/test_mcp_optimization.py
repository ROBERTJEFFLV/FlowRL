"""Feedback comes from native studies, promotion only creates a reviewable patch."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from flowrl_mcp import graphs
from flowrl_mcp import optimization as opt
from flowrl_mcp.workspace import Workspace
from tools.graph_patch import digest

ROOT = Path(__file__).resolve().parents[1]
SOURCE, REPLICA = "a" * 32, "b" * 32
OPTUNA = find_spec("optuna") is not None


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.path = root / "P0.json"
        self.raw = (ROOT / "examples/round2/P0.json").read_bytes()
        self.path.write_bytes(self.raw)
        self.revision = digest(self.raw)
        self.ws = Workspace(root, root, write=True)
        self.ws.replications = {}
        self.client = self.ws.studies = Mock()
        self.client.create.return_value = dict(study_id=REPLICA)
        self.node = opt._node(json.loads(self.raw), "RLOptimize")["id"]
        self.values = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007]
        self.axis = opt.Axis(node=self.node, key="lr", values=self.values)
        self.specs = [dict(label="base")]
        for i in range(1, 4):
            edit = dict(node=self.node, key="lr", value=self.values[i])
            self.specs.append(dict(label=f"v{i}", edits=[edit]))
        self.client.source.side_effect = lambda sid: (
            self.path.name,
            self.revision,
            self.specs if sid == SOURCE else self.specs[:2],
        )
        variants = {
            s["label"]: json.loads(graphs.preview(self.raw, s["edits"])[0]) for s in self.specs[1:]
        }
        variants["base"] = json.loads(self.raw)
        self.client.variant.side_effect = lambda sid, label: variants[label]
        self.source = dict(
            objective=dict(metric="eval_mean_return", direction="maximize"),
            status="succeeded",
            seed=11,
            repetitions=3,
            variants=[
                dict(label=label, mean=score, eligible=True)
                for score, label in enumerate(("base", "v1", "v2", "v3"), 1)
            ],
            paired=[dict(label="v1", complete=True, mean_delta=2, ci95=[1, 3])],
        )
        self.replica = dict(self.source, seed=91, paired=[dict(self.source["paired"][0])])
        self.client.analyze.side_effect = lambda sid: self.source if sid == SOURCE else self.replica

    def suggest(self, history=None):
        return opt.suggest(
            self.ws, self.path.name, self.revision, [self.axis], history or [], "auto", "maximize", 3, 7
        )

    @unittest.skipUnless(OPTUNA, "Requires optuna")
    def test_real_ask_tell_and_distinct_unseen_suggestions(self):
        self.assertEqual(self.suggest(), self.suggest())
        for history, expected in [([], 0), ([SOURCE, SOURCE], 4)]:
            suggestion = self.suggest(history)
            self.assertEqual(suggestion["feedback_points"], expected)
            choices = {s["edits"][0]["value"] for s in suggestion["variants"][1:]}
            self.assertEqual(len(choices), 3)
            self.assertNotIn(self.values[0], choices)
            if history:
                self.assertEqual(choices, set(self.values[4:]))
                self.assertTrue(suggestion["exhausted"])
                self.assertEqual(suggestion["sampler"], "TPE")
        self.client.create.assert_not_called()

    @unittest.skipUnless(OPTUNA, "Requires optuna")
    def test_duplicate_draw_fallback_and_exhaustion(self):
        import optuna

        with patch.object(optuna.samplers.TPESampler, "sample_relative", return_value={"0": 0.001}):
            result = self.suggest([SOURCE])
        self.assertEqual(set(result["suggestion_sources"].values()), {"untried fallback"})
        self.axis.values = self.values[:4]
        result = self.suggest([SOURCE])
        self.assertEqual(result["variants"], [{"label": "baseline"}])
        self.assertTrue(result["exhausted"])

    @unittest.skipUnless(OPTUNA, "Requires optuna")
    def test_filter_unrelated_changes_reject_mixed_or_stale_evidence(self):
        variant = self.client.variant(SOURCE, "v1")
        opt._node(variant, "RLSample")["data"]["params"]["steps"] = 10
        self.assertEqual(self.suggest([SOURCE])["feedback_points"], 3)
        with self.assertRaisesRegex(ValueError, "seeds"):
            self.suggest([SOURCE, REPLICA])
        self.source["objective"]["metric"] = "reward"
        with self.assertRaisesRegex(ValueError, "metric"):
            self.suggest([SOURCE])
        self.axis.values = [0.001, 2.0]
        with self.assertRaisesRegex(ValueError, "lr"):
            self.suggest()
        self.path.write_bytes(self.raw + b" ")
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.suggest()

    def test_replication_must_use_new_training_and_eval_seeds(self):
        for first in (10, 13, 10011):
            with self.assertRaisesRegex(ValueError, "disjoint"):
                opt.evaluate(self.ws, SOURCE, "v1", first, 2)
        self.client.create.assert_not_called()
        opt.evaluate(self.ws, SOURCE, "v1", 91, 3)
        self.client.create.assert_called_once_with(
            "P0.json", self.revision, self.specs[:2], 91, 3, "eval_mean_return", "maximize"
        )
        self.assertEqual(self.ws.replications[REPLICA], (SOURCE, "v1"))
        self.source["objective"]["metric"] = "reward"
        with self.assertRaisesRegex(ValueError, "evaluation"):
            opt.evaluate(self.ws, SOURCE, "v1", 91, 3)

    def test_must_agree_across_studies_and_not_autowrite(self):
        with self.assertRaisesRegex(ValueError, "evaluate_candidate"):
            opt.promote(self.ws, REPLICA)
        opt.evaluate(self.ws, SOURCE, "v1", 91, 3)
        pair = self.replica["paired"][0]
        pair["ci95"] = [0, 2]
        self.assertNotIn("plan_id", opt.promote(self.ws, REPLICA))
        pair["ci95"] = [1, 3]
        self.source["paired"][0]["mean_delta"] = -2
        self.assertNotIn("plan_id", opt.promote(self.ws, REPLICA))
        self.source["objective"]["direction"] = "minimize"
        pair.update(ci95=[-3, -1], mean_delta=-2)
        with patch("flowrl_mcp.runtime.invoke", return_value={"ok": True}):
            result = opt.promote(self.ws, REPLICA)
        self.assertFalse(result["written"])
        self.assertIn(result["plan_id"], self.ws.plans)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.path.write_bytes(self.raw + b" ")
        with self.assertRaisesRegex(ValueError, "Stale"):
            opt.promote(self.ws, REPLICA)
