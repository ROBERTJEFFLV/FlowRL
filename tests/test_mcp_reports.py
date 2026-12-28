import json
import unittest

from flowrl_mcp.reports import compare, gradients, summarize


def report(*steps):
    return {
        "mode": "train",
        "status": "completed",
        "history": [{"update": 3, "steps": list(steps), "loss": 2, "mean_return": None}],
        "canvas": {"identity": {"batch": "a" * 64}, "plan": ["SECRET"]},
        "config": {"env_id": "CartPole-v1", "checkpoint": "SECRET"},
        "physics": {"device": "offline"},
        "hardware": {"device": "cuda:0", "gradient_devices": ["cuda:0"]},
        "evaluation": {"reward": 1, "sample": {"target": "SECRET"}},
    }


class ReportTests(unittest.TestCase):
    def test_summary_projects_known_fields(self):
        r = report({"loss": 3})
        r["history"][0].update(grad_norm={"script": "SECRET"}, reward=float("inf"))
        out = summarize(r)
        self.assertEqual(out["first_step_loss"], 3)
        self.assertEqual(out["last_update"]["loss"], 2)
        self.assertIsNone(out["last_update"]["grad_norm"])
        self.assertEqual(out["physics"]["device"], "offline")
        self.assertEqual(out["hardware"]["gradient_devices"], ["cuda:0"])
        self.assertEqual(out["evaluation"], {"reward": 1})
        self.assertNotIn("SECRET", json.dumps(out, allow_nan=False))

    def test_distinguish_absence_from_zero_and_preserve_order(self):
        edge = {"source": "layer.out", "target": "head.x", "source_call": 3}
        step = {
            "edge_gradients": [
                dict(edge, norm=0, state="零梯度"),
                dict(edge, norm=None, state="无路径"),
                dict(edge, source="layer2.out", norm=None, state="无需梯度"),
            ]
        }
        r = report(step, dict(step, edge_gradients_dropped=1))
        first = gradients(r, "layer", limit=2)
        self.assertEqual(first["matched"], 4)
        self.assertEqual(first["states"], {"零梯度": 2, "无路径": 2})
        self.assertEqual([e["norm"] for e in first["items"]], [0, None])
        second = gradients(r, "layer.out", offset=first["next_offset"])
        self.assertEqual(second["items"][0]["source_call"], 3)
        self.assertEqual(second["items"][0]["step_index"], 1)
        self.assertEqual(second["partial_steps"], 1)
        self.assertIsNone(second["next_offset"])

    def test_legacy_or_preview_has_no_edge_claims(self):
        r = report()
        r.pop("canvas")
        r["history"] = []
        self.assertEqual(summarize(r)["last_update"], {})
        self.assertEqual(gradients(r)["recorded_edges"], 0)
        self.assertIn("note", gradients(r))

    def test_comparison_only_shared_metrics(self):
        a, b = report({"loss": 1}), report({"loss": 1})
        b["history"][0].update(loss=0.5, mean_return=100)
        b["evaluation"]["reward"] = 4
        result = compare(a, b)
        self.assertTrue(result["same_recorded_digest"]["batch"])
        self.assertIsNone(result["same_recorded_digest"]["initial"])
        d = result["candidate_minus_baseline"]
        self.assertEqual(d["first_step_loss"], 0)
        self.assertEqual(d["last_update"]["loss"], -1.5)
        self.assertNotIn("mean_return", d["last_update"])
        self.assertEqual(d["evaluation"]["reward"], 3)
        self.assertNotIn("SECRET", json.dumps(result))

    def test_bad_report_or_page(self):
        with self.assertRaises(ValueError):
            summarize({"nodes": []})
        with self.assertRaises(ValueError):
            gradients(report({"edge_gradients": "SECRET"}))
        with self.assertRaises(ValueError):
            gradients(report(), limit=33)
