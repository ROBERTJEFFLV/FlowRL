import json
import unittest
from pathlib import Path

from flowrl_mcp.smoke import prepare

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("/tmp/test runs")


def params(doc, kind):
    return next(n["data"]["params"] for n in doc["nodes"] if n["type"] == kind)


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((ROOT / "docs/ActorLab.json").read_bytes())

    def test_native_examples_are_bounded_without_modifying_input(self):
        for original in (self.doc, json.loads((ROOT / "examples/round2/P0.json").read_bytes())):
            params(original, "FlowRLEnv").update(num_envs=256)
            params(original, "RLSample").update(steps=1024, updates=200)
            params(original, "RLOptimize").update(start_at=50, every=4, minibatch_envs=1, repeats=10)
            params(original, "FlowRLRun").update(output="../old", eval_steps=500)
            before = json.dumps(original)
            for mode in ("preview", "train"):
                run = json.loads(prepare(original, mode, OUTPUT))
                self.assertEqual(json.dumps(original), before)
                self.assertEqual(run["edges"], original["edges"])
                self.assertEqual(params(run, "FlowRLEnv")["num_envs"], 8)
                self.assertEqual(params(run, "RLSample")["steps"], 8)
                self.assertEqual(params(run, "RLSample")["updates"], 1)
                self.assertTrue(
                    dict(repeats=1, start_at=1, every=1, minibatch_envs=0).items()
                    <= params(run, "RLOptimize").items()
                )
                self.assertTrue(
                    dict(
                        eval_steps=0, output=str(OUTPUT), mode=mode, audit="full", trace_graph=True
                    ).items()
                    <= params(run, "FlowRLRun").items()
                )

    def test_refuse_untrusted_or_expensive_graphs(self):
        for kind, bad in [
            ("FlowRLEnv", {"backend": "window"}),
            ("FlowRLEnv", {"env_id": "Custom-v0"}),
            ("FlowRLEnv", {"workers": "process"}),
            ("FlowRLEnv", {"num_envs": True}),
            ("FlowRLRun", {"checkpoint": "old.pt"}),
            ("FlowRLRun", {"fixed_batch": "batch.pt"}),
            ("RLLayer", {"width": 1024}),
            ("RLLoop", {"horizon": 500}),
        ]:
            with self.subTest(kind=kind, bad=bad), self.assertRaises(ValueError):
                doc = json.loads(json.dumps(self.doc))
                params(doc, kind).update(bad)
                prepare(doc, "train", OUTPUT)
        for key, value in [
            ("nodes", {"type": "PythonScript"}),
            ("nodes", {"type": "FlowRLRun"}),
            ("edges", {"targetHandle": "load_from"}),
            ("presets", {}),
            ("subgraphs", {}),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                prepare({**self.doc, key: self.doc[key] + [value]}, "preview", OUTPUT)
        with self.assertRaises(ValueError):
            prepare(self.doc, "eval", OUTPUT)
        with self.assertRaises(ValueError):
            prepare(self.doc, "train", Path("relative"))
