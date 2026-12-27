"""Native, optional CodefyUI integration. Run with tools/start_codefy.sh --test."""

import asyncio
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
GRAPHS = ROOT / "codefy" / "graphs"
CODEFY_ENABLED = os.environ.get("CODEFYUI_CUSTOM_NODES_DIR") == str(ROOT / "codefy" / "nodes")


@unittest.skipUnless(CODEFY_ENABLED, "Run bash tools/start_codefy.sh --test for native integration")
class CodefyIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.core.runtime import initialize_runtime
        initialize_runtime()

    def test_canvas_controls_follow_operation(self):
        from app.core.node_base import is_param_visible
        from codefy.nodes.canvas_nodes import RLLayer, RLDetach, RLMath
        for cls, key, field, visible, hidden in (
            (RLLayer, "width", "kind", "linear", "actor"),
            (RLDetach, "factor", "mode", "scale", "detach"),
            (RLMath, "k", "op", "clip", "mean"),
        ):
            spec = next(p for p in cls.define_params() if p.name == key)
            self.assertTrue(is_param_visible(spec, {field: visible}))
            self.assertFalse(is_param_visible(spec, {field: hidden}))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name

    def document(self, name):
        graph = json.loads((GRAPHS / (name + ".json")).read_text(encoding="utf-8"))
        params = {n["id"]: n["data"]["params"] for n in graph["nodes"] if n["type"] != "note"}
        params["run"].update(output=self.folder, eval_steps=4)
        params["ppo"].update(steps=8, updates=1, epochs=1)
        return graph, params

    def execute(self, graph):
        from codefy.runner import execute
        with redirect_stdout(io.StringIO()):
            outputs = asyncio.run(execute(graph))
        return outputs["run"]

    def test_device_for_new_editor(self):
        from app.api import routes_system

        def devices(requested, values, editor="1"):
            listing = {"default": "cuda", "devices": [{"value": v, "available": True} for v in values]}
            with patch.dict(os.environ, FLOWRL_EDITOR=editor, FLOWRL_DEVICE=requested), \
                    patch.object(routes_system, "describe_accelerator", return_value=listing), \
                    patch.object(routes_system, "probe_devices", return_value=[]):
                return asyncio.run(routes_system.list_devices()).get("initial_device")

        single = ["cpu", "cuda"]
        self.assertEqual(devices("cuda:0", single), "cuda")
        self.assertEqual(devices("cpu", single), "cpu")
        self.assertEqual(devices("cuda:0", [*single, "cuda:0", "cuda:1"]), "cuda:0")
        self.assertEqual(devices("cuda:1", [*single, "cuda:0", "cuda:1"]), "cuda:1")
        self.assertIsNone(devices("cuda:1", single))
        self.assertIsNone(devices("cuda:0", ["cpu"]))
        self.assertIsNone(devices("cuda:0", single, editor="0"))

    def test_agent_static_review(self):
        from codefy.editor_api import agent_check_graph
        from codefy.runner import check

        doc = json.loads((ROOT / "examples/round2/P0.json").read_text())
        run = next(n for n in doc["nodes"] if n["type"] == "FlowRLRun")
        run["data"]["params"]["output"] = "PRIVATE-OUTPUT"
        edge = next(e for e in doc["edges"] if e["sourceHandle"] == "vector")
        with patch("flowrl.run") as train:
            self.assertTrue(agent_check_graph(doc)["ok"])
            for bad in ("next", "reward", "critic"):
                edge["sourceHandle"] = bad
                with self.assertRaisesRegex(ValueError, "未来信息|仅供价值头"):
                    check(doc)
                review = agent_check_graph(doc)
                self.assertFalse(review["ok"])
                self.assertNotIn("PRIVATE-OUTPUT", json.dumps(review))
                self.assertEqual(review["issues"][0]["repair"]["sourceHandle"], "vector")
                self.assertEqual(edge["sourceHandle"], bad)
            train.assert_not_called()

    def test_agent_checks_cycles_in_run_dependencies_only(self):
        from codefy.editor_api import agent_check_graph
        from codefy.runner import check

        doc = json.loads((ROOT / "examples/round2/P0.json").read_text())
        edges = doc["edges"]
        vector = next(e for e in edges if e["sourceHandle"] == "vector")
        actor = next(e for e in edges if e["targetHandle"] == "actor")
        vector.update(source=actor["source"], sourceHandle="out")
        review = agent_check_graph(doc)
        self.assertFalse(review["ok"])
        issue = next(item for item in review["issues"] if item["code"] == "cycle")
        self.assertIn(issue["node"], (actor["source"], vector["target"]))
        self.assertNotIn("repair", issue)
        with self.assertRaisesRegex(ValueError, "cycle"):
            check(doc)

        # Keep a detached cyclic draft alongside the restored, executable graph.
        doc = json.loads((ROOT / "examples/round2/P0.json").read_text())
        layer = next(n for n in doc["nodes"] if n["type"] == "RLLayer")
        doc["nodes"].extend([dict(layer, id=key) for key in ("a", "b")])
        doc["edges"].extend(
            dict(vector, id="draft-" + src, source=src, target=dst)
            for src, dst in (("a", "b"), ("b", "a"))
        )
        self.assertTrue(agent_check_graph(doc)["ok"])
        check(doc)

    def test_graphs_and_skill(self):
        from app.core.skills.registry import active_skills
        from codefy.runner import check
        paths = list(GRAPHS.glob("*.json"))
        self.assertGreaterEqual(len(paths), 6)
        for path in paths:
            with self.subTest(path=path.name):
                check(json.loads(path.read_text(encoding="utf-8")))
        self.assertIn("flowrl", [s.parsed.name for s in active_skills()])

    def test_disconnected_canvas_does_not_invoke_legacy(self):
        from codefy.runner import execute
        graph=json.loads((ROOT / "examples/round2/P0.json").read_text())
        graph["edges"]=[e for e in graph["edges"] if e["targetHandle"] not in ("rollout","optimize")]
        run=next(n for n in graph["nodes"] if n["type"]=="FlowRLRun")
        run["data"]["params"].update(output=self.folder, mode="preview")
        with self.assertRaisesRegex(Exception, "rollout.*optimize"):
            asyncio.run(execute(graph))
        self.assertFalse(list(Path(self.folder).glob("*/report.json")))

    def test_reject_fixed_upstream_before_collecting(self):
        from copy import deepcopy
        graph, params = self.document("01_preview")
        downstream = deepcopy(next(n for n in graph["nodes"] if n["id"] == "run"))
        downstream["id"] = "offline"
        downstream["data"]["params"].update(fixed_batch="batch.pt", mode="train")
        graph["nodes"].append(downstream)
        graph["edges"].append(dict(id="load", source="run", sourceHandle="checkpoint",
                                   target="offline", targetHandle="load_from", type="data"))
        with patch("flowrl.run") as train:
            with self.assertRaisesRegex(ValueError, "load_from"):
                self.execute(graph)
            train.assert_not_called()

    def test_readonly_never_falls_back_to_training(self):
        from codefy.nodes.flowrl_nodes import FlowRLEnv, FlowRLRun
        env = FlowRLEnv().execute({}, {})
        with patch("flowrl.run") as train:
            for engine in ("auto", "legacy"):
                with self.assertRaisesRegex(ValueError, "rollout.*optimize"):
                    FlowRLRun().execute(env, dict(engine=engine, mode="train", compare_policy=True))
            with self.assertRaisesRegex(ValueError, "load_from"):
                FlowRLRun().execute(dict(env, load_from="other.pt"), dict(fixed_batch="batch.pt"))
            train.assert_not_called()

    def test_imported_actor_lab_updates_sampling_weights(self):
        from codefy.runner import execute
        from codefy.agent_check import agent_check

        doc = json.loads((ROOT / "docs/ActorLab.json").read_text(encoding="utf-8"))
        self.assertFalse(agent_check(doc)["issues"])
        run = next(n for n in doc["nodes"] if n["type"] == "FlowRLRun")
        actor = next(n["id"] for n in doc["nodes"] if n["type"] == "RLLayer")
        run["data"]["params"]["output"] = self.folder
        with redirect_stdout(io.StringIO()):
            outputs = asyncio.run(execute(doc))
        folder = Path(outputs[run["id"]]["checkpoint"]).parent
        result = json.loads((folder / "report.json").read_text())
        self.assertEqual(result["canvas"]["environment_steps"], 32)
        self.assertEqual(result["canvas"]["version"], 2)
        for step in result["history"][0]["steps"]:
            self.assertGreater(step["action_grad"], 0)
            self.assertGreater(step["delta"][actor], 0)
            self.assertEqual(set(step["delta"]), {actor})

    def test_skipped_batches_have_no_fictitious_zero_loss(self):
        from codefy.nodes.flowrl_nodes import summarize
        rows = [{"update": 1, "reward": 1, "loss": None}]
        result = summarize({"history": rows})
        self.assertEqual([s["name"] for s in result["curves"]["series"]], ["reward"])
        self.assertIsNone(json.loads(result["summary"])["last_update"]["loss"])

    def test_preview_uses_real_transition(self):
        graph, _ = self.document("01_preview")
        result = self.execute(graph)
        row = json.loads(result["sample"])
        self.assertEqual(len(row["observation"]), 4)
        self.assertNotEqual(row["observation"], row["next_observation"])
        self.assertEqual(len(row["action"]), 1)
        self.assertEqual(result["checkpoint"], "")
        self.assertIsNone(result["curves"])
        self.assertIsNone(result["camera"])
        self.assertEqual(json.loads(result["summary"])["raw_actor_outputs"], 2)

    def test_native_subgraphs_script_gradients_and_evaluation(self):
        graph, params = self.document("03_custom")
        result = self.execute(graph)
        sample = json.loads(result["sample"])
        last = json.loads(result["summary"])["last_update"]
        expected = sample["env_reward"] + sample["tracking"] - .01 * sample["action"][0]**2
        self.assertAlmostEqual(sample["reward"], expected, places=5)
        self.assertGreater(last["custom_loss"], 0)
        self.assertGreater(last["grad_norm"], 0)
        self.assertLess(last["ratio_error"], 1e-4)
        series = {row["name"]: row["points"] for row in result["curves"]["series"]}
        for name in ("reward", "env_reward", "tracking", "loss", "custom_loss"):
            self.assertEqual(series[name][0], [1, last[name]])
        self.assertTrue(Path(result["checkpoint"]).is_file())
        snapshot = Path(result["checkpoint"]).with_name("graph.json")
        self.assertEqual(json.loads(snapshot.read_text(encoding="utf-8")), graph)
        params["run"].update(mode="eval", checkpoint=result["checkpoint"])
        evaluated = self.execute(graph)
        self.assertIsNone(evaluated["curves"])
        restored = json.loads(evaluated["summary"])
        self.assertIsNone(restored["last_update"])
        self.assertEqual(restored["evaluation"]["frames"], 4)

    def test_gru_and_discrete(self):
        for name in ["04_gru", "06_discrete"]:
            with self.subTest(name=name):
                doc, _ = self.document(name)
                summary = json.loads(self.execute(doc)["summary"])
                if name == "04_gru":
                    self.assertIn("aux_loss", summary["last_update"])
                else:
                    self.assertEqual(summary["distribution"], "Categorical")
                self.assertLess(summary["last_update"]["ratio_error"], 1e-4)

    def test_model_instances_and_parameter_sharing(self):
        from app.nodes.utility.sequential_node import SequentialModelNode
        from flowrl.models import unique_trainable
        graph, _ = self.document("02_mujoco")
        params = graph["subgraphs"][0]["nodes"][0]["data"]["params"]
        a = SequentialModelNode().build_module(params)
        b = SequentialModelNode().build_module(params)
        x = torch.rand(3, 5)
        self.assertTrue(torch.equal(a(x), a(x)))
        a_params = list(a.parameters())
        self.assertFalse(set(a_params) & set(b.parameters()))
        self.assertEqual(len(unique_trainable(a, a)), len(a_params))
        self.assertEqual(len(unique_trainable(a, b)), 2 * len(a_params))

    def test_reject_miswired_any_and_cancel(self):
        from app.core.execution_context import INTERRUPTED_KEY
        from codefy.nodes.flowrl_nodes import FlowRLEnv, FlowRLRun, FlowRLTarget
        sink = FlowRLRun()
        self.assertFalse(sink.cacheable)
        with self.assertRaisesRegex(ValueError, "FlowRLEnv"):
            sink.execute({"env": FlowRLTarget().execute({}, {})["reference"]}, {})
        class Stop:
            device = "cpu"
            seed = 11

            def should_stop(self):
                return True

        result = sink.execute(FlowRLEnv().execute({}, {}), {"output": self.folder}, context=Stop())
        self.assertIn(INTERRUPTED_KEY, result)

    def test_process_transport_using_gym(self):
        # Exercise the separate-interpreter transport, without claiming an Isaac simulation.
        from codefy.isaac_job import launch
        from flowrl import Config
        metrics = []
        with patch.dict(os.environ, FLOWRL_ISAAC_PYTHON=sys.executable, FLOWRL_ISAAC_DEVICE="cpu"):
            report = launch(Config(env_id="CartPole-v1", output=self.folder, steps=4, updates=1,
                                   epochs=1, eval_steps=0), "train", metrics.append, lambda: False)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(metrics, report["history"])
