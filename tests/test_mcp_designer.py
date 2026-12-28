"""Candidate plans never mutate disk. Native checks are explicitly enabled."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import TypeAdapter, ValidationError

from flowrl_mcp import designer
from flowrl_mcp.workspace import Workspace
from tools.graph_patch import digest

ROOT = Path(__file__).resolve().parents[1]
BATCH = TypeAdapter(designer.Batch)


def blank():
    nodes = [
        ("start", "Start", {}),
        ("env", "FlowRLEnv", {}),
        ("run", "FlowRLRun", {}),
        ("input", "RLInput", {}),
        ("shared", "RLLayer", {}),
        ("actor", "RLLayer", {"kind": "actor"}),
        ("critic", "RLLayer", {"kind": "critic"}),
        ("sample", "RLSample", {}),
        ("clip", "RLClip", {}),
        ("loss", "RLSum", {}),
        ("adam", "RLOptimize", {}),
    ]
    operations = [dict(op="add_node", ref=k, node_type=t, params=p) for k, t, p in nodes]
    for spec in [
        "start trigger env __trigger",
        "env env run env",
        "input vector shared x",
        "shared out actor x",
        "shared out critic x",
        "actor out sample actor",
        "critic out sample critic",
        "sample batch clip batch",
        "sample batch run rollout",
        "clip policy loss a",
        "clip value loss b",
        "clip entropy loss c",
        "loss out adam loss",
        "adam step run optimize",
    ]:
        a, b, c, d = spec.split()
        operations.append(dict(op="connect", source=a, source_handle=b, target=c, target_handle=d))
    return operations


class DesignerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.raw = (ROOT / "examples/round2/P0.json").read_bytes()
        self.path = self.folder / "P0.json"
        self.path.write_bytes(self.raw)
        self.ws = Workspace(self.folder)

    def test_blank_validate_and_isolate(self):
        result = designer.propose(self.ws, BATCH.validate_python(blank()))
        cid = result["candidate_id"]
        with self.assertRaises(ValueError):
            designer.resolve_candidate(self.ws, cid)
        with patch.object(designer.runtime, "invoke", return_value={"ok": False}):
            self.assertNotIn("editor_plan", designer.validate(self.ws, cid))
        with patch.object(designer.runtime, "invoke", return_value={"ok": True}):
            plan = designer.validate(self.ws, cid)["editor_plan"]
        self.assertEqual(plan["operations"][1]["params"]["env_id"], "CartPole-v1")
        doc = designer.resolve_candidate(self.ws, cid)
        doc["nodes"].clear()
        self.assertEqual(len(designer.resolve_candidate(self.ws, cid)["nodes"]), 11)
        self.assertEqual(list(self.folder.iterdir()), [self.path])

    def test_no_implicit_rewire_or_unsafe_nodes(self):
        for extra in [
            dict(op="add_node", node_type="PythonScript", ref="custom"),
            dict(op="add_node", node_type="RLLayer", ref="actor"),
            dict(op="set_params", node_id="run", params={"checkpoint": "evil"}),
            dict(op="set_params", node_id="sample", params={"steps": True}),
            dict(
                op="connect", source="input", source_handle="critic", target="actor", target_handle="x"
            ),
            dict(
                op="connect", source="input", source_handle="made_up", target="loss", target_handle="d"
            ),
        ]:
            with self.subTest(op=extra), self.assertRaises(ValueError):
                designer.propose(self.ws, BATCH.validate_python(blank() + [extra]))
        with self.assertRaises(ValidationError):
            BATCH.validate_python([{"op": "clear_graph"}])

    def test_rewire_stale(self):
        doc = json.loads(self.raw)
        actor = next(n["id"] for n in doc["nodes"] if n["data"]["params"].get("kind") == "actor")
        edge = next(e for e in doc["edges"] if e["target"] == actor)
        shared = edge["source"]
        ops = BATCH.validate_python(
            [
                dict(
                    op="remove_edge", source=shared, source_handle="out", target=actor, target_handle="x"
                ),
                dict(op="add_node", ref="cut", node_type="RLDetach"),
                dict(op="connect", source=shared, source_handle="out", target="cut", target_handle="x"),
                dict(op="connect", source="cut", source_handle="out", target=actor, target_handle="x"),
            ]
        )
        result = designer.propose(self.ws, ops, self.path.name, digest(self.raw))
        self.assertEqual(result["node_count"], 12)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.path.write_bytes(self.raw + b" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            designer.validate(self.ws, result["candidate_id"])

    @unittest.skipUnless(os.getenv("FLOWRL_TEST_MCP_NATIVE") == "1", "Requires native CodefyUI")
    def test_native_accepts_blank_and_rejects_future(self):
        for port, ok in (("vector", True), ("next", False)):
            ops = blank()
            next(o for o in ops if o.get("source_handle") == "vector")["source_handle"] = port
            proposal = designer.propose(self.ws, BATCH.validate_python(ops))
            result = designer.validate(self.ws, proposal["candidate_id"])
            self.assertEqual(result["check"]["ok"], ok, result)
            if not ok:
                self.assertEqual(result["check"]["issues"][0]["code"], "flowrl_future")
