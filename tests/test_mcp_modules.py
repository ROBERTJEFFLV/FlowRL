"""The same display-only grouping contract as the editor and its import plugin."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import TypeAdapter, ValidationError

from flowrl_mcp import designer, graphs, smoke
from flowrl_mcp.workspace import Workspace
from tools.graph_patch import digest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/module_roles.json").read_text(encoding="utf-8"))
BATCH = TypeAdapter(designer.Batch)


def group(key, role):
    return {"op": "set_module", "node_id": key, "module": role}


class ModuleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "graph.json"
        self.ws = Workspace(self.path.parent)
        self.doc = json.loads((ROOT / "examples/round2/P0.json").read_bytes())

    def propose(self, operations):
        raw = json.dumps(self.doc).encode()
        self.path.write_bytes(raw)
        result = designer.propose(self.ws, BATCH.validate_python(operations), self.path.name, digest(raw))
        self.assertEqual(self.path.read_bytes(), raw)
        return result

    def test_shared_role_contract_and_discovery(self):
        tools = {}
        designer.register(None, self.ws, lambda: lambda fn: tools.setdefault(fn.__name__, fn))
        info = tools["discover_nodes"]()
        self.assertEqual(info["module_roles"], FIXTURE["roles"])
        self.assertIn("auto", info["set_module"]["module"])
        for role in FIXTURE["valid"] + ["user:x\u0085", "user:a b"]:
            self.assertTrue(graphs.is_module_override(role))
            self.assertEqual(BATCH.validate_python([group("actor", role)])[0].module, role)
        self.assertFalse(graphs.is_module_override("auto"))
        for role in FIXTURE["invalid"] + ["user:\ufeffx", "user:x\u3000"]:
            self.assertFalse(graphs.is_module_override(role))
            with self.assertRaises(ValidationError):
                BATCH.validate_python([group("actor", role)])

    def test_native_known_ref_reassignment_and_reset_without_auto_in_json(self):
        actor = next(n for n in self.doc["nodes"] if n["data"]["params"].get("kind") == "actor")
        actor["data"]["flowrlModule"] = "user:旧"
        key = actor["id"]
        self.assertEqual(graphs.inspect_graph(self.doc, key)["nodes"][0]["module_override"], "user:旧")
        wire = next(e for e in self.doc["edges"] if e["target"] == key)
        src = wire["source"]
        operations = [
            group(key, "auto"),
            dict(op="remove_edge", source=src, source_handle="out", target=key, target_handle="x"),
            dict(op="add_node", node_type="RLDetach", ref="cut"),
            group("cut", "actor"),
            group("cut", "user:共享"),
            dict(op="connect", source=src, source_handle="out", target="cut", target_handle="x"),
            dict(op="connect", source="cut", source_handle="out", target=key, target_handle="x"),
        ]
        result = self.propose(operations)
        self.assertFalse(result["display_only"])
        with patch.object(designer.runtime, "invoke", return_value={"ok": True}) as invoke:
            checked = designer.validate(self.ws, result["candidate_id"])
            invoke.assert_called_once()
        self.assertEqual(checked["editor_plan"]["operations"][3], group("cut", "actor"))
        doc = designer.resolve_candidate(self.ws, result["candidate_id"])
        data = {n["id"]: n["data"] for n in doc["nodes"]}
        self.assertNotIn("flowrlModule", data[key])
        self.assertEqual(data["cut"]["flowrlModule"], "user:共享")
        self.assertNotIn(b"flowrlModule", smoke.prepare(doc, "preview", self.path.parent))
        self.assertEqual(data["cut"]["flowrlModule"], "user:共享")
        data["cut"]["flowrlModule"] = "auto"
        with self.assertRaises(ValueError):
            smoke.prepare(doc, "preview", self.path.parent)
        with self.assertRaises(ValueError):
            self.propose([group("missing", "actor")])

    def test_opaque_only_never_reaches_native_or_studies(self):
        self.doc = {
            "nodes": [
                {"type": "plugin:Unknown", "id": "ext", "data": {
                    "params": {"code": "PRIVATE", "lr": 123, "api_key": "PRIVATE"}}},
                {"type": "RLDetach", "id": "cut"},
            ],
            "edges": [
                dict(source="ext", sourceHandle="PRIVATE", target="cut", targetHandle="x"),
                dict(source="cut", sourceHandle="out", target="ext", targetHandle="PRIVATE"),
            ],
        }
        with patch.object(designer.runtime, "invoke") as invoke:
            result = self.propose([group("ext", "user:未知"), group("cut", "actor")])
            self.assertEqual(result["links"], [["ext", None, "cut", "x"], ["cut", "out", "ext", None]])
            self.assertEqual(result["nodes"][0]["editable"], {})
            self.assertEqual(result["nodes"][0]["module_override"], "user:未知")
            cid = result["candidate_id"]
            checked = designer.validate(self.ws, cid)
            self.assertTrue(checked["editor_plan"]["display_only"])
            self.assertFalse(checked["check"]["ok"])
            self.assertNotIn("PRIVATE", json.dumps([result, checked]))
            with self.assertRaisesRegex(ValueError, "Display-only"):
                designer.resolve_candidate(self.ws, cid)
            for change in [
                dict(op="set_params", node_id="cut", params={"factor": 1}),
                dict(op="remove_node", node_id="ext"),
                dict(op="connect", source="ext", source_handle="x", target="cut", target_handle="x"),
            ]:
                with self.assertRaises(ValueError):
                    self.propose([group("ext", "actor"), change])
            self.path.write_bytes(self.path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "changed"):
                designer.validate(self.ws, cid)
            invoke.assert_not_called()

    def test_script_graphs_stay_off_limits(self):
        for kind in ("PythonScript", "RLFunction"):
            self.doc["nodes"].append({"id": kind, "type": kind, "data": {"params": {"code": "PRIVATE"}}})
            with self.assertRaises(ValueError):
                self.propose([group(kind, "actor")])
            self.doc["nodes"].pop()
