import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from flowrl_mcp import runtime
from flowrl_mcp.workspace import Workspace
from tools.graph_patch import backup, digest

ROOT = Path(__file__).resolve().parents[1]


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "实验.json"
        self.raw = (ROOT / "codefy/graphs/01_preview.json").read_bytes()
        self.path.write_bytes(self.raw)
        self.edit = [dict(node="ppo", key="steps", value=64)]
        self.ws = Workspace(self.root, self.root, write=True)
        self.invoke = patch.object(runtime, "invoke", return_value={"ok": True}).start()
        self.addCleanup(patch.stopall)

    def test_no_write_default_no_plan_on_validation_failure(self):
        readonly = Workspace(self.root)
        self.assertNotIn("plan_id", readonly.preview(self.path.name, self.edit))
        with self.assertRaises(ValueError):
            readonly.commit("invented")
        self.invoke.return_value = {"ok": False}
        self.assertNotIn("plan_id", self.ws.preview(self.path.name, self.edit))
        self.invoke.side_effect = runtime.RuntimeUnavailable("missing")
        diff = self.ws.preview(self.path.name, self.edit)
        self.assertTrue(diff["check"]["unavailable"])
        self.assertNotIn("plan_id", diff)
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_commit_rechecks_and_undo_is_exact(self):
        preview = self.ws.preview(self.path.name, self.edit)
        plan = preview["plan_id"]
        self.invoke.return_value = {"ok": False}
        self.assertFalse(self.ws.commit(plan)["written"])
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.invoke.return_value = {"ok": True}
        result = self.ws.commit(plan)
        self.assertEqual(digest(self.path.read_bytes()), preview["proposed"])
        with self.assertRaises(ValueError):
            self.ws.commit(plan)
        self.ws.commit(result["undo_id"], undo=True)
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_stale_or_tampered(self):
        plan = self.ws.preview(self.path.name, self.edit)["plan_id"]
        self.path.write_bytes(self.raw + b" ")
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.ws.commit(plan)
        self.path.write_bytes(self.raw)
        result = self.ws.commit(plan)
        current = self.path.read_bytes()
        backup(self.path, result["previous"], result["current"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.ws.commit(result["undo_id"], undo=True)
        self.assertEqual(self.path.read_bytes(), current)

    def test_file_boundaries(self):
        (self.root / "link.json").symlink_to(self.path)
        (self.root / "link").symlink_to(self.root, target_is_directory=True)
        self.assertEqual(self.ws.assets("graphs", 0, 5)["items"], [self.path.name])
        for name in ("../实验.json", str(self.path), "link.json", ".hidden.json", "old.pt"):
            with self.assertRaises(ValueError):
                self.ws.graph(name)
        run = self.root / "case"
        run.mkdir()
        (run / "report.json").write_text('{"status":"completed","history":[]}')
        self.assertEqual(self.ws.assets("runs", 0, 5)["items"], ["case"])
        self.assertEqual(self.ws.report("case")["status"], "completed")
        for name in ("/case", "../case", "link/case", "case/report.json", "case/.."):
            with self.assertRaises(ValueError):
                self.ws.report(name)
        (run / "report.json").write_text('{"a": 1, "a": 2}')
        with self.assertRaises(ValueError):
            self.ws.report("case")
        self.invoke.assert_not_called()

    def test_preview_must_match_exact_revision_before_one_update(self):
        self.path.write_bytes((ROOT / "examples/round2/P0.json").read_bytes())
        ws = Workspace(self.root, self.root, allow_smoke=True)
        name = self.path.name
        rev = digest(self.path.read_bytes())

        def invoke(raw, execute=False):
            if not execute:
                return {"ok": True}
            run = next(n for n in json.loads(raw)["nodes"] if n["type"] == "FlowRLRun")
            params = run["data"]["params"]
            dest = Path(params["output"]) / "run"
            dest.mkdir()
            mode = params["mode"]
            report = dict(
                mode=mode,
                status="completed",
                sample={"action": 1},
                history=[{"optimizer_steps": 1}] if mode == "train" else [],
            )
            (dest / "report.json").write_text(json.dumps(report))
            return {"exit_code": 0}

        self.invoke.side_effect = invoke
        with self.assertRaises(ValueError):
            ws.run(name, rev, "train")
        self.assertTrue(ws.run(name, rev, "preview")["ok"])
        with self.assertRaises(ValueError):
            ws.run(name, "0" * 64, "train")
        self.assertTrue(ws.run(name, rev, "train")["ok"])
        with self.assertRaises(ValueError):
            ws.run(name, rev, "train")
        self.assertEqual(ws.assets("runs", 0, 5)["total"], 2)
