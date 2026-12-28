"""Exercise the durable study HTTP contract without an actual training queue."""

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from flowrl_mcp import studies
from flowrl_mcp.workspace import Workspace
from tools.graph_patch import digest

ROOT = Path(__file__).resolve().parents[1]
SID = "1" * 32


class StudiesTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.token = self.root / "session.token"
        self.token.write_text("private_" * 4)
        self.token.chmod(0o600)
        self.path = self.root / "p0.json"
        self.raw = (ROOT / "examples/round2/P0.json").read_bytes()
        self.path.write_bytes(self.raw)
        self.graph = json.loads(self.raw)
        sampler = studies._node(self.graph, "RLSample")
        self.variants = [
            dict(label="original"),
            dict(label="short", edits=[dict(node=sampler["id"], key="steps", value=6)]),
        ]
        self.ws = Workspace(self.root, self.root)
        env = patch.dict(
            os.environ,
            FLOWRL_STUDIES_PORT="8000",
            FLOWRL_STUDIES_TOKEN_FILE=str(self.token),
            FLOWRL_DEVICE="cpu",
        )
        env.start()
        self.addCleanup(env.stop)
        self.client = studies.StudyClient(self.ws)
        check = patch.object(studies.runtime, "invoke", return_value={"ok": True})
        self.check = check.start()
        self.addCleanup(check.stop)

    def submit(self, **options):
        return self.client.create(self.path.name, digest(self.raw), self.variants, **options)

    def test_operator_auth_budget_and_http_contract(self):
        calls = []

        class Router(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
                calls.append((self.path, self.headers["X-CodefyUI-Token"], payload))
                self.send_response(201)
                self.end_headers()
                result = dict(
                    study_id=SID,
                    status="queued",
                    revision=1,
                    request_digest="digest",
                    idempotency_key=payload["idempotency_key"],
                )
                self.wfile.write(json.dumps(result).encode())

            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/forbidden")
                self.end_headers()

        srv = HTTPServer(("127.0.0.1", 0), Router)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(t.join)
        self.addCleanup(srv.shutdown)
        self.client.port = srv.server_port
        result = self.submit()
        self.assertEqual(result["study_id"], SID)
        self.assertNotIn("private_", str(result))
        path, token, payload = calls[0]
        self.assertEqual(path, "/api/studies")
        self.assertEqual(token, self.token.read_text())
        self.assertEqual(payload["objective"]["metric"], "eval_mean_return")
        self.assertEqual(payload["options"]["device"], "cpu")
        self.assertEqual(payload["budget"]["max_parallel_runs"], 1)
        for variant in payload["variants"]:
            run = studies._node(variant["graph"], "FlowRLRun")["data"]["params"]
            self.assertEqual(Path(run["output"]).parent, self.root)
            self.assertRegex(Path(run["output"]).name, r"^study-[0-9a-f]{24}$")
            self.assertEqual(run["eval_steps"], 512)
            self.assertEqual(run["mode"], "train")
        groups = self.client.plans[SID][3]
        self.assertNotEqual(groups["original"], groups["short"])
        self.submit()
        self.assertEqual(groups, self.client.plans[SID][3])
        self.assertEqual(payload["idempotency_key"], calls[1][2]["idempotency_key"])
        self.assertEqual(self.client.source(SID), ("p0.json", digest(self.raw), self.variants))
        self.assertEqual(self.client.variant(SID, "original"), self.graph)
        self.assertEqual(self.path.read_bytes(), self.raw)
        with self.assertRaisesRegex(ValueError, "302"):
            self.client.analyze(SID)
        bad = self.root / groups["original"]
        bad.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "directory"):
            self.submit()
        bad.unlink()
        self.token.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "private"):
            self.submit()

    def test_pair_by_seed_not_position(self):
        def rep(seed, score):
            return dict(seed=seed, current=dict(status="succeeded", run_id="r", objective_value=score))

        row = dict(
            study_id=SID,
            status="succeeded",
            repetitions=3,
            variants=[
                dict(
                    index=0,
                    eligible=True,
                    label="A",
                    rank=2,
                    repetitions=[rep(7, 1), rep(8, 9), rep(9, 5)],
                ),
                dict(
                    index=1,
                    eligible=True,
                    label="B",
                    rank=1,
                    repetitions=[rep(8, 10), rep(7, 2), rep(9, 6)],
                ),
            ],
        )
        result = studies._analyze(row)
        self.assertEqual(result["paired"][0]["mean_delta"], 1)
        self.assertEqual(result["paired"][0]["ci95"], [1, 1])
        row["variants"][1]["repetitions"][0]["current"]["status"] = "failed"
        result = studies._analyze(row)
        self.assertEqual(result["paired"][0]["n"], 2)
        self.assertIsNone(result["paired"][0]["ci95"])
        self.assertIsNone(result["paired"][0]["mean_delta"])
        self.assertIsNone(result["variants"][1]["mean"])
        self.assertIsNone(studies._interval([1]))

    def test_reject_over_budget_unsafe_stale_and_failed_preflight(self):
        with patch.object(self.client, "_request") as request:
            with self.assertRaises(ValueError):
                self.submit(repetitions=9)
            with self.assertRaises(ValueError):
                self.submit(seed=2**32 - 1 - 10_000, repetitions=2)
            self.variants[1]["edits"][0]["value"] = 129
            with self.assertRaisesRegex(ValueError, "steps"):
                self.submit()
            self.variants[1]["edits"][0]["value"] = 6
            self.check.return_value = {"ok": False}
            with self.assertRaisesRegex(ValueError, "validation"):
                self.submit()
            self.path.write_bytes(self.raw + b" ")
            with self.assertRaisesRegex(ValueError, "Stale"):
                self.submit()
            with self.assertRaises(ValueError):
                self.client.manage(SID, "resume", 1)
            request.assert_not_called()
        self.graph["nodes"].append(dict(id="bad", type="PythonScript"))
        with self.assertRaises(ValueError):
            studies._prepare(self.graph, self.root)

    def test_revision_checked_and_filtered_events(self):
        self.client.plans[SID] = (None, None, "digest", {})
        detail = dict(study_id=SID, revision=3, status="running", request_digest="digest")
        with patch.object(self.client, "_request", return_value=detail) as request:
            with self.assertRaisesRegex(ValueError, "expected_revision"):
                self.client.manage(SID, "cancel", 2)
            self.client.manage(SID, "cancel", 3)
            request.assert_called_with(f"/{SID}/cancel", {"expected_revision": 3})
            request.side_effect = [
                detail,
                dict(
                    detail, events=[dict(type="queued", ts="now", cursor=4, payload="PRIVATE")], cursor=4
                ),
            ]
            page = self.client.manage(SID, "events", cursor=2)
            self.assertNotIn("PRIVATE", str(page))
            self.assertEqual(page["cursor"], 4)

    def test_cross_export_relabel_preserves_source(self):
        old = studies._node(self.graph, "FlowRLRun")["id"]
        prepared = studies._prepare(self.graph, self.root, "new")
        self.assertTrue(any(e["target"] == "new" for e in prepared["edges"]))
        self.assertFalse(any(e["target"] == old for e in prepared["edges"]))
        self.assertEqual(studies._node(self.graph, "FlowRLRun")["id"], old)
