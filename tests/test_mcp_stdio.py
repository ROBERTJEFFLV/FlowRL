"""Exercise real MCP frames, including optional native verification on temporary copies."""

import json
import os
import sys
import unittest
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def connect(root, *flags):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command="bash",
        args=[str(ROOT / "mcp.sh"), "--graphs", str(root), "--runs", str(root / "runs"), *flags],
        env=dict(os.environ, FLOWRL_MCP_PYTHON=sys.executable),
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        yield session


@unittest.skipUnless(find_spec("mcp"), "Install requirements-mcp.txt for stdio tests")
class StdioTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "runs").mkdir()
        self.graph = "P0.json"
        self.path = self.root / self.graph
        self.raw = (ROOT / "examples/round2/P0.json").read_bytes()
        self.path.write_bytes(self.raw)

    async def call(self, name, **kwargs):
        result = await self.client.call_tool(name, kwargs)
        self.assertFalse(result.isError, result.content)
        self.assertIsInstance(result.structuredContent, dict)
        return result.structuredContent

    async def test_readonly_protocol(self):
        for name, loss in (("base", 2), ("next", 1)):
            run = self.root / "runs" / name
            run.mkdir()
            (run / "report.json").write_text(
                json.dumps(
                    {"status": "completed", "history": [{"loss": loss}], "sample": {"secret": "PRIVATE"}}
                )
            )
        async with connect(self.root) as self.client:
            tools = (await self.client.list_tools()).tools
            self.assertEqual(len(tools), 13)
            self.assertTrue(all(t.annotations.readOnlyHint for t in tools))
            self.assertEqual((await self.call("list_assets"))["items"], ["P0.json"])
            self.assertEqual((await self.call("inspect_graph", graph=self.graph))["node_count"], 11)
            self.assertEqual((await self.call("trace_gradients", run_id="base"))["recorded_edges"], 0)
            self.assertNotIn("PRIVATE", str(await self.call("summarize_run", run_id="base")))
            pair = await self.call("compare_runs", baseline="base", candidate="next")
            self.assertEqual(pair["candidate_minus_baseline"]["last_update"]["loss"], -1)
            self.assertTrue(
                (await self.client.call_tool("inspect_graph", {"graph": "../P0.json"})).isError
            )
            self.assertTrue((await self.client.call_tool("list_assets", {"limit": 1000})).isError)

    async def test_research_permissions_and_proposal(self):
        # Opting in registers the client without opening an HTTP connection.
        with patch.dict(
            os.environ,
            FLOWRL_STUDIES_PORT="8112",
            FLOWRL_STUDIES_TOKEN_FILE=str(self.root / "session.token"),
        ):
            async with connect(self.root, "--allow-studies") as self.client:
                tools = {t.name: t for t in (await self.client.list_tools()).tools}
                self.assertEqual(len(tools), 18)
                self.assertNotIn("promote_candidate", tools)
                self.assertNotIn("apply_patch", tools)
                for name in ("create_study", "manage_study", "evaluate_candidate"):
                    self.assertFalse(tools[name].annotations.readOnlyHint)
                result = await self.call("discover_nodes", query="RLDetach")
                self.assertEqual(result["total"], 1)
                from test_mcp_designer import blank

                plan = await self.call("propose_graph", operations=blank())
                self.assertEqual(plan["node_count"], 11)
                self.assertFalse(plan["written"])
            async with connect(
                self.root, "--allow-studies", "--allow-smoke", "--allow-write"
            ) as self.client:
                tools = {t.name: t for t in (await self.client.list_tools()).tools}
                self.assertEqual(len(tools), 22)
                self.assertTrue(tools["promote_candidate"].annotations.readOnlyHint)
                self.assertFalse(tools["apply_patch"].annotations.readOnlyHint)

    @unittest.skipUnless(os.getenv("FLOWRL_TEST_MCP_NATIVE") == "1", "Requires FlowRL and CodefyUI")
    async def test_native_workflow(self):
        async with connect(self.root, "--allow-write", "--allow-smoke") as self.client:
            self.assertEqual(len((await self.client.list_tools()).tools), 16)
            view = await self.call("inspect_graph", graph=self.graph)
            sampler = next(n for n in view["nodes"] if n["type"] == "RLSample")
            patch = dict(graph=self.graph, edits=[dict(node=sampler["id"], key="steps", value=6)])
            doc = json.loads(self.raw)
            next(e for e in doc["edges"] if e["sourceHandle"] == "vector")["sourceHandle"] = "next"
            (self.root / "invalid.json").write_text(json.dumps(doc))
            bad = await self.call("check_graph", graph="invalid.json")
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["issues"][0]["code"], "flowrl_future")
            plan = await self.call("preview_patch", **patch)
            self.assertEqual(self.path.read_bytes(), self.raw)
            self.assertTrue(plan["check"]["ok"], plan)
            change = await self.call("apply_patch", plan_id=plan["plan_id"])
            self.assertEqual(change["current"], plan["proposed"])
            self.assertNotEqual(self.path.read_bytes(), self.raw)
            await self.call("undo_patch", undo_id=change["undo_id"])
            self.assertEqual(self.path.read_bytes(), self.raw)
            if os.getenv("FLOWRL_TEST_MCP_SMOKE") != "1":
                return
            args = dict(graph=self.graph, revision=view["revision"])
            trial = await self.call("smoke_test", **args)
            self.assertTrue(trial["ok"], trial)
            run = await self.call("smoke_test", mode="train", **args)
            self.assertTrue(run["ok"], run)
            summary = await self.call("summarize_run", run_id=run["run_id"])
            self.assertEqual(summary["last_update"]["optimizer_steps"], 1)
            self.assertGreater(summary["last_update"]["grad_norm"], 0)
            audit = await self.call("trace_gradients", run_id=run["run_id"])
            self.assertGreater(audit["recorded_edges"], 0)
            self.assertEqual(self.path.read_bytes(), self.raw)
