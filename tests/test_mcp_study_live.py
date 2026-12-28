"""Opt-in integration with an already running, trusted local CodefyUI queue."""

import asyncio
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from test_mcp_stdio import ROOT, connect


@unittest.skipUnless(os.getenv("FLOWRL_TEST_MCP_STUDIES") == "1", "Requires a live Studies server")
class LiveStudyTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, name, **args):
        result = await self.client.call_tool(name, args)
        self.assertFalse(result.isError, (name, result.content))
        return result.structuredContent

    async def finish(self, request, seeds):
        sid = request["study_id"]
        async with asyncio.timeout(600):
            while True:
                status = await self.call("manage_study", study_id=sid)
                if status["status"] not in ("queued", "running", "cancel_requested"):
                    break
                await asyncio.sleep(1)
        self.assertEqual(status["status"], "succeeded", status)
        row = await self.call("analyze_study", study_id=sid)
        self.assertEqual(len(row["variants"]), 2)
        self.assertTrue(row["paired"][0]["complete"], row)
        self.assertEqual(row["paired"][0]["seeds"], seeds)
        return row

    async def test_live_study(self):
        self.assertTrue(os.environ.get("FLOWRL_STUDIES_PORT"))
        self.assertTrue(os.environ.get("FLOWRL_STUDIES_TOKEN_FILE"))
        # On timeout or uncertain delivery the durable queue can still be writing.
        root = Path(tempfile.mkdtemp(prefix="flowrl-study-"))
        (root / "runs").mkdir()
        raw = (ROOT / "examples/round2/P0.json").read_bytes()
        path = root / "P0.json"
        path.write_bytes(raw)
        try:
            async with connect(root, "--allow-studies", "--allow-write") as self.client:
                view = await self.call("inspect_graph", graph=path.name)
                base = dict(graph=path.name, revision=view["revision"])
                ids = {n.get("kind", n["type"]): n["id"] for n in view["nodes"]}
                await self.parameters(base, ids)
                await self.detach(base, ids)
                self.assertEqual(path.read_bytes(), raw)
        except BaseException as exc:
            exc.add_note(f"Preserved {root}. Check the CodefyUI queue before removing it.")
            raise
        shutil.rmtree(root)

    async def parameters(self, base, ids):
        space = [dict(node=ids["RLOptimize"], key="lr", values=[0.0001, 0.001, 0.003, 0.01])]
        plan = await self.call("suggest_parameters", **base, space=space, count=1)
        first = await self.call(
            "create_study", **base, seed=45, repetitions=2, variants=plan["variants"]
        )
        row = await self.finish(first, [45, 46])
        sid = first["study_id"]
        feedback = await self.call("suggest_parameters", **base, space=space, history=[sid])
        self.assertEqual(feedback["feedback_points"], 2)
        trial = await self.call(
            "evaluate_candidate",
            study_id=sid,
            label=row["variants"][1]["label"],
            seed=103,
            repetitions=2,
        )
        await self.finish(trial, [103, 104])
        review = await self.call("promote_candidate", study_id=trial["study_id"])
        self.assertFalse(review["written"])

    async def detach(self, base, ids):
        def wire(op, src, dst):
            return dict(op=op, source=src, source_handle="out", target=dst, target_handle="x")

        shared, critic = ids["dense"], ids["critic"]
        ops = [
            wire("remove_edge", shared, critic),
            dict(op="add_node", ref="cut", node_type="RLDetach", params={"mode": "detach"}),
            wire("connect", shared, "cut"),
            wire("connect", "cut", critic),
        ]
        candidate = await self.call("propose_graph", **base, operations=ops)
        key = candidate["candidate_id"]
        checked = await self.call("validate_candidate", candidate_id=key)
        self.assertTrue(checked["check"]["ok"], checked)
        variants = [dict(label="original"), dict(label="detach", candidate_id=key)]
        job = await self.call("create_study", **base, seed=21, repetitions=1, variants=variants)
        row = await self.finish(job, [21])
        assets = await self.call("list_assets", kind="runs", limit=50)
        states = []
        for variant in row["variants"]:
            (run,) = [x for x in assets["items"] if x.startswith(variant["report_group"] + "/")]
            report = await self.call("summarize_run", run_id=run)
            self.assertEqual(report["task"]["seed"], 21)
            audit = await self.call("diagnose_gradients", run_id=run, module=shared)
            states.append(
                next(p["state"] for p in audit["paths"] if p["term"] == ids["RLClip"] + ".value")
            )
        self.assertEqual(states, ["nonzero", "no_path"])
        edges = await self.call("trace_gradients", run_id=run, node="cut")
        self.assertGreater(edges["states"].get("无路径", 0), 0)
