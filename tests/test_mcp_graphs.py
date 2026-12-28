"""FlowRL MCP graph inspection and preview on repository exports."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from flowrl_mcp.graphs import check_document, inspect_graph, preview

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "codefy/graphs/01_preview.json"
NESTED = ROOT / "codefy/graphs/02_mujoco.json"
P0 = ROOT / "examples/round2/P0.json"


def edit(node, key, value):
    return dict(node=node, key=key, value=value)


class GraphTests(unittest.TestCase):
    def test_inspect_exports_and_page_links(self):
        for source in (ROOT / "examples/20261228").glob("*.json"):
            with self.subTest(source=source.name):
                inspect_graph(json.loads(source.read_bytes()))
        graph = json.loads(P0.read_bytes())
        page = inspect_graph(graph, limit=2)
        self.assertEqual(page["nodes"][1]["env_id"], "CartPole-v1")
        self.assertEqual(page["next_offset"], 2)
        self.assertEqual(len(page["links"]), 2)
        self.assertEqual(inspect_graph(graph, offset=2)["nodes"][0]["type"], "FlowRLRun")
        rows = {r["kind"]: r for r in inspect_graph(graph)["nodes"] if "kind" in r}
        self.assertNotIn("width", rows["actor"]["editable"])
        shared = rows["dense"]["id"]
        links = inspect_graph(graph, shared)["links"]
        self.assertTrue(links)
        self.assertTrue(all(shared in (a, b) for a, _, b, _ in links))

    def test_allowlist_redacts_scripts_and_strings(self):
        graph = json.loads(LEGACY.read_bytes())
        graph["nodes"].append(
            dict(
                id="script",
                type="PythonScript",
                data=dict(params=dict(code="PRIVATE", lr=1, api_key="PRIVATE")),
            )
        )
        for n in graph["nodes"]:
            if n["id"] == "run":
                n["data"]["params"]["fixed_batch"] = "/PRIVATE"
            if n["id"] == "ppo":
                n["data"]["params"]["lr"] = "PRIVATE"
        view = inspect_graph(graph)
        self.assertEqual(view["flags"], ["custom_code", "fixed_batch"])
        self.assertNotIn("PRIVATE", json.dumps(view))
        for change in [edit("script", "lr", 0.1), edit("ppo", "lr", 0.1)]:
            with self.assertRaises(ValueError):
                preview(json.dumps(graph).encode(), [change])

    def test_minimal_legacy_patch_and_rejections(self):
        raw = LEGACY.read_bytes()
        out = io.StringIO()
        change = edit("ppo", "steps", 256)
        with redirect_stdout(out):
            body, changes = preview(raw, [change])
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(body, raw.replace(b'"steps": 128', b'"steps": 256', 1))
        self.assertEqual(changes, [dict(node="ppo", key="steps", old=128, new=256)])
        for invalid in (
            [],
            [change, change],
            [change] * 17,
            [edit("ppo", "lr", 0)],
            [edit("ppo", "lr", float("nan"))],
            [edit("ppo", "steps", True)],
            [edit("ppo", "steps", 5.1)],
            [edit("ppo", "steps", 0)],
            [edit("ppo", "gamma", 0.99)],
            [edit("run", "mode", "train")],
            [edit("run", "output", "../")],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                preview(raw, invalid)

    def test_explicit_sampler_optimizer_and_freeze(self):
        raw = P0.read_bytes()
        nodes = {n["type"]: n["id"] for n in json.loads(raw)["nodes"]}
        edits = [
            edit(nodes["RLSample"], "steps", 16),
            edit(nodes["RLOptimize"], "lr", 0.0002),
            edit(nodes["RLLayer"], "freeze", True),
        ]
        body, changes = preview(raw, edits)
        self.assertEqual([c["new"] for c in changes], [16, 0.0002, True])
        view = inspect_graph(json.loads(body), nodes["RLSample"])
        self.assertEqual(view["nodes"][0]["editable"]["steps"], 16)
        with self.assertRaises(ValueError):
            preview(raw, [edit(nodes["RLLayer"], "freeze", 1)])

    def test_shared_linear_is_excluded(self):
        raw = NESTED.read_bytes()
        graph = json.loads(raw)
        path = "networks/actor/h1"
        edits = [edit(path, "out_features", 32), edit("networks/actor/h2", "in_features", 32)]
        out = io.StringIO()
        with redirect_stdout(out):
            body, _ = preview(raw, edits)
        self.assertEqual(out.getvalue(), "")
        (row,) = inspect_graph(json.loads(body), path)["nodes"]
        self.assertEqual(row["editable"], dict(in_features=5, out_features=32))
        graph["nodes"].append(dict(id="copy", type="subgraph:networks"))
        self.assertNotIn(path, [n["id"] for n in inspect_graph(graph)["nodes"]])
        with self.assertRaises(ValueError):
            preview(json.dumps(graph).encode(), edits)

    def test_reject_invalid_document(self):
        for doc in (
            None,
            {},
            dict(nodes=[], edges=["invalid"]),
            dict(nodes=[dict(id="n", type="RLInput")] * 2, edges=[]),
            dict(nodes=[dict(id="n", type="x" * 257)], edges=[]),
        ):
            with self.assertRaises(ValueError):
                check_document(doc)
