"""Offline synthetic layout tests, including the actual stdio schema."""

import asyncio
import json
from importlib.util import find_spec
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pydantic import TypeAdapter
from test_mcp_stdio import connect

from flowrl_mcp import eval_layout as ev

RADIAL = {"mode": "radial", "center": [10, 0, 2], "radius": 4, "count": 4}
PARALLEL = {
    "mode": "parallel",
    "start": [4, 0, 2],
    "goal": [16, 0, 2],
    "spacing": 2,
    "count": 3,
}
KEEP = {"mode": "keep", "duration_s": 120}


def tools_for(root, write=True):
    tools = {}

    def tool(**flags):
        def register(fn):
            tools[fn.__name__] = fn
            return fn

        return register

    ev.register(tool, root, write=write)
    return tools


class LayoutTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name)
        self.root = shutil.copytree(ev.EXAMPLES, self.temp / "cases")
        self.data = self.root / "straight" / "scenario.json"
        self.world = self.data.with_name("world.xml")
        self.base = json.loads(self.data.read_bytes())
        self.tools = tools_for(self.root)
        self.export = self.tools["export_eval_layout"]

    def preview(self, layout):
        return self.tools["preview_eval_layout"](
            "straight", TypeAdapter(ev.Layout).validate_python(layout)
        )

    def test_radial_parallel_keep_and_export(self):
        before = self.data.read_bytes()
        p = self.preview(RADIAL)
        self.assertEqual(
            [c["waypoints"][0] for c in p["cases"]],
            [[14, 0, 2], [10, 4, 2], [6, 0, 2], [10, -4, 2]],
        )
        for case in p["cases"]:
            self.assertEqual(case["waypoints"][1], RADIAL["center"])
            self.assertEqual({**case, "waypoints": self.base["waypoints"]}, self.base)
        p = self.preview(PARALLEL)
        self.assertEqual(
            [c["waypoints"] for c in p["cases"]],
            [[[4, y, 2], [16, y, 2]] for y in (-2, 0, 2)],
        )
        self.assertEqual(
            self.preview(KEEP)["cases"], [{**self.base, "duration_s": 120}]
        )
        self.assertEqual(
            self.preview({"mode": "keep", "speed_m_s": 1.5})["cases"],
            [{**self.base, "speed_m_s": 1.5}],
        )
        self.assertEqual(list(self.root.iterdir()), [self.root / "straight"])
        result = self.export(p["plan_id"], "parallel")
        self.assertEqual(result["scope"], "independent_single_agent")
        for i, case in enumerate(p["cases"], 1):
            folder = self.root / "parallel" / f"case-{i:03d}"
            self.assertEqual(json.loads((folder / "scenario.json").read_bytes()), case)
            self.assertEqual(
                (folder / "world.xml").read_bytes(), self.world.read_bytes()
            )
        self.assertEqual(self.data.read_bytes(), before)
        with self.assertRaises(ValueError):
            self.export(p["plan_id"], "another")

    def test_no_guessing_and_no_rule_changes(self):
        for option in (
            {"mode": "keep"},
            {"mode": "radial", "center": [1, 2, 3]},
            {**KEEP, "duration_s": True},
            {**KEEP, "scoring": {"new": 1}},
            {**KEEP, "speed_m_s": float("inf")},
            {**PARALLEL, "spacing": 0},
            {**PARALLEL, "goal": PARALLEL["start"]},
            {**PARALLEL, "count": 65},
            {**PARALLEL, "spacing": 12},
            {**RADIAL, "radius": 0},
            {**RADIAL, "radius": 1e-20},
            {**RADIAL, "radius": 12},
            {**RADIAL, "count": True},
            {**RADIAL, "replace_waypoints": 1},
            {**RADIAL, "center": [0, 0]},
            {**RADIAL, "center": [10, 0, 8]},
            {**RADIAL, "duration_s": 120},
        ):
            with self.subTest(option=option), self.assertRaises(ValueError):
                self.preview(option)
        self.base["scoring"]["new"] = 1
        self.data.write_text(json.dumps(self.base))
        with self.assertRaisesRegex(ValueError, "评分"):
            self.preview(KEEP)

    def test_waypoint_consent(self):
        self.base["waypoints"].insert(1, [11, 4, 2])
        self.data.write_text(json.dumps(self.base))
        self.assertEqual(
            self.preview(KEEP)["cases"][0]["waypoints"], self.base["waypoints"]
        )
        for layout in (RADIAL, PARALLEL):
            with self.assertRaisesRegex(ValueError, "replace_waypoints"):
                self.preview(layout)
            self.assertTrue(
                self.preview({**layout, "replace_waypoints": True})["cases"]
            )

    def test_both_files_invalidate_and_never_overwrite(self):
        for path in (self.data, self.world):
            plan = self.preview(KEEP)
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "变化"):
                self.export(plan["plan_id"], "stale")
            self.assertFalse((self.root / "stale").exists())
        (self.root / "empty").mkdir()
        (self.root / "alias").symlink_to(self.temp)
        for name in ("straight", "empty", "alias", "../outside", "/absolute", "a/b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.export(self.preview(RADIAL)["plan_id"], name)
        self.assertFalse((self.temp / "outside").exists())
        self.assertEqual(json.loads(self.data.read_bytes()), self.base)
        self.assertFalse(list((self.root / "empty").iterdir()))

    def test_alias_and_malformed_templates(self):
        for unsafe in (
            b"<!DOCTYPE world><world/>",
            b'<world><include file="external"/></world>',
            b"<world>",
        ):
            self.world.write_bytes(unsafe)
            with self.assertRaises(ValueError):
                self.preview(KEEP)
        self.world.unlink()
        self.world.symlink_to(ev.EXAMPLES / "straight/world.xml")
        with self.assertRaises(ValueError):
            self.preview(KEEP)
        with self.assertRaises(ValueError):
            self.tools["preview_eval_layout"]("../cases", ev.Keep(**KEEP))
        self.assertFalse(self.tools["list_eval_templates"]()["templates"])

    def test_concurrent_export_and_failure_cleanup(self):
        def attempt(token):
            try:
                self.export(token, "results")
                return True
            except ValueError:
                return False

        ids = [self.preview(RADIAL)["plan_id"] for _ in range(2)]
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(sum(pool.map(attempt, ids + ids)), 1)
        self.assertEqual(len(list((self.root / "results").iterdir())), 4)
        original = Path.open

        def fail(path, mode="r", *a, **kw):
            if mode == "xb" and path.name == "world.xml":
                raise OSError("test")
            return original(path, mode, *a, **kw)

        with patch.object(Path, "open", fail), self.assertRaises(OSError):
            self.export(self.preview(RADIAL)["plan_id"], "partial")
        self.assertFalse((self.root / "partial").exists())

    def test_readonly(self):
        for tools in (tools_for(None), tools_for(self.root, False)):
            listing = tools["list_eval_templates"]()
            self.assertFalse(listing["export_enabled"])
            self.assertEqual(listing["templates"][0]["template_id"], "straight")
            self.assertNotIn("export_eval_layout", tools)
            p = tools["preview_eval_layout"]("straight", ev.Radial(**RADIAL))
            self.assertNotIn("plan_id", p)

    def test_stdio(self):
        if not find_spec("mcp"):
            self.skipTest("Install requirements-mcp.txt for stdio tests")
        (self.temp / "runs").mkdir()

        async def exercise():
            async with connect(
                self.temp, "--eval-cases", str(self.root), "--allow-write"
            ) as client:
                tools = {t.name: t for t in (await client.list_tools()).tools}
                self.assertFalse(tools["export_eval_layout"].annotations.readOnlyHint)
                self.assertTrue(tools["preview_eval_layout"].annotations.readOnlyHint)
                args = {"template_id": "straight", "layout": RADIAL}
                preview = await client.call_tool("preview_eval_layout", args)
                self.assertFalse(preview.isError)
                export = await client.call_tool(
                    "export_eval_layout",
                    {
                        "plan_id": preview.structuredContent["plan_id"],
                        "output_name": "via-mcp",
                    },
                )
                self.assertEqual(export.structuredContent["count"], 4)
                for bad in (
                    {**args, "layout": {**RADIAL, "scoring": 1}},
                    {**args, "scoring": {"on_collision": "continue"}},
                    {**args, "layout": {"mode": "parallel"}},
                ):
                    self.assertTrue(
                        (await client.call_tool("preview_eval_layout", bad)).isError
                    )

        asyncio.run(exercise())
