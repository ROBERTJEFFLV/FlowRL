"""The original 13 tools remain available in every default stdio session."""

import asyncio
import shutil
from pathlib import Path

import pytest
from test_mcp_stdio import connect


def test_live_and_write_permissions_are_additive(tmp_path):
    pytest.importorskip("mcp")

    async def check():
        (tmp_path / "runs").mkdir()
        cases = tmp_path / "cases"
        shutil.copytree(Path(__file__).parents[1] / "examples/eval_cases", cases)
        port = ["--canvas-port", "18426"]
        writable = [*port, "--allow-write"]
        async with connect(tmp_path) as client:
            base = {t.name for t in (await client.list_tools()).tools}
            assert len(base) == 19
            assert "preview_eval_layout" in base
            templates = (
                await client.call_tool("list_eval_templates", {})
            ).structuredContent
            assert templates["templates"] and not templates["export_enabled"]
        async with connect(tmp_path, *port) as client:
            live = {t.name for t in (await client.list_tools()).tools}
            assert live == base | {"inspect_current_canvas", "preview_canvas_edit"}
        async with connect(tmp_path, *writable) as client:
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == live | {
                "apply_patch",
                "undo_patch",
                "send_canvas_edit",
            }
            assert {t.name for t in tools if t.annotations.readOnlyHint} == live
        async with connect(tmp_path, "--eval-cases", str(cases)) as client:
            assert {t.name for t in (await client.list_tools()).tools} == base
        async with connect(
            tmp_path, *writable, "--allow-script-read", "--eval-cases", str(cases)
        ) as client:
            catalog = {t.name: t for t in (await client.list_tools()).tools}
            assert set(catalog) == {t.name for t in tools} | {
                "export_eval_layout",
                "read_canvas_script",
            }
            assert not catalog["export_eval_layout"].annotations.readOnlyHint
            assert catalog["read_canvas_script"].annotations.readOnlyHint

    asyncio.run(check())
