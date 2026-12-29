"""Only synthetic catalogues and read-only MCP clients, with no rollout."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_mcp_stdio import connect

from flowrl.env_snapshot import write_snapshot
from flowrl_mcp import environment
from flowrl_mcp.workspace import Workspace

KEY = "provider/clearance"


def _samples(root):
    import torch

    for key in ("tiny", "set/next"):
        run = root / key
        run.mkdir(parents=True)
        write_snapshot(
            run,
            {
                KEY: torch.tensor([0.0, 2.0, 4.0]),
                "provider/speed": torch.full((3,), 11.0),
            },
            {
                KEY: {"unit": "m", "reward_allowed": True},
                "provider/speed": {"unit": "m/s", "reward_allowed": False},
            },
        )


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "runs"
    python = os.getenv("FLOWRL_PYTHON", sys.executable)
    if os.path.abspath(python) == os.path.abspath(sys.executable):
        _samples(root)
    else:
        # Keep Torch out of the lightweight SDK environment. Only the trusted
        # project interpreter creates these synthetic numeric snapshots.
        subprocess.run(
            [
                python,
                "-c",
                "import sys; from pathlib import Path; sys.path.insert(0,'tests'); "
                "from test_mcp_environment import _samples; _samples(Path(sys.argv[1]))",
                str(root),
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            timeout=45,
        )
    return Workspace(tmp_path, root)


def test_list_page_read_and_metadata_are_separate(folder):
    first = environment.snapshots(folder, limit=1)
    assert (
        first["total"] == 2 and first["next_offset"] == 1 and first["items"] == ["tiny"]
    )
    assert environment.snapshots(folder, 1)["items"] == ["set/next"]
    page = environment.variables(folder, "tiny", name="clear")
    assert page["total"] == 1 and page["variables"][0]["name"] == KEY
    assert environment.read(folder, "set/next", KEY, 1, 1)["values"] == [2.0]
    for key in (
        "../tiny",
        "tiny/../tiny",
        "/tiny",
        "set//next",
        "tiny/environment.json",
    ):
        with pytest.raises(ValueError):
            environment.variables(folder, key)
    (folder.run_dir / "unsafe").symlink_to(folder.run_dir / "tiny")
    assert environment.snapshots(folder)["total"] == 2
    with pytest.raises(ValueError):
        environment.read(folder, "unsafe", KEY)
    (folder.run_dir / "tiny/environment.bin").write_bytes(b"")
    with pytest.raises(ValueError):
        environment.read(folder, "tiny", KEY)
    with pytest.raises(ValueError):
        environment.metadata(folder, "tiny")


def test_canvas_receives_no_paths_values_or_unrelated_fields(folder):
    def inspect():
        return {
            "canvas_id": "c",
            "revision": 4,
            "nodes": [
                {
                    "id": "r",
                    "type": "FlowRLReward",
                    "reward_terms": [{"name": "gap", "source": KEY, "weight": -1}],
                }
            ],
        }

    c = SimpleNamespace(inspect=inspect)
    op = {
        "op": "multiply_field",
        "node_id": "r",
        "field": "reward_terms.gap.weight",
        "factor": 2,
    }
    request = environment.for_canvas(folder, c, "c", 4, [op], "tiny")
    for source in ("provider/missing", "provider/speed"):
        bad = {
            "op": "set_params",
            "node_id": "r",
            "params": {
                "reward_terms": [{"name": "bad", "source": source, "weight": 1}]
            },
        }
        with pytest.raises(ValueError):
            environment.for_canvas(folder, c, "c", 4, [op, bad], "tiny")
    assert "metadata" not in op
    assert request[0]["metadata"] == {
        KEY: {
            "shape": [3],
            "unit": "m",
            "reward_allowed": True,
            "available": True,
            "nonfinite_count": 0,
            "missing_count": 0,
        }
    }
    with pytest.raises(ValueError):
        environment.for_canvas(folder, c, "c", 4, request, None)
    with pytest.raises(ValueError):
        environment.for_canvas(folder, c, "c", 5, [op], "tiny")
    with pytest.raises(ValueError):
        environment.for_canvas(None, c, "c", 4, [op], "tiny")
    added = [
        {"op": "add_node", "node_type": "FlowRLReward", "ref": "x"},
        {
            "op": "reward_edit",
            "node_id": "x",
            "edits": [{"action": "add", "name": "g", "weight": 2.0, "source": KEY}],
        },
    ]
    request = environment.for_canvas(folder, c, "c", 4, added, "tiny")
    assert list(request[-1]["metadata"]) == [KEY]


def test_opt_in_real_stdio(folder):
    pytest.importorskip("mcp")

    async def run():
        async with connect(folder.graph_dir, "--environment-data") as reader:
            tools = {t.name: t for t in (await reader.list_tools()).tools}
            assert len(tools) == 19 and all(
                t.annotations.readOnlyHint for t in tools.values()
            )
            assert "apply_patch" not in tools
            result = await reader.call_tool(
                "list_environment_snapshots", {"offset": 0, "limit": 1}
            )
            assert result.structuredContent["total"] == 2
            result = await reader.call_tool(
                "list_environment_variables", {"run_id": "tiny", "name": "clear"}
            )
            assert result.structuredContent["variables"][0]["unit"] == "m"
            result = await reader.call_tool(
                "read_environment_variable",
                {"run_id": "tiny", "name": KEY, "offset": 0, "limit": 2},
            )
            assert result.structuredContent["values"] == [0.0, 2.0]
            for invalid in [
                {"name": KEY, "limit": 1025},
                {"name": "missing"},
                {"name": KEY, "offset": -1},
            ]:
                assert (
                    await reader.call_tool(
                        "read_environment_variable", {"run_id": "tiny", **invalid}
                    )
                ).isError

    asyncio.run(run())
