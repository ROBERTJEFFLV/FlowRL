"""Headless entry point using the same CodefyUI graph engine as web runs.

CodefyUI 3.5.0 run_graph.py does not forward the document's subgraphs.
Only the argument plumbing differs. No graph translation or separate scheduler.
"""

import argparse
import asyncio
import json
from pathlib import Path
import sys
import os

from app.core.device_utils import (
    graph_settings_device,
    graph_settings_seed,
    resolve_device,
)
from app.core.execution_context import ExecutionContext
from app.core.graph_engine import build_preset_fallback, execute_graph, validate_graph
from app.core.graph_storage import load_graph_document
from app.core.runtime import initialize_runtime
from app.core.secret_params import split_graph_secrets
from app.core.seeding import seed_rngs


def check(doc):
    kwargs = dict(
        preset_fallback=build_preset_fallback(doc.get("presets", [])),
        subgraphs=doc.get("subgraphs", []),
    )
    errors = validate_graph(doc["nodes"], doc["edges"], **kwargs)
    if errors:
        raise ValueError("\n".join(map(str, errors)))
    return kwargs


async def execute(doc):
    kwargs = check(doc)
    # The native host owns its own simulation and policy devices. A recipe
    # contains no tensors and must not initialize a device or seed this process.
    kinds = {node["type"] for node in doc["nodes"]}
    if "InstinctRun" in kinds:
        from flowrl_instinct.recipe import SPECS

        if kinds <= {"Start", "ILRecipe", "InstinctRun", *SPECS}:
            return await execute_graph(doc["nodes"], doc["edges"], context=ExecutionContext(), **kwargs)
    seed = graph_settings_seed(doc)
    if seed is not None:
        seed_rngs(seed)
    # Retain the upstream settings for ordinary supervised graphs. For FlowRL,
    # use the selected runtime device even when loading an old CPU template.
    requested = graph_settings_device(doc) or "cpu"
    if any(
        n.get("type") == "FlowRLRun"
        for section in [doc, *doc.get("subgraphs", [])]
        for n in section["nodes"]
    ):
        requested = os.environ.get("FLOWRL_DEVICE", requested)
        from flowrl.hardware import check_device

        requested = check_device(requested)["device"]
    context = ExecutionContext(device=resolve_device(requested), seed=seed)
    # GUI runs already keep a scrubbed graph in CodefyUI's RunStore. In a CLI
    # run, attach the same native document to each completed FlowRL experiment.
    scrubbed, _ = split_graph_secrets(doc, unknown_types_as_secret=True)
    context.flowrl_snapshot = json.dumps(scrubbed, indent=2, ensure_ascii=False)
    return await execute_graph(doc["nodes"], doc["edges"], context=context, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path)
    group.add_argument("--agent-check", type=Path, help="Read-only static review, JSON output")
    group.add_argument("--validate", type=Path, nargs="+")
    args = parser.parse_args()
    initialize_runtime()
    if args.agent_check:
        from codefy.agent_check import agent_check

        result = agent_check(load_graph_document(args.agent_check))
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        sys.exit(0 if result["ok"] else 1)
    if args.validate:
        for path in args.validate:
            check(load_graph_document(path))
            print(f"OK  {path}")
    else:
        doc = load_graph_document(args.run)
        outputs = asyncio.run(execute(doc))
        sinks = {node["id"] for node in doc["nodes"] if node["type"] == "InstinctRun"}
        for key, result in outputs.items():
            if key in sinks and "plan" in result:
                print(json.dumps(result["plan"], ensure_ascii=False))
            if "summary" in result and "sample" in result:
                print(f"{key}  {result.get('__log__', '')}", file=sys.stderr)
