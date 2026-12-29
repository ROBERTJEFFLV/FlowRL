"""Registration, compiler and native static checks only. No environment is created."""

from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("app.core.node_registry", reason="requires CodefyUI")
from app.core.graph_engine import validate_graph
from app.core.node_base import ParamType
from app.core.node_registry import registry
from app.nodes.control.start_node import StartNode
from fastapi import HTTPException

from codefy.agent_check import agent_check
from codefy.architecture_source import SourceRequest, registered_source
from flowrl_instinct.recipe import SPECS, RecipeError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    monkeypatch.setenv("FLOWRL_EDITOR", "1")
    monkeypatch.setattr(registry, "_nodes", {})
    registry.register(StartNode)
    registry.discover(ROOT / "codefy/nodes", "codefy.nodes", plugin_id=None)
    assert {"ILRecipe", *SPECS, "InstinctRun"} <= registry.nodes.keys()


def chain(*overrides, preset="V0", text=""):
    # A detached data fixture for validate_graph; never submitted to a project.
    nodes = [{"id": "start", "type": "Start", "data": {"params": {}}}]
    edges = []
    steps = [
        ("ILRecipe", {"preset": preset, "yaml_text": text}),
        *overrides,
        ("InstinctRun", {}),
    ]
    for index, (kind, params) in enumerate(steps):
        key = f"n{index}"
        edges.append(
            {
                "source": nodes[-1]["id"],
                "sourceHandle": "recipe" if index else "trigger",
                "target": key,
                "targetHandle": "recipe" if index else "__trigger",
                "type": "data" if index else "trigger",
            }
        )
        nodes.append({"id": key, "type": kind, "data": {"params": params}})
    return {"nodes": nodes, "edges": edges}


def test_fields_and_sources_track_real_declarations(monkeypatch):
    for kind in ("ILRecipe", *SPECS, "InstinctRun"):
        cls = registry.get(kind)
        assert cls.cacheable is False
        if kind in SPECS:
            assert [p.name for p in cls.define_inputs()] == ["recipe"]
            assert [p.name for p in cls.define_outputs()] == ["recipe"]
            fields = {p.name: p for p in cls.define_params()}
            assert fields.keys() == SPECS[kind].keys()
            for name, spec in SPECS[kind].items():
                param = fields[name]
                if isinstance(spec, tuple):
                    assert (
                        param.param_type == ParamType.SELECT
                        and tuple(param.options) == spec
                    )
                else:
                    assert param.param_type == ParamType.STRING
                assert param.default == "inherit"
        monkeypatch.setattr(
            cls, "__init__", lambda *_: pytest.fail("source instantiated node")
        )
        sections = registered_source(SourceRequest(node_type=kind))["sections"]
        assert "def execute(" in sections[0]["code"]
        assert kind in sections[1]["code"]
        if kind in SPECS:
            assert all(field in sections[1]["code"] for field in SPECS[kind])
        for section in sections:
            lines = (ROOT / section["path"]).read_text(encoding="utf-8").splitlines()
            code = section["code"].splitlines()
            start = section["line"] - 1
            assert code and lines[start : start + len(code)] == code
        with pytest.raises(HTTPException, match="invalid_variant"):
            registered_source(SourceRequest(node_type=kind, variant="../unknown"))


def test_recipe_overrides_are_immutable_and_plan_roundtrips():
    load = registry.get("ILRecipe")()
    runtime = registry.get("ILRuntime")()
    run = registry.get("InstinctRun")()
    base = load.execute({}, {"yaml_text": "runtime:\n  seed: 7\n"})
    before = deepcopy(base)
    changed = runtime.execute(base, {"seed": "23"})
    inherited = runtime.execute(base, {"seed": "inherit"})
    result = run.execute(changed, {})
    assert result["plan"]["config"]["runtime"]["seed"] == 23
    assert not result["plan"]["executed"]
    assert run.execute(load.execute({}, {"yaml_text": result["yaml"]}), {}) == result
    assert run.execute(inherited, {}) == run.execute(base, {})
    assert base == before
    with pytest.raises(RecipeError):
        run.execute({"recipe": {"yaml_text": ""}}, {})


@pytest.mark.parametrize(
    ("doc", "code", "modules"),
    [
        (
            chain(("ILController", {"control": "angular_rate"})),
            "control",
            ["ILModel", "ILController"],
        ),
        (
            chain(("ILEnv", {"differentiable": "false"}), preset="V7"),
            "gradient",
            ["ILEnv", "ILAlgorithm"],
        ),
        (chain(("ILRuntime", {"steps": "0"})), "field", ["ILRuntime"]),
        (chain(text="runtime: {seed: 1, seed: 2}"), "yaml", ["ILRecipe"]),
    ],
)
def test_one_diagnostic_matches_agent_and_editor(doc, code, modules, monkeypatch):
    for name in ("ILRecipe", *SPECS, "InstinctRun"):
        monkeypatch.setattr(
            registry.get(name), "execute", lambda *_: pytest.fail("executed")
        )
    before = deepcopy(doc)
    (error,) = validate_graph(**doc)
    assert error.code == "flowrl_instinct_" + code
    (issue,) = agent_check(doc)["issues"]
    assert issue["code"] == error.code and issue["target"] == error.node_id
    assert issue["detail"] and issue["suggestion"]
    assert set(modules) <= set(issue["modules"])
    assert doc == before


@pytest.mark.parametrize("preset", ["V0", "V4", "V7"])
def test_disconnected_chain_and_bypassed_override_do_not_affect_plan(preset):
    doc = chain(("ILRuntime", {"steps": "0"}), preset=preset)
    doc["nodes"][2]["data"]["bypassed"] = True
    assert validate_graph(**doc) == []
    doc = chain(preset=preset)
    doc["nodes"].append(
        {"id": "orphan", "type": "ILRecipe", "data": {"params": {"yaml_text": "bad"}}}
    )
    assert agent_check(doc)["ok"]


def test_any_port_from_non_recipe_node_cannot_supply_recipe():
    doc = chain()
    doc["nodes"][1]["type"] = "FlowRLEnv"
    doc["nodes"][1]["data"]["params"] = {}
    doc["edges"][1]["sourceHandle"] = "env"
    (error,) = validate_graph(**doc)
    assert error.code == "flowrl_instinct_source"
    assert error.params["source_port"] == "env"


def test_sink_never_accepts_foreign_batches_or_implicit_runtime(monkeypatch):
    from flowrl_instinct import runtime

    load = registry.get("ILRecipe")()
    run = registry.get("InstinctRun")()
    original = load.execute({}, {"preset": "V7"})
    for field in ("checkpoint", "fixed_batch"):
        with pytest.raises(ValueError):
            run.execute(original, {field: "never-read"})
    with pytest.raises(runtime.RunError):
        run.execute(original, {"mode": "validate"})
    seen = []

    def fake(plan, mode, *, cancelled):
        seen.append((mode, cancelled()))
        return plan

    monkeypatch.setattr(runtime, "run_plan", fake)
    from types import SimpleNamespace

    run.execute(
        original, {"mode": "preview"}, context=SimpleNamespace(should_stop=lambda: True)
    )
    assert seen == [("preview", True)]


@pytest.mark.parametrize("kind", ["FlowRLRun", "InstinctRun"])
def test_cli_reports_completed_outputs_without_calling_a_runtime(
    monkeypatch, capsys, kind
):
    import runpy
    import sys
    import app.core.graph_storage as storage
    import app.core.runtime as host

    # Only exercise the CLI's reporting branch with in-memory results.
    monkeypatch.setattr(sys, "argv", ["runner", "--run", "unused"])
    monkeypatch.setattr(host, "initialize_runtime", lambda: None)
    monkeypatch.setattr(
        storage,
        "load_graph_document",
        lambda _: {"nodes": [{"id": "job", "type": kind}]},
    )

    def report(coro):
        coro.close()
        return {
            "job": {"plan": {"stage": "plan"}}
            if kind == "InstinctRun"
            else {"summary": {}, "sample": {}, "__log__": "ordinary"}
        }

    monkeypatch.setattr("asyncio.run", report)
    runpy.run_module("codefy.runner", run_name="__main__")
    output = capsys.readouterr()
    if kind == "InstinctRun":
        assert '"stage": "plan"' in output.out
    else:
        assert "ordinary" in output.err


@pytest.mark.parametrize("idx", [1, -1])
@pytest.mark.parametrize("key", ["fixed_batch", "checkpoint"])
def test_foreign_artifacts_rejected_during_static_check(idx, key):
    doc = chain()
    doc["nodes"][idx]["data"]["params"][key] = "unused"
    result = agent_check(doc)
    assert not result["ok"]
    assert result["issues"][0]["code"] == "flowrl_instinct_field"
