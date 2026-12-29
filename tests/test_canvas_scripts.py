"""Native policy, dynamic script metadata and opaque old source in live proposals."""

from copy import deepcopy

import pytest

from flowrl_mcp.canvas_plan import PlanError, plan
from flowrl_mcp.canvas_schema import CanvasSnapshot
from flowrl_mcp.canvas_scripts import PORT_TYPES
from flowrl_mcp.graphs import MODULE_ROLES

policy = pytest.importorskip("app.core.script_policy", reason="requires the native editor")
from app.core.node_base import DataType

ONE = """def run(inputs, params):
    # PRIVATE_MARKER
    return {'out1': 1, 'out2': 2}
"""
TWO = """def run(inputs, params):
    def f(a):
        return a * inputs['in1']
    return {'out1': f}
"""


def snapshot(restore=False):
    base = {
        "revision": 1,
        "saved_revision": None,
        "unsaved": True,
        "nodes": [],
        "edges": [],
        "module_roles": list(MODULE_ROLES),
        "modules": [],
    }
    if restore:
        base["nodes"] = [
            {
                "id": "s",
                "type": "PythonScript",
                "module": "frontend",
                "module_override": None,
                "inputs": [{"name": "in1", "data_type": "TENSOR"}],
                "outputs": [{"name": "out1", "data_type": "ANY"}],
            }
        ]
        base["modules"] = [{"id": "frontend", "nodes": ["s"], "incoming": [], "outgoing": []}]
    return CanvasSnapshot.model_validate(base)


def script(ref="s", code=ONE, **params):
    return {
        "op": "add_node",
        "node_type": "PythonScript",
        "ref": ref,
        "params": {"code": code, **params},
    }


def wire(a, out, b, inp):
    return {"op": "connect", "source": a, "source_handle": out, "target": b, "target_handle": inp}


def edit(**params):
    return {"op": "set_params", "node_id": "s", "params": params}


def pair():
    return [
        script(output_ports=2, output_types=["scalar", "SCALAR"]),
        script("t", TWO, input_types="SCALAR"),
        wire("s", "out2", "t", "in1"),
        {"op": "add_node", "node_type": "RLFunction", "ref": "fn"},
        wire("t", "out1", "fn", "fn"),
        {"op": "add_node", "node_type": "RLInput", "ref": "obs"},
        wire("obs", "vector", "fn", "a"),
    ]


def test_script_metadata_matches_native_and_batch_is_private(monkeypatch, capsys, caplog):
    assert set(PORT_TYPES) == {item.value for item in DataType if item != DataType.TRIGGER}
    validated = []
    original = policy.validate_script_source

    def validate(code):
        validated.append(code)
        original(code)

    monkeypatch.setattr(policy, "validate_script_source", validate)
    request = pair()
    before = deepcopy(request)
    response = plan(snapshot(), request)
    assert request == before and validated == [ONE, TWO]
    assert response["operations"][0]["params"] == {
        "code": ONE,
        "output_ports": 2,
        "output_types": "SCALAR,SCALAR",
    }
    assert response["operations"][4] == wire("t", "out1", "fn", "fn")
    assert response["operations"][6] == wire("obs", "vector", "fn", "a")
    assert "PRIVATE_MARKER" not in repr(
        (response["diff"], response["warnings"], caplog.text, capsys.readouterr())
    )


def test_full_replacement_and_port_only_edit_never_need_old_source(monkeypatch):
    source = snapshot(restore=True)
    before = deepcopy(source)
    replacement = plan(source, [edit(code=ONE)])
    assert replacement["operations"] == [edit(code=ONE)]

    def unexpected(*_args):
        pytest.fail("port-only edits must not read or evaluate source")

    monkeypatch.setattr(policy, "validate_script_source", unexpected)
    output = plan(source, [edit(input_ports=3, input_types="SCALAR, IMAGE"), edit(output_ports=2)])
    assert output["operations"] == [
        edit(input_ports=3, input_types="SCALAR,IMAGE,IMAGE"),
        edit(output_ports=2, output_types="ANY,ANY"),
    ]
    assert source == before


def test_shrink_requires_removing_exact_wire_beforehand():
    batch = pair()
    remove = batch[2] | {"op": "remove_edge"}
    with pytest.raises(PlanError, match="remove_edge"):
        plan(snapshot(), batch + [edit(output_ports=1), remove])
    result = plan(snapshot(), batch + [remove, edit(output_ports=1)])
    assert result["operations"][-1] == edit(output_ports=1, output_types="SCALAR")
    with pytest.raises(PlanError, match="类型不兼容"):
        plan(snapshot(), batch + [edit(output_types="SCALAR,MODEL")])


@pytest.mark.parametrize(
    "code",
    [
        "",
        "def run(inputs): return 1",
        "def run(params, inputs): return 1",
        "def run(inputs, params, *args): return 1",
        "async def run(inputs, params): return 1",
        "def run(inputs, params): return 1\nrun = None",
        "def other(inputs, params): return 1",
        ONE + ONE,
        "def run(inputs, params):\n  import os\n  return 1",
        "def run(inputs, params)\n  return 1",
    ],
)
def test_bad_script_is_not_echoed(code, caplog, capsys):
    with pytest.raises(PlanError) as failure:
        plan(snapshot(), [script(code=code + "\n# PRIVATE_MARKER")])
    assert "PRIVATE_MARKER" not in repr((failure.value, caplog.text, capsys.readouterr()))


@pytest.mark.parametrize(
    "params",
    [
        {"input_ports": 0},
        {"input_ports": True},
        {"output_ports": 1.5},
        {"output_ports": 9},
        {"input_types": "TRIGGER"},
        {"output_types": ["ANY", "TENSOR"]},
        {"input_types": []},
        {"input_types": "unknown"},
        {"output_types": "ANY,"},
        {"output_types": "ANY", "extra": 1},
    ],
)
def test_strict_port_params(params):
    with pytest.raises(PlanError):
        plan(snapshot(), [script(**params)])


def test_only_verified_function_ports_and_no_script_evaluation():
    code = "raise ValueError('PRIVATE_MARKER')\ndef run(inputs, params):\n    return 1"
    assert plan(snapshot(), [script(code=code)])["operations"] == [script(code=code)]
    with pytest.raises(PlanError, match="端口不存在"):
        plan(snapshot(), pair()[:2] + [wire("s", "out2", "t", "in2")])
    with pytest.raises(PlanError, match="局部函数"):
        plan(snapshot(), pair()[:4] + [wire("s", "out1", "fn", "fn")])


def test_runtime_policy_exception_cannot_escape_as_source(monkeypatch, caplog, capsys):
    def fail(code):
        raise policy.ScriptPolicyError(code)

    monkeypatch.setattr(policy, "validate_script_source", fail)
    with pytest.raises(PlanError, match="静态策略") as failure:
        plan(snapshot(), [script()])
    assert "PRIVATE_MARKER" not in repr((failure.value, caplog.text, capsys.readouterr()))
