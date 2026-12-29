"""Declared metadata is not an implicit tensor, unit or derivative conversion."""

from copy import deepcopy
from itertools import pairwise

import pytest

from flowrl.contracts import (
    ModuleContract,
    Signal,
    contract_findings,
    validate_contract_params,
)


def node(key, node_type="RLContract", **params):
    return {"id": key, "type": node_type, "data": {"params": params}}


def check(*nodes, registered=None, active=None):
    edges = [
        {"source": a["id"], "sourceHandle": "out", "target": b["id"], "targetHandle": "x"}
        for a, b in pairwise(nodes)
    ]
    before = deepcopy((nodes, edges))
    selected = active if active is not None else {n["id"] for n in nodes}
    result = contract_findings(nodes, edges, active=selected, registered=registered)
    assert before == (nodes, edges)
    return result


def test_same_shape_cannot_substitute_angular_speed_for_velocity():
    a = node("a", shape="[B, 3]", quantity="angular_velocity", unit="rad/s", frame="body")
    b = node("b", shape="B,3", quantity="velocity", unit="m/s", frame="world")
    (issue,) = check(a, b)
    assert issue["code"] == "flowrl_contract_quantity"
    assert (
        issue["node_id"] == issue["target"] == "b" and issue["port"] == issue["target_port"] == "x"
    )
    assert (issue["source"], issue["source_port"]) == ("a", "out")
    assert "物理量" in issue["detail"] and "奖励" in issue["suggestion"]
    assert "angular_velocity" not in str(issue)
    assert not check(a, b, active={"a"})
    assert not check(a, b, registered={})
    # Reject an erroneous declaration once, without forwarding a false conversion.
    assert check(a, b, node("c", quantity="angular_velocity")) == [issue]


@pytest.mark.parametrize(
    ("a", "b", "code"),
    [
        ({"shape": "[B,3]"}, {"shape": "B,4"}, "shape"),
        ({"shape": "B,3"}, {"shape": "B,T,3"}, "shape"),
        ({"unit": "m/s"}, {"unit": "cm/s"}, "unit"),
        ({"frame": "world"}, {"frame": "body"}, "frame"),
        ({"provides": "state,control"}, {"requires": "state,physics"}, "capability"),
        ({}, {"requires": "dynamics"}, "capability"),
        ({"gradient": "detached"}, {"gradient": "required"}, "gradient"),
    ],
)
def test_conflicts_across_an_identity_wire(a, b, code):
    (issue,) = check(node("a", **a), node("mid"), node("b", **b))
    assert issue["code"] == "flowrl_contract_" + code and issue["source"] == "mid"


@pytest.mark.parametrize("mode", ["required", "provided"])
def test_gradient_claims_cannot_restore_detach(mode):
    a = node("a", gradient="provided")
    cut = node("stop", "RLDetach")
    b = node("b", gradient=mode)
    (issue,) = check(a, cut, b)
    assert issue["code"] == "flowrl_contract_gradient" and issue["source"] == "stop"
    assert not check(a, node("scale", "RLDetach", mode="scale", factor=0.4), b)
    assert check(a, node("scale", "RLDetach", mode="scale", factor=0), b)
    assert not check(a, cut, b, active={"a", "b"})


def test_known_layer_width_and_dynamic_unknown_separate():
    assert (
        check(node("a", "RLLayer", kind="linear", width=4), node("b", shape="B,3"))[0]["code"]
        == "flowrl_contract_shape"
    )
    assert not check(node("a", "RLLayer", kind="actor", width=4), node("b", shape="B,3"))
    assert not check(node("a", "RLLayer", kind="critic", width=4), node("b", shape="B,T,1"))
    assert not check(node("a", shape="B,?"), node("b", shape="B,3"))
    assert not check(node("a", unit="rad/s"), node("f", "RLFunction"), node("b", unit="m/s"))
    assert not check(node("o", "RLInput"), node("a", "RLLayer", kind="linear", width=4))


def test_only_registered_class_contracts_are_trusted():
    class Provider:
        FLOWRL_CONTRACT = ModuleContract(
            outputs={"out": Signal(shape=("B", 3), unit="rad/s", provides=("track", "shoot"))}
        )

        def __init__(self):
            pytest.fail("must not instantiate a registered class")

    class Consumer:
        FLOWRL_CONTRACT = ModuleContract(
            inputs={"x": Signal(shape="B,3", unit="m/s", requires="track")}
        )

    a, b = node("a", "From"), node("b", "To")
    a["data"]["definition"] = {"FLOWRL_CONTRACT": {"outputs": {"out": {"unit": "m/s"}}}}
    assert not check(a, b, registered={"To": Consumer})
    (issue,) = check(a, b, registered={"From": Provider, "To": Consumer})
    assert issue["code"] == "flowrl_contract_unit"
    # Even an identical name is insufficient for an untrusted built-in.
    assert not check(node("c", unit="rad/s"), b, registered={"RLContract": object, "To": Consumer})


@pytest.mark.parametrize(
    "invalid",
    [
        {"shape": "[B,0]"},
        {"shape": "B,-3"},
        {"shape": "3,,4"},
        {"shape": "B,1.2"},
        {"shape": None},
        {"shape": "x," * 16 + "x"},
        {"shape": "B,3]"},
        {"shape": ["B", 3]},
        {"requires": "a,a"},
        {"provides": "a,,b"},
        {"provides": "a,"},
        {"provides": "a" * 65},
        {"gradient": "restored"},
        {"frame": "bad frame"},
        {"unit": 42},
        {"other": ""},
    ],
)
def test_malformed_parameters_are_rejected_without_echo(invalid):
    with pytest.raises(ValueError):
        validate_contract_params(invalid)
    (issue,) = check(node("bad", **invalid))
    assert issue["code"] == "flowrl_contract_params"


def test_compatible_partial_and_symbolic_declarations():
    validate_contract_params({})
    validate_contract_params({"quantity": "角速度", "unit": "rad/s", "shape": "[ B , 3 ]"})
    assert not check(
        node("a", provides="state,physics", frame="body", shape="B,3"),
        node("b", requires="physics", frame="body", shape="?,3"),
    )


def test_unrelated_cycle_and_duplicate_edges_do_not_duplicate_messages():
    nodes = [node("a", unit="m"), node("b", unit="s"), node("isolated")]
    one = {"source": "a", "target": "b", "sourceHandle": "out", "targetHandle": "x"}
    edges = [one, one, {**one, "source": "isolated", "target": "isolated"}]
    (issue,) = contract_findings(nodes, edges, active={"a", "b", "isolated"}, registered=None)
    assert issue["code"] == "flowrl_contract_unit"
