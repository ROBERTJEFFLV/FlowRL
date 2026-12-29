"""No runtime imports, node construction, mutation or publication in the live planner."""

from copy import deepcopy

import pytest

from flowrl_mcp.canvas_plan import PlanError, plan
from flowrl_mcp.canvas_schema import CanvasSnapshot
from flowrl_mcp.graphs import MODULE_ROLES


def snapshot():
    return CanvasSnapshot.model_validate(
        {
            "revision": 9,
            "saved_revision": 8,
            "unsaved": True,
            "nodes": [
                {
                    "id": key,
                    "type": kind,
                    "module": "frontend",
                    "module_override": None,
                    "inputs": [{"name": "x", "data_type": "TENSOR"}],
                    "outputs": [{"name": "out", "data_type": dtype}],
                }
                for key, kind, dtype in [
                    ("shared", "RLLayer", "TENSOR"),
                    ("策略", "RLLayer", "TENSOR"),
                    ("critic", "RLLayer", "TENSOR"),
                    ("model", "RLNetwork", "MODEL"),
                    ("plugin", "Custom", "ANY"),
                ]
            ],
            "edges": [
                {
                    "id": f"edge{i}",
                    "source": "shared",
                    "sourceHandle": "out",
                    "target": key,
                    "targetHandle": "x",
                }
                for i, key in enumerate(("策略", "critic"))
            ],
            "module_roles": list(MODULE_ROLES),
            "modules": [
                {
                    "id": "frontend",
                    "nodes": ["shared", "策略", "critic", "model", "plugin"],
                    "incoming": [],
                    "outgoing": [],
                }
            ],
        }
    )


def link(a="shared", b="critic", op="connect"):
    return {"op": op, "source": a, "source_handle": "out", "target": b, "target_handle": "x"}


def add(ref="cut"):
    return {"op": "add_node", "ref": ref, "node_type": "RLDetach"}


def test_all_operations_share_one_detached_draft():
    canvas = snapshot()
    ops = [
        add() | {"position": {"x": 10, "y": -20}},
        {"op": "set_params", "node_id": "cut", "params": {"mode": "scale", "factor": 0.2}},
        {"op": "set_module", "node_id": "cut", "module": "user:梯度"},
        link(op="remove_edge"),
        link(b="cut"),
        link("cut"),
        {"op": "move_node", "node_id": "策略", "position": {"x": 2.5, "y": 10}},
        {"op": "remove_node", "node_id": "critic"},
    ]
    before = deepcopy((canvas, ops))
    proposal = plan(canvas, ops)
    assert len(proposal["operations"]) == len(proposal["diff"]) == len(ops)
    assert proposal["operations"][1] == ops[1]
    assert proposal["warnings"] and "1 条" in proposal["diff"][-1]
    proposal["operations"][1]["params"]["factor"] = 1
    assert before == (canvas, ops)


def test_opaque_node_can_only_be_grouped():
    assert plan(snapshot(), [{"op": "set_module", "node_id": "plugin", "module": "auto"}])
    with pytest.raises(PlanError, match="展示分组"):
        plan(snapshot(), [link(b="plugin")])


@pytest.mark.parametrize(
    ("ops", "error"),
    [
        ([], "1 至 96"),
        ([add()] * 97, "1 至 96"),
        ([add(), add()], "重名"),
        ([add("critic")], "重名"),
        ([add(), link("cut")], "已占用"),
        ([link()], "重复"),
        ([link(b="shared")], "自身"),
        ([link(b="cut"), add()], "不存在"),
        ([link(op="remove_edge") | {"source_handle": "wrong"}], "唯一"),
        ([link() | {"target_handle": "wrong"}], "端口不存在"),
        ([link("model", "shared")], "类型不兼容"),
        ([link("model", "shared") | {"target_handle": "__trigger"}], "Start"),
        ([add() | {"node_type": "PythonScript"}], "完整脚本"),
        ([add() | {"params": {"factor": float("inf")}}], "范围"),
        ([add() | {"position": {"x": True, "y": 0}}], "格式"),
        ([add() | {"position": {"x": 0, "y": 1e10}}], "格式"),
        ([{"op": "set_params", "node_id": "critic", "params": {"width": -3}}], "范围"),
        ([{"op": "set_params", "node_id": "critic", "params": {"width": True}}], "范围"),
        ([{"op": "set_module", "node_id": "critic", "module": "user:secret=PRIVATE"}], "格式"),
        ([{"op": "set_module", "node_id": "critic", "module": "user:"}], "格式"),
        ([{"op": "clear_graph", "token": "PRIVATE"}], "格式"),
        ([add(), {"op": "remove_node", "node_id": "cut"}, add()], "重名"),
    ],
)
def test_failed_batch_keeps_original_graph_and_does_not_echo(ops, error):
    canvas = snapshot()
    before = deepcopy((canvas, ops))
    with pytest.raises(PlanError, match=error) as exc:
        plan(canvas, ops)
    assert "PRIVATE" not in str(exc.value)
    assert before == (canvas, ops)


def insert():
    return {**link(), **add(), "op": "insert_between", "input_handle": "x", "output_handle": "out"}


def test_insert_on_critic_branch_then_replace_and_bypass_in_one_draft():
    original = snapshot()
    operations = [
        insert(),
        {"op": "set_module", "node_id": "cut", "module": "user:价值"},
        {
            "op": "replace_node",
            "node_id": "cut",
            "ref": "mean",
            "node_type": "RLMath",
            "input_map": {"x": "a"},
        },
        {"op": "bypass_node", "node_id": "mean", "input_handle": "a", "output_handle": "out"},
    ]
    result = plan(original, operations)
    ops = result["operations"]
    assert ops[:4] == [link(op="remove_edge"), add() | {"params": {}}, link(b="cut"), link("cut")]
    assert {"op": "set_module", "node_id": "mean", "module": "user:价值"} in ops
    assert link(b="mean") | {"target_handle": "a"} in ops
    assert not any("策略" in str(op) for op in ops)
    assert ops[-1] == link()
    assert original == snapshot()
    assert plan(original, ops)["operations"] == ops


def test_replace_fanout_inherits_only_manual_grouping_and_keeps_all_targets():
    source = snapshot()
    source.nodes[0].module_override = "frontend"
    op = {"op": "replace_node", "node_id": "shared", "node_type": "RLDetach", "ref": "replacement"}
    ops = plan(source, [op])["operations"]
    assert ops[2] == {"op": "set_module", "node_id": "replacement", "module": "frontend"}
    assert ops[-2:] == [link("replacement", "策略"), link("replacement")]
    op["input_map"] = {"missing": "x"}
    with pytest.raises(PlanError, match="映射"):
        plan(source, [op])


def test_multiply_uses_only_available_values_and_observes_prior_ops():
    source = snapshot()
    source.nodes[0].fields = {"width": 12}
    result = plan(
        source,
        [
            {"op": "multiply_field", "node_id": "shared", "field": "width", "factor": 0.5},
            {"op": "add_node", "node_type": "RLSum", "ref": "sum", "params": {"b": -0.08}},
            {"op": "multiply_field", "node_id": "sum", "field": "b", "factor": 2},
            {"op": "multiply_field", "node_id": "sum", "field": "b", "factor": 2},
        ],
    )
    assert result["operations"][0]["params"] == {"width": 6}
    assert type(result["operations"][0]["params"]["width"]) is int
    assert result["operations"][2]["params"] == {"b": -0.16}
    assert result["operations"][3]["params"] == {"b": -0.32}
    assert source.nodes[0].fields == {"width": 12}


@pytest.mark.parametrize(
    ("ops", "why"),
    [
        ([insert() | {"target_handle": "y"}], "唯一"),
        ([insert() | {"output_handle": "y"}], "端口不存在"),
        ([insert() | {"node_type": "Unknown"}], "不支持"),
        (
            [
                {
                    "op": "bypass_node",
                    "node_id": "shared",
                    "input_handle": "x",
                    "output_handle": "out",
                }
            ],
            "旁路",
        ),
        (
            [
                {
                    "op": "bypass_node",
                    "node_id": "critic",
                    "input_handle": "x",
                    "output_handle": "out",
                }
            ],
            "旁路",
        ),
        (
            [{"op": "multiply_field", "node_id": "shared", "field": "width", "factor": 0.2}],
            "无可用数值",
        ),
        (
            [
                {"op": "set_params", "node_id": "shared", "params": {"width": 15}},
                {"op": "multiply_field", "node_id": "shared", "field": "width", "factor": 0.5},
            ],
            "范围",
        ),
        ([link("critic", "shared")], "环路"),
        (
            [{"op": "set_module", "node_id": "shared", "module": "frontend"}] * 93 + [insert()],
            "展开后",
        ),
    ],
)
def test_bad_compound_operation_never_mutates_inputs(ops, why):
    source = snapshot()
    before = deepcopy((source, ops))
    with pytest.raises(PlanError, match=why):
        plan(source, ops)
    assert (source, ops) == before


def test_final_check_revalidates_original_wires_but_permits_explicit_repairs():
    source = snapshot()
    source.nodes[0].outputs[0].data_type = "MODEL"
    move = {"op": "move_node", "node_id": "shared", "position": {"x": 0, "y": 0}}
    with pytest.raises(PlanError, match="类型不兼容"):
        plan(source, [move])
    assert plan(source, [move, link(op="remove_edge"), link(b="策略", op="remove_edge")])
    source = snapshot()
    source.edges.append(source.edges[0].model_copy(update={"id": "again"}))
    with pytest.raises(PlanError, match="重复"):
        plan(source, [move])
    source = snapshot()
    assert plan(source, [link("critic", "shared"), link(op="remove_edge")])


def test_signal_is_typed_and_exclusive_with_json_rewards():
    ops = [
        {
            "op": "add_node",
            "ref": "feed",
            "node_type": "FlowRLEnvData",
            "params": {"source": "info/clearance"},
        },
        {"op": "add_node", "ref": "reward", "node_type": "FlowRLReward"},
        {
            "op": "connect",
            "source": "feed",
            "source_handle": "signal",
            "target": "reward",
            "target_handle": "signal",
        },
    ]
    assert len(plan(snapshot(), ops)["operations"]) == 3
    with pytest.raises(PlanError, match="signal"):
        plan(snapshot(), ops[:-1] + [dict(ops[-1], source_handle="env")])
    with pytest.raises(PlanError, match="signal"):
        plan(
            snapshot(),
            ops
            + [
                {
                    "op": "set_params",
                    "node_id": "reward",
                    "params": {
                        "reward_terms": '[{"name":"clear","source":"info/clearance","weight":1}]'
                    },
                }
            ],
        )
