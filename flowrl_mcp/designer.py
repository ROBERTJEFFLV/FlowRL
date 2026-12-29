"""Plan a constrained GraphOp batch without writing a graph or opening a port."""

import json
import math
import secrets
from collections import Counter
from copy import deepcopy
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, field_validator

from tools.graph_patch import digest

from . import graphs, runtime

# Explicit subset of codefy/nodes/{canvas_nodes,flowrl_nodes}.py. Each value
# lists the ports and the only parameters this planner may set. The first
# choice in each tuple is the planner default, materialized on add_node.
_PORTS = {
    "Start": ("", "trigger", {}),
    "FlowRLEnv": ("__trigger", "env", {"env_id": ("CartPole-v1", "TorchRL-Pendulum-v0"), "num_envs": 1}),
    "FlowRLEnvData": ("env", "env signal", {
        "capture_env_data": False, "name": "signal", "source": "env_reward",
        "weight": 1., "index": -1, "op": ("identity", "tanh", "abs", "square", "relu"),
        "offset": 0., "scale": 1., "subtract": "",
    }),
    "FlowRLReward": ("signal? formula?", "reward_fn", {
        "base_weight": 1., "index": 0, "operation": ("next", "delta", "abs_delta", "square_error"),
        "feature_weight": 0., "end_weight": 0., "custom_weight": 1., "reward_terms": "[]",
    }),
    "FlowRLRun": ("env rollout optimize reward_fn?", "", {"audit": ("full", "summary"), "eval_steps": 0}),
    "RLInput": (
        "",
        "vector pixels critic reset goal action next next_pixels reward terminated done",
        {},
    ),
    "RLLayer": (
        "x",
        "out model",
        {"kind": ("dense", "actor", "critic", "linear"), "width": 16, "freeze": False},
    ),
    "RLSample": ("actor critic?", "batch", {"steps": 8, "updates": 1}),
    "RLClip": ("batch", "policy value entropy", {"gamma": 0.99, "lam": 0.95, "clip": 0.2}),
    "RLSum": ("a b? c? d?", "out", {"a": 1.0, "b": 0.5, "c": 0.01, "d": 1.0}),
    "RLOptimize": (
        "loss previous? parameters?",
        "step",
        {"lr": 0.001, "clip": 1.0, "repeats": 1, "optimizer": ("Adam", "SGD")},
    ),
    "RLDetach": ("x", "out", {"mode": ("detach", "scale"), "factor": 0.5}),
    "RLMath": (
        "a b?",
        "out",
        {
            "op": (
                "mean",
                "normalize",
                "add",
                "subtract",
                "multiply",
                "minimum",
                "square",
                "exp",
                "clip",
                "negative",
                "smooth_l1",
                "mse",
                "scale",
                "tanh",
                "sigmoid",
            ),
            "k": 0.2,
        },
    ),
    "RLContract": ("x","out",{
        "shape":"","quantity":"","unit":"","frame":"","gradient":("unknown","provided","required","detached"),
        "provides":"","requires":"",
    }),
    "RLCall": ("x model", "out", {}),
    "RLAction": ("x", "action logp", {"deterministic": False}),
    "RLLoop": (
        "initial next_state action? cost? initial_memory? next_memory? context? controls? reset? valid?",
        "final states actions costs loss memory",
        {"horizon": 3, "bptt": 0},
    ),
    "RLLoopFields": ("", "state memory context control index", {}),
    "RLPendulum": ("state action", "next_state reward", {}),
    "RLGRU": ("x h_in? reset? share? cell?", "y h_out model", {"hidden": 16, "bptt": 0, "sequence": 0}),
    "RLLSTM": (
        "x h_in? reset? share? c_in? cell? cell_c?",
        "y h_out model c_out",
        {"hidden": 16, "bptt": 0, "sequence": 0},
    ),
    "RLReplay": ("batch", "batch", {"capacity": 1024, "size": 8, "sequence": 1}),
    "RLGAE": ("batch", "advantage target", {"gamma": 0.99, "lam": 0.95}),
    "RLProbability": ("batch", "logp old value entropy", {}),
    "RLReturn": ("reward next terminated", "out", {"gamma": 0.99}),
    "RLJoin": ("a b", "out", {"axis": ("last", "channel")}),
    "RLImagine": ("state actor world", "states actions", {"horizon": 3, "bptt": 0}),
}

# Live edits may propose this teaching interface for human review. Offline
# candidates and bounded smoke tests retain their narrower execution policy.
_CANVAS_PORTS = {
    **_PORTS,
    "FlowRLEnv": ("__trigger", "env", {
        **_PORTS["FlowRLEnv"][2],
        "env_id": (*_PORTS["FlowRLEnv"][2]["env_id"], "ALE/Breakout-v5"),
    }),
    "FlowRLRun": ("env rollout? optimize? reward_fn? observation_fn?", "", {
        **_PORTS["FlowRLRun"][2], "mode": ("preview",),
    }),
}

Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,95}$")]
Params = dict[Name, StrictInt | StrictFloat | StrictBool | Annotated[str, Field(max_length=512)]]


class _Operation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Add(_Operation):
    op: Literal["add_node"]
    node_type: Name
    ref: Name
    params: Params = Field(default_factory=dict)


class Link(_Operation):
    op: Literal["connect", "remove_edge"]
    source: Name
    source_handle: Name
    target: Name
    target_handle: Name


class SetParams(_Operation):
    op: Literal["set_params"]
    node_id: Name
    params: Params


class SetModule(_Operation):
    op: Literal["set_module"]
    node_id: Name
    module: str = Field(strict=True, description="Built-in role, user:name or auto to remove the override.")

    @field_validator("module")
    @classmethod
    def valid_module(cls, value):
        if value != "auto" and not graphs.is_module_override(value):
            raise ValueError("Choose a module role, auto or user:name (1–48 UTF-16 units).")
        return value


class Remove(_Operation):
    op: Literal["remove_node"]
    node_id: Name


Batch = Annotated[list[Add | Link | SetParams | SetModule | Remove], Field(min_length=1, max_length=96)]


def _integer_range(key):
    return (0 if key in ("bptt","sequence","eval_steps","index") else 1,
            {"num_envs":8, "width":256, "hidden":256, "horizon":8, "repeats":8}.get(key,4096))


def _constraints(kind, spec):
    fields = {}
    for key,value in spec.items():
        if isinstance(value,tuple):
            fields[key]={"choices":list(value)}
        elif type(value) is str:
            fields[key]={"type":"string","max_length":512 if key in ("shape","provides","requires") else 64,
                "format":{"shape":"B,3 or [B,3]", "provides":"comma-separated capabilities",
                          "requires":"comma-separated capabilities"}.get(key,"physical descriptor")}
        elif type(value) is bool:
            fields[key]={"type":"boolean"}
        else:
            integer=type(value) is int
            low,high=(_integer_range(key) if integer else
                      graphs._RULES.get(kind,{}).get(key,(float,-1e6,1e6))[1:])
            fields[key]={"type":"integer" if integer else "number","minimum":low,"maximum":high}
    if kind == "FlowRLEnvData":
        fields.update(index=dict(type="integer", minimum=-1, maximum=4096),
                      name=dict(type="string", format="unique term name"),
                      source=dict(type="string", format="public field path"),
                      subtract=dict(type="string", format="optional field path"))
    if kind == "FlowRLReward":
        fields["reward_terms"] = dict(type="string", format="JSON array, at most 32 named terms. Do not combine with signal.")
    return fields


def canvas_catalog():
    from .canvas_scripts import PORT_TYPES

    rows = [{"type":k,"inputs":i.split(),"outputs":o.split(),"params":p,
             "constraints":_constraints(k,p)} for k,(i,o,p) in _CANVAS_PORTS.items()]
    return rows + [
        {"type":"PythonScript","inputs":["in1..in8"],"outputs":["out1..out8"],
         "params":{"input_ports":1,"output_ports":1,"input_types":"TENSOR","output_types":"ANY"},
         "constraints":{"code":"Complete def run(inputs, params), max 100000 chars. Required on add.",
                         "port_counts":"1..8, disconnect before shrinking","types":sorted(PORT_TYPES),
                         "type_format":"CSV or list"},
         "permissions":"Shared canvas preview only. Old code requires --allow-script-read and independent live consent."},
        {"type":"RLFunction","inputs":["fn","a","b?"],"outputs":["out","second"],"params":{},
         "constraints":{"fn":"Connect PythonScript.out1 returning a local callable."}},
    ]


def _params(kind, given, *, defaults, live=False):
    spec = (_CANVAS_PORTS if live else _PORTS)[kind][2]
    if given.keys() - spec.keys():
        raise ValueError(f"Unsupported {kind} parameter. Use discover_nodes for the allowlist.")
    if kind == "RLContract":
        from flowrl.contracts import validate_contract_params

        validate_contract_params(given)
        return {k: given.get(k, "unknown" if k=="gradient" else "") for k in spec
                if defaults or k in given}
    out = {}
    for key, rule in spec.items():
        if not defaults and key not in given:
            continue
        value = given.get(key, rule[0] if isinstance(rule, tuple) else rule)
        if kind == "FlowRLReward" and key == "reward_terms":
            from flowrl.reward_terms import parse_terms

            if type(value) is not str:
                raise ValueError("Expected a JSON string for reward_terms.")
            from .reward_edit import check_canvas_values

            check_canvas_values(parse_terms(value))
            ok = True
        elif kind == "FlowRLEnvData" and key in ("name", "source", "subtract"):
            ok = type(value) is str
        elif kind == "FlowRLEnvData" and key == "index":
            ok = type(value) is int and -1 <= value <= 4096
        elif isinstance(rule, tuple):
            ok = value in rule
        elif type(rule) is bool:
            ok = type(value) is bool
        elif type(rule) is int:
            low, high = _integer_range(key)
            ok = type(value) is int and low <= value <= high
        else:
            ok = type(value) in (int, float) and abs(value) <= 1e6 and math.isfinite(value)
            bounds = graphs._RULES.get(kind, {}).get(key)
            if bounds:
                ok = ok and graphs._valid(value, bounds)
        if not ok:
            raise ValueError(f"Invalid {kind}.{key}. Check parameter type, choices and bounds.")
        out[key] = value
    if kind == "FlowRLEnvData":
        from flowrl.reward_inputs import signal_term

        signal_term(out)
    return out


def _base(ws, graph, revision, *, grouping=False):
    if graph is None:
        if revision is not None:
            raise ValueError("Blank proposals have no base revision.")
        return {"nodes": [], "edges": []}
    _, raw, doc = ws.graph(graph)
    if digest(raw) != revision:
        raise ValueError("Base graph changed. Read its current revision and propose again.")
    if len(raw) > 256 * 1024 or any(doc.get(k) for k in ("subgraphs", "segmentGroups", "presets")):
        raise ValueError("Use a flat graph export up to 256 KiB.")
    for n in doc["nodes"]:
        if n["type"] not in _PORTS:
            if grouping and n["type"] not in ("PythonScript", "RLFunction"):
                continue
            raise ValueError("Only set_module is allowed for opaque nodes. Scripts are unsupported.")
        p = n.get("data", {}).get("params", {})
        if any(p.get(k) for k in ("window", "fixed_batch", "checkpoint")):
            raise ValueError("Use a flat built-in RL graph without external bindings.")
        if n["type"] == "FlowRLEnv" and (
            p.get("backend", "gym") != "gym" or p.get("env_id") not in _PORTS["FlowRLEnv"][2]["env_id"]
        ):
            raise ValueError("Use CartPole-v1 or TorchRL-Pendulum-v0.")
    return doc


def _apply(doc, batch):
    by_id = {n["id"]: n for n in doc["nodes"]}
    edges = doc["edges"]
    used = set(by_id)
    operations = []
    for i, item in enumerate(batch):
        op = item.model_dump()
        if isinstance(item, Add):
            kind, key = item.node_type, item.ref
            if kind not in _PORTS or key in used or key in ("constructor", "prototype", "__proto__"):
                raise ValueError(f"Operation {i}: unsupported node type or reused/reserved ref.")
            used.add(key)
            op["params"] = _params(kind, item.params, defaults=True)
            by_id[key] = dict(
                id=key,
                type=kind,
                data=dict(params=op["params"].copy()),
                position=dict(x=280 * (i % 4), y=320 * (i // 4)),
            )
        elif isinstance(item, Link):
            src, dst = item.source, item.target
            if src not in by_id or dst not in by_id:
                raise ValueError(f"Operation {i}: reference an existing node or a prior add_node ref.")
            a, b = item.source_handle, item.target_handle
            if (
                a not in _PORTS[by_id[src]["type"]][1].split()
                or b not in _PORTS[by_id[dst]["type"]][0].replace("?", "").split()
                or (a == "trigger") != (b == "__trigger")
            ):
                raise ValueError(f"Operation {i}: incorrect port. See discover_nodes.")
            pin = [e for e in edges if e["target"] == dst and e.get("targetHandle") == b]
            if item.op == "remove_edge":
                if len(pin) != 1 or pin[0]["source"] != src or pin[0].get("sourceHandle") != a:
                    raise ValueError(f"Operation {i}: no unique matching wire.")
                edges.remove(pin[0])
            else:
                if pin:
                    raise ValueError(
                        f"Operation {i}: occupied input. Remove the old wire explicitly first."
                    )
                edge = dict(id=f"proposal-{i}", source=src, target=dst, sourceHandle=a, targetHandle=b)
                if a == "trigger":
                    edge["type"] = "trigger"
                edges.append(edge)
        else:
            key = item.node_id
            if key not in by_id:
                raise ValueError(f"Operation {i}: unknown node.")
            if isinstance(item, SetModule):
                data = by_id[key].setdefault("data", {})
                if item.module == "auto":
                    data.pop("flowrlModule", None)
                else:
                    data["flowrlModule"] = item.module
            elif isinstance(item, Remove):
                del by_id[key]
                edges[:] = [e for e in edges if key not in (e["source"], e["target"])]
            else:
                node = by_id[key]
                params = _params(node["type"], item.params, defaults=False)
                node.setdefault("data", {}).setdefault("params", {}).update(params)
        operations.append(op)
    doc["nodes"] = list(by_id.values())
    kinds = Counter(n["type"] for n in by_id.values())
    if len(by_id) > 64 or len(edges) > 128:
        raise ValueError("Max 64 nodes and 128 links.")
    if not all(isinstance(item, SetModule) for item in batch) and (
        any(kinds[k] != 1 for k in ("Start", "FlowRLEnv", "FlowRLRun", "RLSample"))
        or not kinds["RLOptimize"]
    ):
        raise ValueError(
            "Use one Start, FlowRLEnv, FlowRLRun and RLSample, plus RLOptimize. Max 64 nodes and 128 links."
        )
    graphs.check_document(doc)
    return operations


def propose(ws, batch, graph=None, revision=None):
    grouping = all(isinstance(item, SetModule) for item in batch)
    doc = _base(ws, graph, revision, grouping=grouping)
    display_only = any(n["type"] not in _PORTS for n in doc["nodes"])
    operations = _apply(doc, batch)
    body = json.dumps(doc, ensure_ascii=False, allow_nan=False).encode()
    token = secrets.token_hex(16)
    if not hasattr(ws, "_graph_candidates"):
        ws._graph_candidates = {}
    cache = ws._graph_candidates
    if len(cache) >= 16:
        del cache[next(iter(cache))]
    cache[token] = dict(
        # Never cache an opaque body as input for a native check or study.
        body=None if display_only else body,
        checked=False,
        transfer={
            **({"display_only": True} if display_only else {}),
            "schema": "flowrl.graphops.1",
            "graph": graph,
            "revision": revision,
            "operations": operations,
        },
    )
    return dict(candidate_id=token, digest=digest(body), written=False,
                display_only=display_only, **graphs.inspect_graph(doc))


def _get(ws, token):
    entry = getattr(ws, "_graph_candidates", {}).get(token)
    if entry is None:
        raise ValueError("Unknown or expired candidate. Propose again in this session.")
    plan = entry["transfer"]
    if plan["graph"]:
        _base(ws, plan["graph"], plan["revision"], grouping=plan.get("display_only", False))
    return entry


def resolve_candidate(ws, candidate_id):
    """For studies only. Execution still requires the study's own limits and approval."""
    entry = _get(ws, candidate_id)
    if entry["transfer"].get("display_only"):
        raise ValueError("Display-only plans cannot enter studies.")
    if not entry["checked"]:
        raise ValueError("Call validate_candidate successfully before using this proposal.")
    return json.loads(entry["body"])


def validate(ws, candidate_id):
    entry = _get(ws, candidate_id)
    entry["checked"] = False
    if entry["transfer"].get("display_only"):
        return dict(
            candidate_id=candidate_id, display_only=True, written=False, executed=False,
            check={"ok": False, "display_only": True, "stage": "not_run"},
            editor_plan=deepcopy(entry["transfer"]),
        )
    check = runtime.invoke(entry["body"])
    entry["checked"] = check["ok"]
    result = dict(candidate_id=candidate_id, check=check, written=False, executed=False)
    if entry["checked"]:
        result["editor_plan"] = deepcopy(entry["transfer"])
    return result


def register(server, ws, tool, *, canvas_enabled=False, can_send=False, environment_data=False, allow_instinct=False):
    @tool()
    def discover_nodes(
        query: Annotated[str, Field(max_length=80)] = "",
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=16)] = 10,
    ) -> dict[str, Any]:
        """List offline nodes and shared canvas_nodes separately with constraints, permissions and repair advice.
        With --allow-instinct, instinct_nodes describes only intermediate override kinds.
        ? means optional. First tuple choice is the planner default. Start.trigger -> FlowRLEnv.__trigger.
        """
        rows = [
            dict(type=k, inputs=a.split(), outputs=b.split(), params=p)
            for k, (a, b, p) in _PORTS.items()
            if query.lower() in k.lower()
        ]
        canvas_rows=[r for r in canvas_catalog() if query.lower() in r["type"].lower()]
        recipe_nodes = []
        if allow_instinct:
            from flowrl_instinct.recipe import SPECS, LIMITS

            recipe_nodes = [
                {"kind": k, "params": spec,
                 "numeric_ranges": {f: LIMITS[f] for f in spec if f in LIMITS}}
                for k, spec in SPECS.items() if query.lower() in k.lower()
            ]
        return dict(
            instinct_nodes=recipe_nodes[offset:offset+limit], instinct_total=len(recipe_nodes),
            instinct_next_offset=offset+limit if len(recipe_nodes)>offset+limit else None,
            nodes=rows[offset : offset + limit],
            canvas_nodes=canvas_rows[offset:offset+limit],
            canvas_total=len(canvas_rows),
            canvas_next_offset=offset+limit if len(canvas_rows)>offset+limit else None,
            canvas_enabled=canvas_enabled,
            environment_data_enabled=environment_data,
            reward_edits={
                "offline":"--environment-data preview_reward_edit(graph,revision,node_id,edits,run_id?). Only --allow-write permits applying a validated plan.",
                "canvas":"preview_canvas_edit(canvas_id,revision,operations,run_id?) with reward_edit(node_id,edits) or multiply_field(node_id,reward_terms.NAME.weight,factor). User confirmation required.",
                "edits":"1..32 distinct names. add: name,source,weight. set: name, changed fields. multiply: name,factor. remove: name. Use action for the verb. Ask for unclear unit or weight.",
                "snapshot":"Use --environment-data and --runs to verify shape, index, unit and reward_allowed. Never use a snapshot as a trajectory.",
            },
            canvas_send_enabled=can_send,
            canvas_advice=[
                "先读取当前图。connect 和 remove_edge 要精确指定两端 ID 和端口。已占用输入须先移除旧边。",
                "insert_between 只改指定的边。replace_node 端口改名时给出 input_map 和 output_map。",
                "bypass_node 需要唯一上游。multiply_field 只使用节点公开的数值 fields。",
                "修订冲突时重新读取并预览。原始批和展开后各最多 96 项。发送待审需 --allow-write。"
            ],
            total=len(rows),
            module_roles=list(graphs.MODULE_ROLES),
            set_module={
                "op": "set_module", "node_id": "existing ID or earlier add_node ref",
                "module": "role, user:name (1–48 UTF-16 units) or auto to reset",
                "opaque": "Grouping only. No scripts, execution or studies.",
            },
            next_offset=offset + limit if len(rows) > offset + limit else None,
        )

    @tool()
    def propose_graph(
        operations: Batch, graph: str | None = None, revision: str | None = None
    ) -> dict[str, Any]:
        """Plan GraphOps in memory, from blank or an inspected graph + revision. Use prior add_node refs in links and set_module. No file or canvas changes."""
        return propose(ws, operations, graph, revision)

    @tool()
    def validate_candidate(candidate_id: str) -> dict[str, Any]:
        """Native static validation, except opaque graphs return display_only grouping plans without a native check. No training authorization."""
        return validate(ws, candidate_id)
