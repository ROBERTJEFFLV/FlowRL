"""Plan a constrained GraphOp batch without writing a graph or opening a port."""

import json
import math
import secrets
from collections import Counter
from copy import deepcopy
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt

from tools.graph_patch import digest

from . import graphs, runtime

# Explicit subset of codefy/nodes/{canvas_nodes,flowrl_nodes}.py. Each value
# lists the ports and the only parameters this planner may set. The first
# choice in each tuple is the planner default, materialized on add_node.
_PORTS = {
    "Start": ("", "trigger", {}),
    "FlowRLEnv": ("__trigger", "env", {"env_id": ("CartPole-v1", "TorchRL-Pendulum-v0"), "num_envs": 1}),
    "FlowRLRun": ("env rollout optimize", "", {"audit": ("full", "summary"), "eval_steps": 0}),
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

Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,95}$")]
Params = dict[Name, StrictInt | StrictFloat | StrictBool | Annotated[str, Field(max_length=48)]]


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


class Remove(_Operation):
    op: Literal["remove_node"]
    node_id: Name


Batch = Annotated[list[Add | Link | SetParams | Remove], Field(min_length=1, max_length=96)]


def _params(kind, given, *, defaults):
    spec = _PORTS[kind][2]
    if given.keys() - spec.keys():
        raise ValueError(f"Unsupported {kind} parameter. Use discover_nodes for the allowlist.")
    out = {}
    for key, rule in spec.items():
        if not defaults and key not in given:
            continue
        value = given.get(key, rule[0] if isinstance(rule, tuple) else rule)
        if isinstance(rule, tuple):
            ok = value in rule
        elif type(rule) is bool:
            ok = type(value) is bool
        elif type(rule) is int:
            low = 0 if key in ("bptt", "sequence", "eval_steps") else 1
            high = {"num_envs": 8, "width": 256, "hidden": 256, "horizon": 8, "repeats": 8}.get(
                key, 4096
            )
            ok = type(value) is int and low <= value <= high
        else:
            ok = type(value) in (int, float) and abs(value) <= 1e6 and math.isfinite(value)
            bounds = graphs._RULES.get(kind, {}).get(key)
            if bounds:
                ok = ok and graphs._valid(value, bounds)
        if not ok:
            raise ValueError(f"Invalid {kind}.{key}. Check parameter type, choices and bounds.")
        out[key] = value
    return out


def _base(ws, graph, revision):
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
        p = n.get("data", {}).get("params", {})
        if n["type"] not in _PORTS or any(p.get(k) for k in ("window", "fixed_batch", "checkpoint")):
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
            if isinstance(item, Remove):
                del by_id[key]
                edges[:] = [e for e in edges if key not in (e["source"], e["target"])]
            else:
                node = by_id[key]
                params = _params(node["type"], item.params, defaults=False)
                node.setdefault("data", {}).setdefault("params", {}).update(params)
        operations.append(op)
    doc["nodes"] = list(by_id.values())
    kinds = Counter(n["type"] for n in by_id.values())
    if (
        len(by_id) > 64
        or len(edges) > 128
        or any(kinds[k] != 1 for k in ("Start", "FlowRLEnv", "FlowRLRun", "RLSample"))
        or not kinds["RLOptimize"]
    ):
        raise ValueError(
            "Use one Start, FlowRLEnv, FlowRLRun and RLSample, plus RLOptimize. Max 64 nodes and 128 links."
        )
    graphs.check_document(doc)
    return operations


def propose(ws, batch, graph=None, revision=None):
    doc = _base(ws, graph, revision)
    operations = _apply(doc, batch)
    body = json.dumps(doc, ensure_ascii=False, allow_nan=False).encode()
    token = secrets.token_hex(16)
    if not hasattr(ws, "_graph_candidates"):
        ws._graph_candidates = {}
    cache = ws._graph_candidates
    if len(cache) >= 16:
        del cache[next(iter(cache))]
    cache[token] = dict(
        body=body,
        checked=False,
        transfer={
            "schema": "flowrl.graphops.1",
            "graph": graph,
            "revision": revision,
            "operations": operations,
        },
    )
    return dict(candidate_id=token, digest=digest(body), written=False, **graphs.inspect_graph(doc))


def _get(ws, token):
    entry = getattr(ws, "_graph_candidates", {}).get(token)
    if entry is None:
        raise ValueError("Unknown or expired candidate. Propose again in this session.")
    plan = entry["transfer"]
    if plan["graph"]:
        _base(ws, plan["graph"], plan["revision"])
    return entry


def resolve_candidate(ws, candidate_id):
    """For studies only. Execution still requires the study's own limits and approval."""
    entry = _get(ws, candidate_id)
    if not entry["checked"]:
        raise ValueError("Call validate_candidate successfully before using this proposal.")
    return json.loads(entry["body"])


def validate(ws, candidate_id):
    entry = _get(ws, candidate_id)
    entry["checked"] = False
    check = runtime.invoke(entry["body"])
    entry["checked"] = check["ok"]
    result = dict(candidate_id=candidate_id, check=check, written=False, executed=False)
    if entry["checked"]:
        result["editor_plan"] = deepcopy(entry["transfer"])
    return result


def register(server, ws, tool):
    @tool()
    def discover_nodes(
        query: Annotated[str, Field(max_length=80)] = "",
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=16)] = 10,
    ) -> dict[str, Any]:
        """Find supported RL nodes. ? means optional. Tuples show choices, first is default. Start.trigger -> FlowRLEnv.__trigger."""
        rows = [
            dict(type=k, inputs=a.split(), outputs=b.split(), params=p)
            for k, (a, b, p) in _PORTS.items()
            if query.lower() in k.lower()
        ]
        return dict(
            nodes=rows[offset : offset + limit],
            total=len(rows),
            next_offset=offset + limit if len(rows) > offset + limit else None,
        )

    @tool()
    def propose_graph(
        operations: Batch, graph: str | None = None, revision: str | None = None
    ) -> dict[str, Any]:
        """Plan GraphOps in memory, from blank or an inspected graph + revision. Use add_node refs in subsequent links. No file or canvas changes."""
        return propose(ws, operations, graph, revision)

    @tool()
    def validate_candidate(candidate_id: str) -> dict[str, Any]:
        """Run native static validation. Successful proposals return a GraphOp plan for the editor, never a training authorization."""
        return validate(ws, candidate_id)
