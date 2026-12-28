"""Read exported CodefyUI graphs as data. No node imports or execution."""

import json
import re
from collections import Counter

from tools import graph_patch

# MCP edit limits, not estimates of a safe training budget. Numeric JSON
# literals such as 1 for a float field are common in UI exports.
_COUNT = (int, 1, 1_000_000)
_ZERO = (int, 0, 1_000_000)
_WIDTH = (int, 1, 65_536)
_FLAG = (bool, False, True)
_UNIT = (float, 0, 1)
_LR = (float, 1e-12, 1)
_CLIP = (float, 1e-9, 0.999999)
_NORM = (float, 1e-9, 1e6)
_WEIGHT = (float, 0, 1e6)
_MEMORY = dict(hidden=_WIDTH, bptt=_ZERO, sequence=_ZERO)
_LOOP = dict(horizon=_COUNT, bptt=_ZERO)
_LINEAR = dict(in_features=_WIDTH, out_features=_WIDTH)
_RULES = {
    "FlowRLEnv": dict(num_envs=_COUNT),
    "FlowRLPPO": dict(
        steps=_COUNT,
        updates=_COUNT,
        epochs=_COUNT,
        hidden=_WIDTH,
        lr=_LR,
        gamma=_UNIT,
        gae_lambda=_UNIT,
        clip=_CLIP,
        grad_clip=_NORM,
        entropy=_WEIGHT,
        value_coef=_WEIGHT,
        freeze_actor=_FLAG,
        freeze_critic=_FLAG,
    ),
    "RLSample": dict(steps=_COUNT, updates=_COUNT),
    "RLOptimize": dict(
        lr=_LR,
        clip=_NORM,
        repeats=_COUNT,
        start_at=_COUNT,
        every=_COUNT,
        minibatch_envs=_ZERO,
    ),
    "RLClip": dict(clip=_CLIP, gamma=_UNIT, lam=_UNIT),
    "RLGAE": dict(gamma=_UNIT, lam=_UNIT),
    "RLSum": dict.fromkeys("abcd", (float, -1e6, 1e6)),
    "RLLayer": dict(width=_WIDTH, freeze=_FLAG),
    "RLNetwork": dict(freeze=_FLAG),
    "RLGRU": dict(_MEMORY, freeze=_FLAG),
    "RLLSTM": dict(_MEMORY, freeze=_FLAG),
    "RLDelay": _MEMORY,
    "RLLoop": _LOOP,
    "RLImagine": _LOOP,
    "RLSoftUpdate": dict(tau=_UNIT, start_at=_COUNT, every=_COUNT),
    "RLReturn": dict(gamma=_UNIT),
}


# A few non-editable categorical settings help distinguish graph intent.
# Never include free text, paths or arbitrary environment registrations.
_CHOICES = {
    "FlowRLEnv": {
        "backend": ("gym", "isaac", "window"),
        "workers": ("serial", "process"),
        "env_id": ("CartPole-v1", "TorchRL-Pendulum-v0", "InvertedPendulum-v5"),
    },
    "FlowRLRun": {
        "mode": ("preview", "train", "eval"),
        "engine": ("auto", "explicit", "legacy"),
        "audit": ("summary", "full"),
    },
    "RLLayer": {"kind": ("actor", "critic", "dense", "linear", "cnn")},
    "RLOptimize": {"optimizer": ("Adam", "AdamW", "SGD", "RMSprop")},
    "FlowRLPPO": {"model": ("gru", "mlp")},
}


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[\w.:-]{1,256}", value)


def _items(items):
    if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
        raise ValueError("Expected an array of graph objects.")
    return items


def _unique(items):
    seen = set()
    for item in _items(items):
        key = item.get("id")
        if not _identifier(key) or key in seen:
            raise ValueError("Expected unique graph IDs (letters, digits, _ . : -).")
        seen.add(key)
    return seen


def check_document(doc: dict) -> None:
    """Check the container shape, leaving wiring semantics to CodefyUI."""
    if not isinstance(doc, dict):
        raise ValueError("Expected a CodefyUI graph object.")
    groups = doc.get("subgraphs", [])
    _unique(groups)
    for graph in [doc, *groups]:
        _unique(graph.get("nodes"))
        for n in graph["nodes"]:
            data = n.get("data", {})
            if (
                not _identifier(n.get("type"))
                or not isinstance(data, dict)
                or not isinstance(data.get("params", {}), dict)
            ):
                raise ValueError("Expected a node type and object-valued data and params.")
        for edge in _items(graph.get("edges")):
            if not all(_identifier(edge.get(k)) for k in ("source", "target")):
                raise ValueError("Expected source and target IDs on every link.")
            for name in ("sourceHandle", "targetHandle"):
                if edge.get(name) not in (None, "") and not _identifier(edge[name]):
                    raise ValueError("Expected a port identifier.")


def _params(n):
    return n.get("data", {}).get("params", {})


def _layers(model):
    try:
        layers = graph_patch.decoder.decode(_params(model)["layers"])
        if isinstance(layers, dict) and layers.get("version") == 2:
            _unique(layers["nodes"])
            return layers["nodes"]
    except (KeyError, TypeError, ValueError, RecursionError):
        pass  # An opaque or malformed nested model is never a patch target.
    return []


def _targets(doc):
    """Yield IDs, types, existing parameters and applicable edit rules."""
    for n in doc["nodes"]:
        kind, params = n["type"], _params(n)
        rules = _RULES.get(kind, {})
        if kind == "RLLayer" and params.get("kind", "dense") not in ("dense", "cnn", "linear"):
            rules = dict(freeze=_FLAG)  # Actor/critic output width is inferred.
        yield n["id"], kind, params, rules

    groups = doc.get("subgraphs", [])
    refs = Counter(n["type"] for n in doc["nodes"])
    indirect = {n["type"] for g in groups for n in g["nodes"]}
    for group in groups:
        tag = "subgraph:" + group["id"]
        if refs[tag] != 1 or tag in indirect:
            continue
        for model in group["nodes"]:
            if model["type"] != "SequentialModel":
                continue
            for layer in _layers(model):
                path = "/".join((group["id"], model["id"], layer["id"]))
                if (
                    len(path) <= 256
                    and layer.get("type") == "Linear"
                    and isinstance(layer.get("params"), dict)
                ):
                    yield path, "Linear", layer["params"], _LINEAR


def _valid(value, rule):
    kind, lo, hi = rule
    return (type(value) is kind or (kind is float and type(value) is int)) and lo <= value <= hi


def _flags(doc):
    flags = set()
    for graph in [doc, *doc.get("subgraphs", [])]:
        for n in graph["nodes"]:
            kind, p = n["type"], _params(n)
            if kind in ("PythonScript", "RLFunction"):
                flags.add("custom_code")
            if kind == "FlowRLEnv" and p.get("backend") in ("window", "isaac"):
                flags.add(p["backend"])
            if kind == "FlowRLTarget" and p.get("source") in ("csv", "udp"):
                flags.add(p["source"])
            if kind == "FlowRLRun":
                flags.update(k for k in ("checkpoint", "fixed_batch") if p.get(k))
        if any(e.get("targetHandle") == "load_from" for e in graph["edges"]):
            flags.add("load_from")
    return sorted(flags)


def inspect_graph(doc: dict, node: str | None = None, offset: int = 0, limit: int = 20) -> dict:
    """Page through node summaries and top-level links, optionally by ID."""
    check_document(doc)
    if offset < 0 or not 1 <= limit <= 50:
        raise ValueError("Use offset >= 0 and limit between 1 and 50.")
    rows = []
    for key, kind, params, rules in _targets(doc):
        if node is not None and key != node:
            continue
        editable = {k: params[k] for k, r in rules.items() if _valid(params.get(k), r)}
        row = dict(id=key, type=kind, editable=editable)
        for field, choices in _CHOICES.get(kind, {}).items():
            if params.get(field) in choices:
                row[field] = params[field]
        rows.append(row)
    if node is not None and not rows:
        raise ValueError("Unknown node. Inspect the graph without a node filter.")
    links = [
        [e["source"], e.get("sourceHandle"), e["target"], e.get("targetHandle")]
        for e in doc["edges"]
        if node is None or node in (e["source"], e["target"])
    ]
    end = offset + limit
    return dict(
        nodes=rows[offset:end],
        links=links[offset:end],
        flags=_flags(doc),
        node_count=len(rows),
        link_count=len(links),
        offset=offset,
        next_offset=end if end < max(len(rows), len(links)) else None,
    )


def preview(raw: bytes, edits: list[dict]) -> tuple[bytes, list[dict]]:
    """Propose a single byte-preserving edit batch without touching disk."""
    if not isinstance(edits, list) or not 1 <= len(edits) <= 16:
        raise ValueError("Supply 1 to 16 parameter edits.")
    doc = graph_patch.decoder.decode(raw.decode("utf-8"))
    check_document(doc)
    targets = {key: (params, rules) for key, _, params, rules in _targets(doc)}
    changes, triples = [], []
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"node", "key", "value"}:
            raise ValueError("Each edit requires only node, key and value.")
        node, key, value = edit["node"], edit["key"], edit["value"]
        if not isinstance(node, str) or not isinstance(key, str):
            raise ValueError("Node and parameter IDs must be strings.")
        params, rules = targets.get(node, ({}, {}))
        rule = rules.get(key)
        if not rule or not _valid(params.get(key), rule):
            raise ValueError("Unsupported target. Choose an existing editable field from inspection.")
        if not _valid(value, rule):
            kind, lo, hi = rule
            expected = "boolean" if kind is bool else f"{kind.__name__} in [{lo}, {hi}]"
            raise ValueError(f"{key} requires {expected}.")
        changes.append(dict(node=node, key=key, old=params[key], new=value))
        triples.append((node, key, json.dumps(value, allow_nan=False)))
    return graph_patch.propose(raw, triples, emit=None), changes
