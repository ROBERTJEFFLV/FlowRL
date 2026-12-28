#!/usr/bin/env python3
"""Patch top-level CodefyUI scalar params and unshared Linear widths. Preview by default, Linux only."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return parsed


def finite(x):
    value = float(x)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


decoder = json.JSONDecoder(object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def span(s, path, i=0):
    """Locate one value using stdlib decoding, preserving all surrounding bytes."""
    while s[i].isspace():
        i += 1
    if not path:
        return i, decoder.raw_decode(s, i)[1]
    mapping = s[i] == "{"
    i += 1
    index = 0
    while True:  # only called for an existing path in a validated document
        while s[i].isspace():
            i += 1
        key = index
        if mapping:
            key, i = decoder.raw_decode(s, i)
            i = s.index(":", i) + 1
        if key == path[0]:
            return span(s, path[1:], i)
        while s[i].isspace():
            i += 1
        _, i = decoder.raw_decode(s, i)
        i = s.index(",", i) + 1
        index += 1


def index_by_id(nodes):
    lookup = {node["id"]: i for i, node in enumerate(nodes)}
    if len(lookup) != len(nodes):
        raise ValueError("Duplicate node or subgraph ID")
    return lookup


def edit_layer(graph, path, key, value, emit=print):
    """Change one Linear width inside the native SequentialModel v2 JSON string."""
    if key not in ("in_features", "out_features") or type(value) is not int or value < 1:
        raise ValueError("Only positive integer Linear in_features/out_features are supported")
    group, model, layer = path.split("/")
    groups = graph["subgraphs"]
    gi = index_by_id(groups)[group]
    tag = "subgraph:" + group
    refs = [node for node in graph["nodes"] if node["type"] == tag]
    if len(refs) != 1 or any(n["type"] == tag for g in groups for n in g["nodes"]):
        raise ValueError("Shared or indirectly referenced subgraph; edit it in CodefyUI")
    nodes = groups[gi]["nodes"]
    mi = index_by_id(nodes)[model]
    if nodes[mi]["type"] != "SequentialModel":
        raise ValueError("Expected a SequentialModel")
    params = nodes[mi]["data"]["params"]
    layers = decoder.decode(params["layers"])
    li = index_by_id(layers["nodes"])[layer]
    spec = layers["nodes"][li]
    if layers["version"] != 2 or spec["type"] != "Linear" or type(spec["params"][key]) is not int:
        raise ValueError("Expected an existing Linear width in a v2 model")
    left, right = span(params["layers"], ("nodes", li, "params", key))
    if emit:
        emit(f"{path}.{key}: {spec['params'][key]} -> {value}")
    # Accumulate edits in this one encoded value, leaving all other layers alone.
    params["layers"] = params["layers"][:left] + str(value) + params["layers"][right:]
    return ("subgraphs", gi, "nodes", mi, "data", "params", "layers"), params["layers"]


def propose(raw, edits, emit=print):
    text = raw.decode("utf-8")
    graph = decoder.decode(text)
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
        raise ValueError("Expected CodefyUI graph JSON with nodes[]")
    lookup = index_by_id(graph["nodes"])
    patches, seen = {}, set()
    for node, key, arg in edits:
        if (node, key) in seen:
            raise ValueError("Duplicate patch target")
        seen.add((node, key))
        if "/" in node:
            if node in lookup:
                raise ValueError("Ambiguous node path")
            path, encoded = edit_layer(graph, node, key, decoder.decode(arg), emit)
            patches[span(text, path)] = json.dumps(encoded, ensure_ascii=False)
            continue
        if re.search("secret|password|api.?key|token|credential|(^|_)(python|code|script|layers)($|_)", key, re.I):
            raise ValueError("Use the editor for code or sensitive parameters")
        idx = lookup[node]
        old = graph["nodes"][idx]["data"]["params"][key]
        new = decoder.decode(arg)
        if type(old) not in (int, float, str, bool) or (
            type(old) != type(new) and not (type(old) in (float, int) and type(new) in (float, int))
        ):
            raise ValueError(f"{node}.{key}: expected an existing scalar of matching JSON type")
        left, right = span(text, ("nodes", idx, "data", "params", key))
        value = json.dumps(new, ensure_ascii=False)
        if emit:
            emit(f"{node}.{key}: {text[left:right]} -> {value}")
        patches[left, right] = value
    for (left, right), value in sorted(patches.items(), reverse=True):
        text = text[:left] + value + text[right:]
    return text.encode("utf-8")


def backup(path, before, after):
    return path.with_name(f".{path.name}.{before}.{after}.bak")


def execute(a):
    path = a.graph
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular graph file, not a symlink")
    raw = path.read_bytes()
    before = digest(raw)
    print("current", before)
    if a.apply and not a.expect:
        raise ValueError("--apply requires --expect CURRENT_SHA256")
    if a.expect is not None and a.expect != before:
        raise ValueError("Stale revision. Read the current graph and preview again.")
    if a.undo:
        if not re.fullmatch("[a-f0-9]{64}", a.undo):
            raise ValueError("--undo requires the previous SHA256")
        prior = backup(path, a.undo, before)
        if prior.is_symlink() or not prior.is_file():
            raise ValueError("No backup for this exact transition")
        body = prior.read_bytes()
        if digest(body) != a.undo:
            raise ValueError("Backup digest mismatch")
    else:
        body = propose(raw, a.set or [])
    after = digest(body)
    print("proposed", after)
    if a.validate or a.validate_with:
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "graph.json"
            candidate.write_bytes(body)
            if a.validate:
                # Project launcher sets the same node registry and paths as the GUI.
                runner = Path(__file__).resolve().with_name("start_codefy.sh")
                subprocess.run(["bash", str(runner), "--validate", str(candidate)], check=True)
            else:
                runner = a.validate_with.resolve(strict=True)
                subprocess.run([sys.executable, str(runner), str(candidate), "--validate-only"],
                               cwd=runner.parent, check=True)
    if not a.apply or body == raw:
        print("No file changes")
        return
    commit(path, raw, body)
    print(f"Applied. To undo add --undo {before} --expect {after} --apply")


def commit(path, raw, body):
    """Atomically install a validated snapshot if the file still matches raw."""
    before, after = digest(raw), digest(body)
    # Serialize cooperating writers and recheck after potentially slow validation.
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError("Stale revision after validation")
        prior = backup(path, before, after)
        try:
            with os.fdopen(os.open(prior, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as f:
                f.write(raw)
        except FileExistsError:
            if prior.is_symlink() or prior.read_bytes() != raw:
                raise ValueError("Conflicting backup; no files replaced")
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            candidate = Path(tmp) / "patched.json"
            candidate.write_bytes(body)
            candidate.chmod(stat.S_IMODE(path.stat().st_mode) & 0o777)
            if path.is_symlink() or path.read_bytes() != raw:
                raise ValueError("Graph changed during commit")
            os.replace(candidate, path)
    finally:
        os.close(fd)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path)
    op = p.add_mutually_exclusive_group()
    op.add_argument("--set", nargs=3, action="append", metavar=("NODE_OR_PATH", "PARAM", "JSON"))
    op.add_argument("--undo", metavar="PREVIOUS_SHA256")
    p.add_argument("--expect", metavar="CURRENT_SHA256")
    p.add_argument("--apply", action="store_true")
    validation = p.add_mutually_exclusive_group()
    validation.add_argument("--validate", action="store_true", help="use FlowRL launcher and native graph validator")
    validation.add_argument("--validate-with", type=Path, metavar="TRUSTED_BACKEND/run_graph.py")
    try:
        execute(p.parse_args(argv))
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
