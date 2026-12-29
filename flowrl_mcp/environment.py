"""Local snapshots only. A run ID never denotes a caller-selected file."""

from pathlib import Path

from flowrl.env_snapshot import list_variables, read_variable
from flowrl.reward_terms import parse_terms, term_sources

from .reward_edit import check_sources
from .workspace import _name


def directory(ws, run_id):
    if ws.run_dir is None:
        raise ValueError("请以 --runs 选择获准的运行目录。")
    parts = run_id.split("/")
    if not 1 <= len(parts) <= 2 or not all(_name(p) for p in parts):
        raise ValueError("请使用 list_environment_snapshots 返回的 run_id。")
    path = ws.run_dir
    for part in parts:
        path = path / part
        if path.is_symlink() or not path.is_dir():
            raise ValueError("运行目录不存在或包含链接。")
    return path


def _has_snapshot(folder: Path):
    for name in ("environment.json", "environment.bin"):
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            return False
    return True


def _catalog(root):
    # A first-step snapshot can exist before report.json is finalized.
    if root is None:
        raise ValueError("请以 --runs 选择获准的运行目录。")
    for folder in root.iterdir():
        if not _name(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        if _has_snapshot(folder):
            yield folder.name
        elif not (folder / "report.json").exists():
            for run in folder.iterdir():
                if (
                    _name(run.name)
                    and not run.is_symlink()
                    and run.is_dir()
                    and _has_snapshot(run)
                ):
                    yield run.relative_to(root).as_posix()


def _page(rows, offset, limit, key):
    if (
        type(offset) is not int
        or type(limit) is not int
        or not 0 <= offset <= len(rows)
        or not 1 <= limit <= 50
    ):
        raise ValueError("分页起点越界或每页数量不在 1 到 50 之间。")
    end = offset + limit
    return {
        key: rows[offset:end],
        "total": len(rows),
        "next_offset": end if end < len(rows) else None,
    }


def snapshots(ws, offset=0, limit=20):
    return _page(sorted(_catalog(ws.run_dir), reverse=True), offset, limit, "items")


def variables(ws, run_id, name="", offset=0, limit=20):
    rows = list_variables(directory(ws, run_id))
    matches = [r for r in rows if name.casefold() in r["name"].casefold()]
    return dict(run_id=run_id, **_page(matches, offset, limit, "variables"))


def read(ws, run_id, name, offset=0, limit=100):
    return dict(
        run_id=run_id, **read_variable(directory(ws, run_id), name, offset, limit)
    )


def metadata(ws, run_id):
    # Never forward previews, statistics, paths, samples or catalog files to the editor.
    keys = (
        "shape",
        "unit",
        "reward_allowed",
        "available",
        "missing_count",
        "nonfinite_count",
    )
    return {
        r["name"]: {k: r[k] for k in keys}
        for r in list_variables(directory(ws, run_id))
    }


def for_canvas(ws, client, canvas_id, revision, operations, run_id):
    """Bind a catalog to exactly the declaration sources this request can reference."""
    if not 1 <= len(operations) <= 96 or any("metadata" in op for op in operations):
        raise ValueError("操作必须为 1 到 96 项。环境元数据仅能由 run_id 提供。")
    if run_id is None:
        return operations
    if ws is None:
        raise ValueError("使用 run_id 请启用 --environment-data 和 --runs。")
    catalog = metadata(ws, run_id)
    current = client.inspect()
    if current["canvas_id"] != canvas_id or current["revision"] != revision:
        raise ValueError("画布已变化，请读取当前画布后重新预览。")
    sources = {
        n["id"]: term_sources(n.get("reward_terms") or [])
        for n in current["nodes"]
        if n["type"] == "FlowRLReward"
    }
    result = []
    bound = False
    for op in operations:
        action = op.get("op")
        node = op.get("node_id")
        if (
            action in ("add_node", "replace_node", "insert_between")
            and op.get("node_type") == "FlowRLReward"
        ):
            node = op.get("ref")
            sources[node] = set()
        if (
            action in ("add_node", "replace_node", "insert_between", "set_params")
            and node in sources
        ):
            params = op.get("params", {})
            if "reward_terms" in params:
                # Mixed batches must not bypass a verified edit by appending
                # an unchecked full replacement to the very same node.
                raw = parse_terms(params["reward_terms"])
                check_sources(raw, catalog, {t["name"] for t in raw}, {})
                sources[node] = term_sources(raw)
                op = {**op, "metadata": {k: catalog[k] for k in sorted(sources[node])}}
        if action == "reward_edit" or (
            action == "multiply_field"
            and str(op.get("field", "")).startswith("reward_terms.")
        ):
            needed = sources.setdefault(node, set())
            for edit in op.get("edits", []):
                if not isinstance(edit, dict) or "action" not in edit:
                    raise ValueError("请按声明式奖励操作格式提供 edits。")
                needed.update(
                    edit[k]
                    for k in ("source", "subtract")
                    if isinstance(edit.get(k), str)
                )
            op = {
                **op,
                "metadata": {k: catalog[k] for k in sorted(needed) if k in catalog},
            }
            bound = True
        result.append(op)
    if not bound:
        raise ValueError(
            "指定 run_id 时请使用 reward_edit 或对奖励项执行 multiply_field。"
        )
    return result
