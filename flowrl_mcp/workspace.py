"""Session state, snapshot checks and access to operator-selected directories."""

import os
import re
import secrets
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path

from tools import graph_patch

from . import graphs, reports, runtime, smoke

_GRAPH_LIMIT = 4 * 1024 * 1024
_REPORT_LIMIT = 32 * 1024 * 1024


def _name(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[\w-][\w .()-]{0,159}", value))


def _read(path, limit):
    # Fail closed for aliases, FIFOs, oversized or truncated JSON.
    if path.parent.is_symlink() or not path.is_file() or path.is_symlink():
        raise ValueError("Expected a regular local file. Check list_assets and avoid symlinks.")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("Expected a regular file without hard links within the size limit.")
        raw = f.read(limit + 1)
    if len(raw) != info.st_size:
        raise ValueError("File changed while reading. Retry after saving.")
    return raw


def _decode(raw):
    try:
        return graph_patch.decoder.decode(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise ValueError(
            "Expected finite UTF-8 JSON with unique keys. Check the saved export."
        ) from None


def _report(path):
    return _decode(_read(path, _REPORT_LIMIT))


def _runs(root):
    # Accept <run>/report.json and <group>/<run>/report.json only.
    for folder in root.iterdir():
        if not _name(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        if (folder / "report.json").is_file():
            if not (folder / "report.json").is_symlink():
                yield folder.name
            continue
        for run in folder.iterdir():
            report = run / "report.json"
            if _name(run.name) and not run.is_symlink() and not report.is_symlink() and report.is_file():
                yield run.relative_to(root).as_posix()


@dataclass(frozen=True)
class Transition:
    graph: str
    before: str
    after: str
    edits: list[dict] | None  # None means restore an exact backup.
    reward_node: str | None = None  # When present, edits is the validated final term array.


class Workspace:
    def __init__(self, graph_dir: Path, run_dir: Path | None = None, *, write=False, allow_smoke=False):
        self.graph_dir = graph_dir.resolve(strict=True)
        self.run_dir = run_dir.resolve(strict=True) if run_dir else None
        if not self.graph_dir.is_dir() or (self.run_dir and not self.run_dir.is_dir()):
            raise ValueError("Select existing directories for exports and reports.")
        if allow_smoke and self.run_dir is None:
            raise ValueError("Smoke tests require an explicit --runs directory.")
        self.write = write
        self.allow_smoke = allow_smoke
        self.plans = {}
        self.undos = {}
        self.previewed = None

    def assets(self, kind, offset, limit):
        if kind == "graphs":
            names = sorted(
                p.name
                for p in self.graph_dir.glob("*.json")
                if _name(p.name) and not p.is_symlink() and p.is_file()
            )
        else:
            names = sorted(_runs(self.run_dir), reverse=True) if self.run_dir else []
        end = offset + limit
        return dict(
            kind=kind,
            items=names[offset:end],
            total=len(names),
            next_offset=end if end < len(names) else None,
            reports_enabled=self.run_dir is not None,
            write_enabled=self.write,
            smoke_enabled=self.allow_smoke,
        )

    def graph(self, name):
        if not _name(name) or not name.endswith(".json"):
            raise ValueError("Use the graph filename from list_assets, without directories.")
        path = self.graph_dir / name
        raw = _read(path, _GRAPH_LIMIT)
        doc = _decode(raw)
        graphs.check_document(doc)
        return path, raw, doc

    def report(self, run_id):
        if self.run_dir is None:
            raise ValueError("Restart with --runs pointing to a directory of FlowRL runs.")
        parts = run_id.split("/")
        if not 1 <= len(parts) <= 2 or not all(map(_name, parts)):
            raise ValueError("Use a run ID from list_assets, without report.json.")
        path = self.run_dir
        for part in parts:
            path /= part
            if path.is_symlink():
                raise ValueError("Symlinks are not allowed in run IDs.")
        return _report(path / "report.json")

    @staticmethod
    def _remember(store, transition):
        token = secrets.token_hex(16)
        store[token] = transition
        if len(store) > 32:
            del store[next(iter(store))]
        return token

    def preview(self, graph, edits):
        _, raw, _ = self.graph(graph)
        return self._preview(graph, raw, edits)

    def preview_reward(self, graph, revision, node_id, edits, metadata=None):
        from .reward_edit import edit_terms

        _, raw, doc = self.graph(graph)
        if graph_patch.digest(raw) != revision:
            raise ValueError("Stale revision. Inspect the graph and preview again.")
        terms, warnings = edit_terms(graphs.reward_input(doc, node_id), edits, metadata)
        result = self._preview(graph, raw, terms, reward_node=node_id)
        result["warnings"] = warnings
        return result

    def _preview(self, graph, raw, edits, *, reward_node=None):
        if reward_node is None:
            body, changes = graphs.preview(raw, edits)
        else:
            body, changes = graphs.preview_reward(raw, reward_node, edits)
        if len(body) > _GRAPH_LIMIT:
            raise ValueError("Proposed file exceeds the graph size limit.")
        before, after = graph_patch.digest(raw), graph_patch.digest(body)
        result = dict(
            graph=graph,
            current=before,
            proposed=after,
            changes=changes,
            written=False,
            write_enabled=self.write,
        )
        try:
            result["check"] = runtime.invoke(body)
        except runtime.RuntimeUnavailable as exc:
            result["check"] = dict(ok=False, unavailable=True, message=str(exc))
        if self.write and before != after and result["check"]["ok"]:
            result["plan_id"] = self._remember(
                self.plans, Transition(graph, before, after, edits, reward_node)
            )
        return result

    def commit(self, token, *, undo=False):
        store = self.undos if undo else self.plans
        if not self.write or token not in store:
            raise ValueError("Unknown or expired operation. Check the graph and preview again.")
        op = store[token]
        path, raw, _ = self.graph(op.graph)
        if graph_patch.digest(raw) != op.before:
            raise ValueError("Stale revision. Inspect the graph and preview again.")
        if undo:
            body = _read(graph_patch.backup(path, op.after, op.before), _GRAPH_LIMIT)
        elif op.reward_node is not None:
            body, _ = graphs.preview_reward(raw, op.reward_node, op.edits)
        else:
            body, _ = graphs.preview(raw, op.edits)
        if graph_patch.digest(body) != op.after:
            raise ValueError("Preview or backup digest mismatch. Nothing written.")
        check = runtime.invoke(body)
        if not check["ok"]:
            return dict(written=False, check=check)
        graph_patch.commit(path, raw, body)
        del store[token]
        result = dict(graph=op.graph, previous=op.before, current=op.after, written=True)
        if not undo:
            result["undo_id"] = self._remember(
                self.undos, Transition(op.graph, op.after, op.before, None)
            )
        return result

    def run(self, graph, revision, mode):
        if not self.allow_smoke or not self.run_dir:
            raise ValueError("Smoke tests are disabled.")
        _, raw, doc = self.graph(graph)
        if graph_patch.digest(raw) != revision:
            raise ValueError("Stale revision. Inspect the saved graph again.")
        if mode == "train" and self.previewed != (graph, revision):
            raise ValueError("Run preview successfully on this exact graph revision first.")
        self.previewed = None
        # Reserve a private group. The engine creates its own unique child run.
        group = Path(tempfile.mkdtemp(prefix="mcp-", dir=self.run_dir))
        try:
            body = smoke.prepare(doc, mode, group)
            check = runtime.invoke(body)
            if not check["ok"]:
                return dict(executed=False, check=check)
            code = runtime.invoke(body, execute=True)["exit_code"]
            paths = list(group.glob("*/report.json"))
            if len(paths) != 1:
                raise ValueError(
                    "No unique report. Check the configured device and FlowRL runtime locally."
                )
            report = _report(paths[0])
            summary = reports.summarize(report)
            ok = (
                code == 0
                and summary["status"] == "completed"
                and summary["mode"] == mode
                and (
                    summary["history_count"] == 1 and summary["last_update"].get("optimizer_steps") == 1
                    if mode == "train"
                    else bool(report.get("sample"))
                )
            )
            if ok and mode == "preview":
                self.previewed = (graph, revision)
            return dict(
                executed=True,
                ok=ok,
                revision=revision,
                summary=summary,
                run_id=paths[0].parent.relative_to(self.run_dir).as_posix(),
            )
        finally:
            if not any(group.iterdir()):
                group.rmdir()
