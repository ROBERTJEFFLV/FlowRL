"""Static, independent single-agent EVAL cases. No simulator or modified scoring."""

import json
import math
import os
import secrets
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Literal
from xml.etree import ElementTree

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from tools.graph_patch import digest

from .runtime import ROOT
from .workspace import _decode, _name, _read

EXAMPLES = ROOT / "examples/eval_cases"
Positive = Annotated[float, Field(gt=0)]
Point = Annotated[list[float], Field(min_length=3, max_length=3)]
Name = Annotated[str, Field(min_length=1, max_length=96)]
Count = Annotated[int, Field(ge=1, le=64)]


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class _Fence(_Strict):
    min: Point
    max: Point


class _Scoring(_Strict):
    success: Literal["reach_goal"]
    goal_radius_m: Positive
    on_collision: Literal["fail", "continue"]


class _Scenario(_Strict):
    format: Literal["flowrl.eval/1"]
    waypoints: Annotated[list[Point], Field(min_length=2, max_length=128)]
    duration_s: Positive
    speed_m_s: Positive
    geofence: _Fence
    scoring: _Scoring


class Keep(_Strict):
    mode: Literal["keep"]
    duration_s: Positive | None = None
    speed_m_s: Positive | None = None


class Radial(_Strict):
    mode: Literal["radial"]
    center: Point
    radius: Positive
    count: Count
    replace_waypoints: StrictBool = False


class Parallel(_Strict):
    mode: Literal["parallel"]
    start: Point
    goal: Point
    count: Count
    spacing: Positive
    replace_waypoints: StrictBool = False


Layout = Annotated[Keep | Radial | Parallel, Field(discriminator="mode")]


def _check_route(points, fence):
    if len(set(map(tuple, points))) != len(points):
        raise ValueError("航点重合，请核对位置或间距。")
    for point in points:
        if not all(lo <= x <= hi for lo, x, hi in zip(fence.min, point, fence.max)):
            raise ValueError("航点超出原围栏，请调整布局。")


def _cases(doc, layout):
    source = _Scenario.model_validate(doc)
    if isinstance(layout, Keep):
        changes = layout.model_dump(exclude={"mode"}, exclude_none=True)
        if not changes:
            raise ValueError("请先确认 duration_s 或 speed_m_s。")
        return [{**doc, **changes}]
    if len(source.waypoints) > 2 and not layout.replace_waypoints:
        raise ValueError(
            "将替换多段航点，请先征得用户同意，再传 replace_waypoints=true。"
        )

    routes = []
    if isinstance(layout, Radial):
        x, y, z = layout.center
        for i in range(layout.count):
            theta = math.tau * i / layout.count
            dx, dy = math.cos(theta), math.sin(theta)
            # Keep cardinal rays on the exact boundary of a box.
            start = [
                x + layout.radius * (0 if abs(dx) < 1e-15 else dx),
                y + layout.radius * (0 if abs(dy) < 1e-15 else dy),
                z,
            ]
            routes.append([start, layout.center])
    else:
        dx, dy = [b - a for a, b in zip(layout.start[:2], layout.goal[:2])]
        length = math.hypot(dx, dy)
        if not length or not math.isfinite(length):
            raise ValueError("平行路线需要不重合的水平起终点，请确认方向。")
        for i in range(layout.count):
            offset = (i - (layout.count - 1) / 2) * layout.spacing
            routes.append(
                [
                    [x - (dy / length) * offset, y + (dx / length) * offset, z]
                    for x, y, z in (layout.start, layout.goal)
                ]
            )
    for route in routes:
        _check_route(route, source.geofence)
    # A shared radial target is intentional. Floating point underflow must
    # never silently turn two distinct starts into one.
    for column in (0,) if isinstance(layout, Radial) else (0, 1):
        if len({tuple(r[column]) for r in routes}) != layout.count:
            raise ValueError("线路重合，请增加半径或间距。")
    return [{**doc, "waypoints": route} for route in routes]


def _template(root, name):
    if not _name(name) or len(name) > 96:
        raise ValueError("请从 list_eval_templates 选择模板。")
    folder = root / name
    raw = _read(folder / "scenario.json", 65536)
    world = _read(folder / "world.xml", 65536)
    # This synthetic schema has no includes, resources or executable material.
    try:
        text = world.decode("utf-8")
        if "<!" in text:
            raise ValueError
        xml = ElementTree.fromstring(text)
        if (
            xml.tag != "world"
            or (xml.text or "").strip()
            or len(xml)
            or xml.attrib != {"format": "flowrl.eval/1", "unit": "m"}
        ):
            raise ValueError
    except (ValueError, ElementTree.ParseError):
        raise ValueError("只支持 flowrl.eval/1 独立合成场景的 world.xml。") from None
    doc = _decode(raw)
    try:
        source = _Scenario.model_validate(doc)
        if any(a >= b for a, b in zip(source.geofence.min, source.geofence.max)):
            raise ValueError("原围栏范围无效。")
        _check_route(source.waypoints, source.geofence)
    except ValidationError:
        raise ValueError("场景参数缺失或含未知字段，请核对模板和评分规则。") from None
    return doc, world, digest(raw + b"\0" + world)


def _export(root, name, cases, world):
    if not _name(name) or len(name) > 96:
        raise ValueError("输出目录必须是单个新名称。")
    target = root / name
    # Exclusive mkdir also rejects existing empty directories and symlinks.
    # Roll back only paths created by this call, never an existing tree.
    with ExitStack() as cleanup:
        try:
            target.mkdir(mode=0o700)
        except FileExistsError:
            raise ValueError("禁止覆盖已有目录或文件，请选择新名称。") from None
        cleanup.callback(target.rmdir)
        for i, case in enumerate(cases, 1):
            folder = target / f"case-{i:03d}"
            folder.mkdir(mode=0o700)
            cleanup.callback(folder.rmdir)
            raw = json.dumps(case, allow_nan=False, indent=2).encode() + b"\n"
            for filename, data in (("scenario.json", raw), ("world.xml", world)):
                path = folder / filename
                with path.open("xb") as stream:
                    cleanup.callback(path.unlink)
                    stream.write(data)
        cleanup.pop_all()


def register(tool, eval_cases: Path | None, *, write: bool):
    root = eval_cases if eval_cases is not None else EXAMPLES
    if root.is_symlink() or not root.is_dir():
        raise ValueError("--eval-cases 需要现有独立场景目录，不能使用链接。")
    root = root.resolve(strict=True)
    selected = root.stat()

    def check_root():
        if root.is_symlink() or not os.path.samestat(root.stat(), selected):
            raise ValueError("场景目录已更换，请重新启动 MCP。")

    export_enabled = write and eval_cases is not None
    plans = {}
    lock = Lock()

    @tool()
    def list_eval_templates() -> dict[str, Any]:
        """List independent synthetic cases and immutable rules. No simulator, no multi-agent validation."""
        check_root()
        templates = []
        for folder in sorted(root.iterdir()):
            if not _name(folder.name) or folder.is_symlink() or not folder.is_dir():
                continue
            if not (folder / "scenario.json").is_file():
                continue
            try:
                doc, _, revision = _template(root, folder.name)
            except (OSError, ValueError):
                continue
            templates.append(
                {"template_id": folder.name, "revision": revision, "scenario": doc}
            )
        return {
            "templates": templates,
            "export_enabled": export_enabled,
            "scope": "independent_single_agent",
        }

    @tool()
    def preview_eval_layout(template_id: Name, layout: Layout) -> dict[str, Any]:
        """Ask for missing values and consent before replacing multi-waypoint routes. No writes.
        radial uses center, radius and count from +X counterclockwise. parallel uses center-line
        start, goal, spacing and count. XYZ in m. keep changes only duration_s and/or speed_m_s.
        These are independent single-agent cases, not a coordinated simulation. Never modify scoring.
        """
        check_root()
        doc, _, revision = _template(root, template_id)
        cases = _cases(doc, layout)
        result = {
            "template_id": template_id,
            "revision": revision,
            "cases": cases,
            "export_enabled": export_enabled,
            "scope": "independent_single_agent",
        }
        if export_enabled:
            token = secrets.token_hex(16)
            with lock:
                if len(plans) >= 32:
                    del plans[next(iter(plans))]
                plans[token] = (template_id, revision, layout.model_copy(deep=True))
            result["plan_id"] = token
        return result

    if export_enabled:

        @tool(write=True)
        def export_eval_layout(
            plan_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")],
            output_name: Name,
        ) -> dict[str, Any]:
            """Requires --eval-cases and --allow-write. Consume a preview once, recheck both files,
            then create a NEW directory with one folder per independent case. Never start a simulation.
            """
            with lock:
                plan = plans.pop(plan_id, None)
            if not plan:
                raise ValueError("方案已失效，请重新预览。")
            name, expected, layout = plan
            check_root()
            doc, world, revision = _template(root, name)
            if revision != expected:
                raise ValueError("模板已变化，请重新预览。")
            cases = _cases(doc, layout)
            _export(root, output_name, cases, world)
            return {
                "output_name": output_name,
                "count": len(cases),
                "revision": revision,
                "scope": "independent_single_agent",
            }
