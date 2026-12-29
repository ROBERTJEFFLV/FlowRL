"""Read only registered Python definitions. Never import or instantiate a requested node."""

import ast
import sys
from functools import lru_cache
from pathlib import Path
from types import FunctionType
from weakref import WeakKeyDictionary

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field


class SourceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    node_type: str = Field(min_length=1, max_length=256)
    variant: str | None = None


_ROOT = Path(__file__).resolve().parents[1]
_FACTORY = "codefy/nodes/canvas_nodes.py"
_CANVAS = "flowrl/canvas.py"
_VARIANTS = {
    "RLLayer": "kind",
    "RLMath": "op",
    "RLDetach": "mode",
    "RLJoin": "axis",
    "RLOptimize": "optimizer",
}
# Operators that delegate part or all of their work outside Frame.compute.
_HELPERS = {
    "RLLayer": ("CanvasLearner.model",),
    "RLCall": ("CanvasLearner.model",),
    "RLNetwork": ("CanvasLearner.model", "CanvasLearner._network_owner"),
    "RLTarget": ("CanvasLearner.model",),
    "RLState": ("CanvasLearner.model",),
    "RLGRU": ("CanvasLearner.model", "Frame.gate_formula"),
    "RLLSTM": ("CanvasLearner.model", "Frame.gate_formula"),
    "RLDelay": ("CanvasLearner.model",),
    "RLClip": ("CanvasLearner.clip", "gae"),
    "RLGAE": ("gae",),
    "RLReturn": ("elapsed_discount",),
    "RLSample": ("CanvasLearner.decide", "Frame.policy", "Frame.value"),
    "RLReplay": ("CanvasLearner._sample_replay", "CanvasLearner._new_replay"),
    "RLParameters": ("CanvasLearner.build",),
    "RLOptimize": ("CanvasLearner.optimize", "CanvasLearner.build"),
}


@lru_cache(maxsize=64)
def _parse(path, mtime):
    text = path.read_text(encoding="utf-8")
    return ast.parse(text), text.splitlines()


def _source(path):
    path = Path(path).resolve(strict=True)
    name = path.relative_to(_ROOT).as_posix()
    if path.suffix != ".py" or (
        name not in {"flowrl_instinct/recipe.py", "flowrl_instinct/runtime.py"}
        and not name.startswith(
            (
                "codefy/nodes/",
                "flowrl/",
                "vendor/CodefyUI/backend/app/nodes/",
                "vendor/CodefyUI/backend/app/custom_nodes/",
            )
        )
    ):
        raise ValueError("not a node implementation")
    tree, lines = _parse(path, path.stat().st_mtime_ns)
    return name, tree, lines


def _definition(tree, qualified):
    for name in qualified.split("."):
        tree = next(child for child in tree.body if getattr(child, "name", None) == name)
    return tree


def _section(source, node, title):
    name, _, lines = source
    line = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])
    return {
        "title": title,
        "path": name,
        "line": line,
        "code": "\n".join(lines[line - 1 : node.end_lineno]),
    }


def _factory_fields(tree, name):
    for item in tree.body:
        if (
            isinstance(item, ast.For)
            and isinstance(item.iter, ast.Tuple)
            and any(isinstance(k, ast.Constant) and k.value == name for k in item.iter.elts)
        ):
            return item
        if isinstance(item, ast.Expr) and isinstance(item.value, ast.Call):
            call = item.value
            if (
                isinstance(call.func, ast.Name)
                and call.func.id == "expression"
                and isinstance(call.args[0], ast.Constant)
                and call.args[0].value == name
            ):
                return item
    raise ValueError("missing expression declaration")


def _expression_sections(source, name, variant):
    fields = _factory_fields(source[1], name)
    suffix = ""
    if variant is not None:
        # Only literal choices declared by this operator's factory can be selected.
        key = _VARIANTS.get(name)
        if not key or not isinstance(fields, ast.Expr):
            raise HTTPException(422, "invalid_variant")
        options = next(
            (
                arg.value.value
                for arg in fields.value.keywords
                if arg.arg == key and isinstance(arg.value, ast.Constant)
            ),
            "",
        )
        if not variant or variant not in options.split("|"):
            raise HTTPException(422, "invalid_variant")
        suffix = f" · {key}={variant}"

    canvas = _source(_ROOT / _CANVAS)
    sections = []
    compute = _definition(canvas[1], "Frame.compute")
    for branch in compute.body:
        if isinstance(branch, ast.If) and isinstance(branch.test, ast.Compare):
            condition = branch.test
            if (
                isinstance(condition.left, ast.Name)
                and condition.left.id == "k"
                and isinstance(condition.ops[0], (ast.Eq, ast.In))
                and any(
                    isinstance(c, ast.Constant) and c.value == name for c in ast.walk(condition)
                )
            ):
                sections.append(_section(canvas, branch, "Frame.compute" + suffix))
                break
    if name == "RLSoftUpdate":
        update = _definition(canvas[1], "CanvasLearner.update")
        branch = next(
            n
            for n in ast.walk(update)
            if isinstance(n, ast.If) and ast.unparse(n.test) == "op.kind == 'RLSoftUpdate'"
        )
        sections.append(_section(canvas, branch, "CanvasLearner.update"))
    for helper in _HELPERS.get(name, ()):
        sections.append(_section(canvas, _definition(canvas[1], helper), helper + suffix))
    if name in ("RLLoop", "RLLoopFields"):
        loops = _source(_ROOT / "flowrl/loops.py")
        sections.append(_section(loops, _definition(loops[1], "unroll"), "unroll"))
    if name == "RLPendulum":
        physics = _source(_ROOT / "flowrl/pendulum.py")
        sections.append(
            _section(physics, _definition(physics[1], "Dynamics.__call__"), "Dynamics.__call__")
        )
    if not sections:
        raise ValueError("missing computation branch")
    sections.append(_section(source, fields, f"{name} · fields"))
    sections.append(_section(source, _definition(source[1], "expression"), "expression"))
    return sections


def _recipe_sections(source, cls, execute):
    # Follow only the fixed compiler imported by these trusted node definitions.
    compiler = _source(_ROOT / "flowrl_instinct/recipe.py")
    name = cls.NODE_NAME
    sections = [execute]
    if name in ("ILRecipe", "InstinctRun"):
        sections.append(_section(source, _definition(source[1], name), name))
        helpers = (
            ("seed_recipe", "load_yaml")
            if name == "ILRecipe"
            else ("compile_recipe", "_validate")
        )
    else:
        fields = next(
            stmt.value
            for stmt in compiler[1].body
            if isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Dict)
            and any(isinstance(t, ast.Name) and t.id == "SPECS" for t in stmt.targets)
        )
        key, value = next(
            (key, value)
            for key, value in zip(fields.keys, fields.values)
            if isinstance(key, ast.Constant) and key.value == name
        )
        sections.append(
            {
                "title": f"SPECS · {name}",
                "path": compiler[0],
                "line": key.lineno,
                "code": "\n".join(compiler[2][key.lineno - 1 : value.end_lineno]),
            }
        )
        sections.append(
            _section(
                source,
                _definition(source[1], "_Override.define_params"),
                "define_params",
            )
        )
        helpers = ("extend_recipe", "_field")
    if name == "InstinctRun":
        runtime = _source(_ROOT / "flowrl_instinct/runtime.py")
        sections.append(_section(runtime, _definition(runtime[1], "run_plan"), "run_plan"))
    for helper in helpers:
        sections.append(_section(compiler, _definition(compiler[1], helper), helper))
    return sections


_extra_sections = WeakKeyDictionary()


def register_source_section(node_class, title: str, function):
    """Trusted, in-process plugin hook. No HTTP registration or caller-supplied path."""
    if not isinstance(node_class, type) or not isinstance(function, FunctionType):
        raise TypeError("pass a node class and a loaded Python function")
    if not isinstance(title, str) or not title.strip() or len(title) > 120:
        raise ValueError("invalid section title")
    source = _source(function.__code__.co_filename)
    definition = _definition(source[1], function.__qualname__)
    section = _section(source, definition, title)
    if section["line"] != function.__code__.co_firstlineno:
        raise ValueError("reload the plugin before registering this function")
    items = _extra_sections.setdefault(node_class, {})
    if title in items:
        raise ValueError("duplicate source section")
    items[title] = section

    def unregister():
        if items.get(title) is section:
            del items[title]

    return unregister


def registered_source(request: SourceRequest):
    # The optional CodefyUI runtime supplies its own registry. Do not rediscover nodes.
    from app.core.node_registry import registry

    cls = registry.get(request.node_type)
    if cls is None:
        raise HTTPException(404, "node_unregistered")
    try:
        owner = next(base for base in cls.__mro__ if "execute" in vars(base))
        method = vars(owner)["execute"]
        implementation = _source(method.__code__.co_filename)
        execute = _section(
            implementation, _definition(implementation[1], method.__qualname__), method.__qualname__
        )
        # ABCMeta gives classes made by type() the module "abc". Follow their
        # loaded base method, then verify the factory actually exported this class.
        if (
            implementation[0] == _FACTORY
            and owner.__name__ == "_Expression"
            and method.__globals__.get(cls.__name__) is cls
        ):
            sections = _expression_sections(implementation, cls.__name__, request.variant)
            sections.append(execute)
        elif (
            implementation[0] == "codefy/nodes/instinct_nodes.py"
            and method.__globals__.get(cls.__name__) is cls
        ):
            if request.variant is not None:
                raise HTTPException(422, "invalid_variant")
            sections = _recipe_sections(implementation, cls, execute)
        else:
            source = _source(vars(sys.modules[cls.__module__])["__file__"])
            if request.variant is not None:
                raise HTTPException(422, "invalid_variant")
            sections = [
                execute,
                _section(source, _definition(source[1], cls.__qualname__), cls.__qualname__),
            ]
    except (
        AttributeError,
        KeyError,
        OSError,
        StopIteration,
        SyntaxError,
        TypeError,
        ValueError,
    ) as exc:
        raise HTTPException(422, "source_unavailable") from exc
    sections.extend(_extra_sections.get(cls, {}).values())
    return {"node_type": request.node_type, "sections": sections}
