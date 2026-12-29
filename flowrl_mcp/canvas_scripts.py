"""Live-only PythonScript metadata and static checks. Never evaluate source."""

import ast
import warnings

# Mirrors CodefyUI DataType except the reserved TRIGGER. The separate MCP
# environment can advertise this list without importing the editor or torch.
PORT_TYPES = (
    "TENSOR",
    "MODEL",
    "DATASET",
    "DATALOADER",
    "OPTIMIZER",
    "LOSS_FN",
    "SCALAR",
    "STRING",
    "IMAGE",
    "LIST",
    "ANY",
    "TRANSFORM",
)
SCRIPT_KEYS = {"code", "input_ports", "output_ports", "input_types", "output_types"}


class ScriptError(ValueError):
    """Fixed public reason, with no source, AST text or exception body."""


def _entry(code: str) -> None:
    try:
        from app.core.script_policy import ScriptPolicyError, validate_script_source
    except ImportError:
        raise ScriptError("当前编辑器缺少原生脚本静态检查，不能接收代码。") from None
    try:
        # Syntax warnings and exception traces may include source excerpts.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            validate_script_source(code)
            tree = ast.parse(code)
    except (ScriptPolicyError, ValueError, SyntaxError, OverflowError, RecursionError, TypeError):
        raise ScriptError("脚本未通过原生静态策略，请检查语法、长度、入口与受限调用。") from None
    entries = [f for f in tree.body if getattr(f, "name", None) == "run"]
    if len(entries) != 1 or not isinstance(entries[0], ast.FunctionDef):
        raise ScriptError("需要唯一定义的同步入口 def run(inputs, params)。")
    fn = entries[0]
    args = fn.args
    if (
        fn.decorator_list
        or args.vararg
        or args.kwarg
        or args.kwonlyargs
        or args.defaults
        or [a.arg for a in args.posonlyargs + args.args] != ["inputs", "params"]
        or any(
            isinstance(n, ast.Name) and n.id == "run" and isinstance(n.ctx, (ast.Store, ast.Del))
            for n in tree.body
            if not isinstance(n, ast.FunctionDef)
            for n in ast.walk(n)
        )
    ):
        raise ScriptError("入口应为未装饰、未覆盖的 def run(inputs, params)。")


def _ports(params, previous, direction, prefix, default):
    size_key, types_key = f"{direction}_ports", f"{direction}_types"
    size = params.get(size_key, len(previous) or 1)
    if type(size) is not int or not 1 <= size <= 8:
        raise ScriptError("脚本输入和输出端口数量必须是 1 至 8 的整数。")
    if types_key in params:
        raw = params[types_key]
        types = raw.split(",") if isinstance(raw, str) else raw
        if not isinstance(types, list) or not 1 <= len(types) <= size:
            raise ScriptError("端口类型列表须为非空数组或逗号分隔字符串，长度不可超过对应端口数。")
        types = [item.strip().upper() for item in types]
    else:
        types = list(previous.values())[:size] or [default]
    if any(name not in PORT_TYPES for name in types):
        raise ScriptError("脚本端口类型无效，请用 discover_nodes 中列出的数据类型。")
    # Match resolve_port_types. Canonicalize count changes too, so hidden CSV
    # suffixes in the old document cannot reappear after a later expansion.
    types += [types[-1]] * (size - len(types))
    if types_key in params or size_key in params:
        params[types_key] = ",".join(types)
    return {f"{prefix}{i}": t for i, t in enumerate(types, start=1)}


def script_params(values, inputs, outputs, *, creating):
    """Validate only explicitly supplied source. Current port metadata suffices."""
    if values.keys() - SCRIPT_KEYS:
        raise ScriptError("只允许整体替换脚本 code 或修改端口数量和类型。")
    if creating or "code" in values:
        if not isinstance(values.get("code"), str) or not values["code"].strip():
            raise ScriptError("请在 code 中提供包含 run(inputs, params) 的完整脚本。")
        _entry(values["code"])
    params = values.copy()
    for previous, prefix in ((inputs, "in"), (outputs, "out")):
        if not creating and (
            not 1 <= len(previous) <= 8
            or list(previous) != [f"{prefix}{i + 1}" for i in range(len(previous))]
        ):
            raise ScriptError("已有脚本端口不可核实，请重新读取当前画布。")
    updated_inputs = _ports(params, inputs, "input", "in", "TENSOR")
    updated_outputs = _ports(params, outputs, "output", "out", "ANY")
    return params, updated_inputs, updated_outputs
