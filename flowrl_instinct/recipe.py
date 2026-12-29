"""A deliberately small, synthetic schema. No Hydra resolver or external file access."""

import hashlib
import json
import math
import re
from copy import deepcopy

from flowrl.contracts import Signal


class RecipeError(ValueError):
    def __init__(
        self,
        code,
        detail,
        suggestion="请核对演示配置的字段和取值",
        modules=("ILRecipe",),
    ):
        super().__init__(f"{detail}。{suggestion}")
        self.code, self.detail, self.suggestion, self.modules = (
            code,
            detail,
            suggestion,
            modules,
        )


def choices(*values):
    return ("inherit", *values)


CONTROL = choices("velocity", "angular_rate")
FRAME = choices("world", "body")
SPECS = {
    "ILTask": {"name": choices("V0", "V4", "V7")},
    "ILEnv": {
        "observation": choices("depth", "state"),
        "differentiable": choices("true", "false"),
    },
    "ILModel": {
        "encoder": choices("cnn", "mlp"),
        "control": CONTROL,
        "frame": FRAME,
        "pool": "inherit",
    },
    "ILLinear": {"width": "inherit", "activation": choices("relu", "tanh", "identity")},
    "ILController": {"control": CONTROL, "frame": FRAME},
    "ILAlgorithm": {"name": choices("ppo", "bptt"), "lr": "inherit"},
    "ILReward": {
        "name": choices("tracking", "effort"),
        "weight": "inherit",
        "control": CONTROL,
    },
    "ILLoss": {"name": choices("smooth", "tracking"), "weight": "inherit"},
    "ILRobot": {"name": choices("demo_quad", "demo_point")},
    "ILRuntime": {"seed": "inherit", "num_envs": "inherit", "steps": "inherit"},
}
GROUPS = dict(
    zip(
        SPECS,
        (
            "task",
            "env",
            "model",
            "layers",
            "controller",
            "algorithm",
            "rewards",
            "losses",
            "robot",
            "runtime",
        ),
        strict=True,
    )
)
SERIES = {"layers", "losses", "rewards"}
LIMITS = {
    "seed": (0, 2**31 - 1),
    "num_envs": (1, 65536),
    "steps": (1, 1000000),
    "width": (1, 8192),
    "pool": (1, 64),
    "lr": (1e-12, 1),
    "weight": (-1e6, 1e6),
}
PRESETS = ("V0", "V4", "V7")


def _loader():
    try:
        import yaml
    except ImportError:
        raise RecipeError(
            "dependency", "缺少 PyYAML", "请在使用配方的解释器安装 PyYAML"
        ) from None
    return yaml


def _decode(text):
    yaml = _loader()
    if type(text) is not str or len(text) > 32768 or "${" in text:
        raise RecipeError("yaml", "仅支持有长度限制的静态 YAML 文本")

    class Loader(yaml.SafeLoader):
        def construct_scalar(self, node):
            # PyYAML 1.1 otherwise turns 010 into 8, 1:30 into 90 and yes into True.
            tag = node.tag.rsplit(":", 1)[-1]
            if (
                (
                    tag == "int"
                    and not re.fullmatch(r"[+-]?(?:0|[1-9][0-9]*)", node.value)
                )
                or (tag == "float" and (":" in node.value or "_" in node.value))
                or (tag == "bool" and node.value not in ("true", "false"))
            ):
                raise RecipeError("yaml", "请使用十进制数字和明确的 true 或 false")
            return super().construct_scalar(node)

        def construct_mapping(self, node, deep=False):
            result = {}
            for k, v in node.value:
                key = self.construct_object(k, deep=True)
                if type(key) is not str or key in result or key == "<<":
                    raise RecipeError("yaml", "不允许重复键、合并或非字符串键")
                result[key] = self.construct_object(v, deep=True)
            return result

    try:
        depth = 0
        for n, event in enumerate(yaml.parse(text, Loader=Loader)):
            if (
                n > 2048
                or getattr(event, "anchor", None)
                or getattr(event, "tag", None)
                or getattr(event, "tags", None)
                or isinstance(event, yaml.AliasEvent)
            ):
                raise RecipeError("yaml", "禁止标签、锚点、别名或过大的配置")
            if isinstance(event, yaml.events.CollectionStartEvent):
                depth += 1
            if isinstance(event, yaml.events.CollectionEndEvent):
                depth -= 1
            if depth > 8:
                raise RecipeError("yaml", "配置嵌套过深")
        return yaml.load(text, Loader=Loader)
    except (yaml.YAMLError, OverflowError, ValueError, RecursionError) as error:
        if isinstance(error, RecipeError):
            raise
        raise RecipeError("yaml", "无法读取静态 YAML") from None


def _field(kind, key, value, *, node):
    rule = SPECS[kind][key]
    if key == "differentiable":
        if node and value in ("true", "false"):
            return value == "true"
        if type(value) is bool:
            return value
    elif isinstance(rule, tuple):
        if type(value) is str and value in rule[1:]:
            return value
    else:
        integer = key not in ("weight", "lr")
        if node and type(value) is str and len(value) <= 48:
            if re.fullmatch(r"[0-9]+", value):
                value = int(value)
            elif not integer and re.fullmatch(
                r"[+-]?(?:[0-9]+[.]?[0-9]*|[.][0-9]+)(?:[eE][+-]?[0-9]+)?", value
            ):
                value = float(value)
        lo, hi = LIMITS[key]
        if (
            type(value) in (int, float)
            and (not integer or type(value) is int)
            and lo <= value <= hi
            and math.isfinite(value)
        ):
            return value
    raise RecipeError("field", f"{kind}.{key} 取值无效", modules=(kind,))


def _row(kind, values, *, node=False):
    if type(values) is not dict or values.keys() - SPECS[kind].keys():
        raise RecipeError("field", f"{kind} 包含未登记字段", modules=(kind,))
    return {
        key: _field(kind, key, value, node=node)
        for key, value in values.items()
        if not (node and value == "inherit")
    }


def _groups(defaults):
    options = {
        "task": PRESETS,
        "algorithm": ("ppo", "bptt"),
        "robot": ("demo_quad", "demo_point"),
    }
    if type(defaults) is not list or len(defaults) > 4:
        raise RecipeError("defaults", "defaults 应为已登记的组列表")
    groups = {}
    for i, entry in enumerate(defaults):
        if entry == "_self_" and i == len(defaults) - 1:
            continue
        if type(entry) is not dict or len(entry) != 1:
            raise RecipeError("defaults", "只允许登记组，_self_ 须放在最后")
        key, value = next(iter(entry.items()))
        if key in groups or key not in options or value not in options[key]:
            raise RecipeError("defaults", "未登记或重复的配置组")
        groups[key] = {"name": value}
    return groups


def load_yaml(text):
    data = (
        {}
        if isinstance(text, str) and len(text) <= 32768 and not text.strip()
        else _decode(text)
    )
    if type(data) is not dict or data.keys() - (set(GROUPS.values()) | {"defaults"}):
        raise RecipeError("group", "请使用演示配方中已登记的配置组")
    _groups(data.get("defaults", []))
    for kind, group in GROUPS.items():
        if group not in data:
            continue
        if group not in SERIES:
            _row(kind, data[group])
            continue
        if type(data[group]) is not list or len(data[group]) > 32:
            raise RecipeError("series", f"{group} 应为不超过 32 项的列表")
        for item in data[group]:
            _row(kind, item)
            if set(item) != set(SPECS[kind]):
                raise RecipeError("series", f"{group} 含不完整声明")
    return data


def dump_yaml(data):
    text = _loader().safe_dump(data, sort_keys=False, allow_unicode=True)
    load_yaml(text)
    return text


def seed_recipe(preset="V0", yaml_text=""):
    if preset not in PRESETS:
        raise RecipeError("task", "未知演示任务")
    load_yaml(yaml_text)
    return {"preset": preset, "yaml_text": yaml_text, "overrides": []}


def extend_recipe(recipe, kind, params):
    if (
        kind not in SPECS
        or type(recipe) is not dict
        or type(recipe.get("overrides")) is not list
    ):
        raise RecipeError("wire", "请从 ILRecipe 串联登记节点")
    _row(kind, params, node=True)
    if len(recipe["overrides"]) >= 96:
        raise RecipeError("limit", "最多串联 96 个节点")
    return {**recipe, "overrides": [*recipe["overrides"], (kind, deepcopy(params))]}


# Demonstration contracts only. These constants do not describe an installed
# external task and never authorize simulator access.
TASKS = {
    "V0": ("ppo", "velocity", "world"),
    "V4": ("bptt", "velocity", "world"),
    "V7": ("bptt", "angular_rate", "body"),
}


def control_signal(control, frame):
    return Signal(
        shape=("B", 3),
        quantity=control,
        unit={"velocity": "m/s", "angular_rate": "rad/s"}[control],
        frame=frame,
    )


def _preset(task):
    algorithm, control, frame = TASKS[task]
    return {
        "task": {"name": task},
        "env": {"observation": "depth", "differentiable": algorithm == "bptt"},
        "model": {"encoder": "cnn", "control": control, "frame": frame, "pool": 4},
        "controller": {"control": control, "frame": frame},
        "algorithm": {"name": algorithm, "lr": 0.0003},
        "layers": [{"width": 64, "activation": "relu"}],
        "rewards": [{"name": "tracking", "weight": 1, "control": control}],
        "losses": [{"name": "smooth", "weight": 0.1}],
        "robot": {"name": "demo_quad"},
        "runtime": {"seed": 0, "num_envs": 1, "steps": 8},
    }


def _validate(c):
    task = c["task"]["name"]
    algorithm, control, frame = TASKS[task]
    if c["algorithm"]["name"] != algorithm:
        raise RecipeError(
            "algorithm",
            f"{task} 演示配方要求 {algorithm}",
            "同步选择任务、算法和物理梯度",
            ("ILTask", "ILAlgorithm", "ILEnv"),
        )
    if algorithm == "bptt" and not c["env"]["differentiable"]:
        raise RecipeError(
            "gradient", "BPTT 需要可微物理", "检查环境与算法", ("ILEnv", "ILAlgorithm")
        )
    if (c["env"]["observation"], c["model"]["encoder"]) not in {
        ("depth", "cnn"),
        ("state", "mlp"),
    }:
        raise RecipeError(
            "observation",
            "观测类型与编码器不兼容",
            "深度图接 CNN，状态向量接 MLP",
            ("ILEnv", "ILModel"),
        )
    actual = control_signal(c["controller"]["control"], c["controller"]["frame"])
    expected = control_signal(control, frame)
    if actual != control_signal(c["model"]["control"], c["model"]["frame"]):
        raise RecipeError(
            "control",
            "同宽的控制量或参考系不兼容",
            "同步修改策略、控制器和奖励",
            ("ILModel", "ILController", "ILReward"),
        )
    for group, module in (("rewards", "ILReward"), ("losses", "ILLoss")):
        names = [r["name"] for r in c[group]]
        if len(names) != len(set(names)):
            raise RecipeError(
                "duplicate", "同一组内不允许重复名称", "合并或移除重复项", (module,)
            )
    if any(r["control"] != actual.quantity for r in c["rewards"]):
        raise RecipeError(
            "cost",
            "奖励依赖的控制量不匹配",
            "同时检查控制器、策略、代价及任务",
            ("ILReward", "ILModel", "ILController", "ILTask"),
        )
    if expected != actual:
        raise RecipeError(
            "task_control",
            f"{task} 演示任务要求 {expected.quantity} {expected.unit} {expected.frame}",
            "请核对任务及控制接口",
            ("ILTask", "ILController", "ILModel", "ILReward"),
        )
    if task == "V0":
        if any(r["name"] != "tracking" for r in c["rewards"]):
            raise RecipeError(
                "extension",
                "V0 尚未登记额外奖励接口",
                "请移除扩展项",
                ("ILReward", "ILTask"),
            )
        if not any(r["name"] == "smooth" for r in c["losses"]):
            raise RecipeError(
                "smooth",
                "V0 需要显式声明平滑项",
                "可将 smooth.weight 明确置零",
                ("ILAlgorithm", "ILLoss"),
            )
    return {
        "quantity": actual.quantity,
        "unit": actual.unit,
        "frame": actual.frame,
        "shape": list(actual.shape),
        "needs_physics_grad": algorithm == "bptt",
        "smooth_weight": next(
            (r["weight"] for r in c["losses"] if r["name"] == "smooth"), None
        ),
        "native_sampler_verified": False,
        "native_optimizer_verified": False,
    }


def compile_recipe(recipe):
    if type(recipe) is not dict or set(recipe) != {"preset", "yaml_text", "overrides"}:
        raise RecipeError("wire", "请连接 ILRecipe 配方")
    ops = recipe["overrides"]
    if recipe["preset"] not in PRESETS or type(ops) is not list or len(ops) > 96:
        raise RecipeError("wire", "配方来源无效")
    raw = load_yaml(recipe["yaml_text"])
    defaults = _groups(raw.pop("defaults", []))
    base = defaults | raw
    task = (
        raw.get("task", {}).get("name")
        or defaults.get("task", {}).get("name")
        or recipe["preset"]
    )
    edits = []
    for op in ops:
        if (
            not isinstance(op, (list, tuple))
            or len(op) != 2
            or not isinstance(op[0], str)
            or op[0] not in SPECS
        ):
            raise RecipeError("wire", "节点记录无效")
        kind, values = op
        fields = _row(kind, values, node=True)
        if fields or kind == "ILLinear":
            if kind == "ILTask":
                task = fields["name"]
            edits.append((GROUPS[kind], fields))
    config = _preset(task)
    for group in base:
        if group not in SERIES:
            config[group].update(defaults.get(group, {}))
            config[group].update(raw.get(group, {}))
        else:
            config[group] = base[group]
    config["task"]["name"] = task
    cursor = {}
    for group, fields in edits:
        if group not in SERIES:
            config[group].update(fields)
            continue
        rows = config[group]
        if group == "layers":
            index = cursor.get(group, 0)
            cursor[group] = index + 1
            if not fields:
                continue
            if index > len(rows):
                raise RecipeError("series", "新增层之前缺少完整的中间层定义")
        else:
            if "name" not in fields and len(rows) != 1:
                raise RecipeError("series", "有多个项时必须明确指定名称")
            name = fields.get("name") or rows[0]["name"]
            index = next(
                (i for i, r in enumerate(rows) if r["name"] == name), len(rows)
            )
            if (group, name) in cursor:
                raise RecipeError("duplicate", "不能重复声明同名奖励或损失")
            cursor[group, name] = True
        if index == len(rows):
            rows.append({})
        rows[index].update(fields)
    text = dump_yaml(config)
    contract = _validate(config)
    canonical = json.dumps(
        config, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return {
        "stage": "plan",
        "synthetic": True,
        "executed": False,
        "config": config,
        "contract": contract,
        "yaml": text,
        "revision": hashlib.sha256(canonical).hexdigest(),
    }
