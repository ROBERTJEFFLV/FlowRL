"""Declarative recipe nodes. Importing the editor never imports an external simulator."""

from app.core.loop_control import stop_checker
from app.core.node_base import BaseNode
from app.core.node_base import DataType as D
from app.core.node_base import ParamDefinition as Param
from app.core.node_base import ParamType as T
from app.core.node_base import PortDefinition as Port

from flowrl_instinct.recipe import (
    SPECS,
    RecipeError,
    compile_recipe,
    extend_recipe,
    seed_recipe,
)


class _RecipeNode(BaseNode):
    CATEGORY = "FlowRL"
    cacheable = False
    align_inputs = False

    @classmethod
    def define_inputs(cls):
        return [Port("recipe", D.ANY, "前一节点的配方")]

    @classmethod
    def define_outputs(cls):
        return [Port("recipe", D.ANY, "接到下一个配置节点或 InstinctRun")]


class ILRecipe(_RecipeNode):
    NODE_NAME = "ILRecipe"
    DESCRIPTION = "选择演示配方，按需粘贴登记字段的 YAML。"

    @classmethod
    def define_inputs(cls):
        return []

    @classmethod
    def define_params(cls):
        return [
            Param("preset", T.SELECT, "V0", "演示预设", options=["V0", "V4", "V7"]),
            Param("yaml_text", T.STRING, "", "YAML 文本，不接受文件路径或动态表达式"),
        ]

    @staticmethod
    def seed(params):
        if type(params) is not dict or params.keys() - {"preset", "yaml_text"}:
            raise RecipeError("field", "ILRecipe 只接受 preset 和 yaml_text")
        return seed_recipe(params.get("preset", "V0"), params.get("yaml_text", ""))

    def execute(self, inputs, params):
        return {"recipe": self.seed(params)}


class _Override(_RecipeNode):
    DETAILS = "接在配方链上。选择 inherit 继承导入值或预设，旁路时不产生覆盖。"

    @classmethod
    def define_params(cls):
        result = []
        for name, spec in SPECS[cls.NODE_NAME].items():
            if isinstance(spec, tuple):
                field = Param(name, T.SELECT, "inherit", name, options=list(spec))
            else:
                field = Param(name, T.STRING, spec, name)
            result.append(field)
        return result

    def execute(self, inputs, params):
        return {"recipe": extend_recipe(inputs["recipe"], self.NODE_NAME, params)}


for _kind in SPECS:
    globals()[_kind] = type(
        _kind,
        (_Override,),
        {
            "__module__": __name__,
            "NODE_NAME": _kind,
            "DESCRIPTION": f"{_kind} · 覆盖演示配方中的指定字段。",
        },
    )


class InstinctRun(_RecipeNode):
    NODE_NAME = "InstinctRun"
    DESCRIPTION = "编译演示配方并输出 YAML。plan 不启动训练或仿真。"

    @classmethod
    def define_outputs(cls):
        return [Port("plan", D.ANY, "编译结果"), Port("yaml", D.STRING, "生效配置")]

    @classmethod
    def define_params(cls):
        return [
            Param(
                "mode",
                T.SELECT,
                "plan",
                "执行模式，原生执行需受信适配器和单独权限",
                options=["plan", "validate", "preview", "train"],
            )
        ]

    @staticmethod
    def check_params(params):
        if type(params) is not dict or params.keys() - {"mode"}:
            raise RecipeError(
                "field",
                "InstinctRun 仅接受 mode，禁止载入普通固定批或检查点",
                "请移除外部文件字段",
                ("InstinctRun",),
            )

    def execute(self, inputs, params, *, context=None):
        from flowrl_instinct.runtime import run_plan

        self.check_params(params)
        plan = compile_recipe(inputs["recipe"])
        result = run_plan(
            plan, params.get("mode", "plan"), cancelled=stop_checker(context)
        )
        return {"plan": result, "yaml": plan["yaml"]}

    @staticmethod
    def recipe_issues(nodes, edges, registered):
        """Check each live sink's exact recipe chain without calling any node."""
        by_id = {node["id"]: node for node in nodes}
        incoming = {e["target"]: e for e in edges if e.get("targetHandle") == "recipe"}
        for sink in nodes:
            if sink["type"] != "InstinctRun":
                continue
            key = sink["id"]
            chain = []
            seen = set()
            while key in incoming and key not in seen:
                seen.add(key)
                wire = incoming[key]
                source = wire["source"]
                kind = by_id[source]["type"]
                if (
                    wire.get("sourceHandle") != "recipe"
                    or kind not in (*SPECS, "ILRecipe")
                    or registered.get(kind) is not globals()[kind]
                ):
                    yield _issue(
                        key,
                        source,
                        "source",
                        "输入不是已登记的配方",
                        "请从 ILRecipe 开始，用 recipe 端口串联配置节点",
                        ["ILRecipe", "InstinctRun"],
                        wire.get("sourceHandle"),
                    )
                    break
                key = source
                chain.append(by_id[key])
                if kind == "ILRecipe":
                    try:
                        recipe = ILRecipe.seed(
                            chain.pop().get("data", {}).get("params", {})
                        )
                        for node in reversed(chain):
                            key = node["id"]
                            recipe = extend_recipe(
                                recipe,
                                node["type"],
                                node.get("data", {}).get("params", {}),
                            )
                        key = sink["id"]
                        InstinctRun.check_params(sink.get("data", {}).get("params", {}))
                        compile_recipe(recipe)
                    except RecipeError as exc:
                        yield _issue(
                            key,
                            incoming.get(key, {}).get("source"),
                            exc.code,
                            exc.detail,
                            exc.suggestion,
                            exc.modules,
                        )
                    break
            # Missing inputs and data cycles already have native diagnostics.


def _issue(target, source, code, detail, suggestion, modules, source_port="recipe"):
    return {
        "code": "flowrl_instinct_" + code,
        "node_id": target,
        "port": "recipe" if source else "yaml_text",
        "message": f"{target} · {detail}。{suggestion}",
        "detail": detail,
        "suggestion": suggestion,
        "modules": list(modules),
        "source": source,
        "source_port": source_port if source else None,
        "target": target,
        "target_port": "recipe" if source else "yaml_text",
    }
