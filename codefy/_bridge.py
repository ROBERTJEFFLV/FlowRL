"""Transfer native declarative specs and tensor state, never Python objects."""

from dataclasses import asdict
from types import SimpleNamespace

import torch

from flowrl.reward_terms import parse_terms
from flowrl.rewards import WeightedReward

# Only existing vector operators with JSON parameters and wired inputs.
# Python functions and custom modules are not portable graph edges.
_ISAAC_NODES = frozenset(
    "RLInput RLLayer RLCall RLJoin RLDetach RLState RLGRU RLLSTM RLGRUFields RLLSTMFields RLDelay "
    "RLSample RLClip RLProbability RLGAE RLMath RLSum RLParameters RLOptimize".split()
)


def _graph_spec(graph):
    from flowrl.canvas import Ref

    errors = []
    for op in graph.nodes.values():
        if op.kind not in _ISAAC_NODES:
            errors.append(f"{op.id} ({op.kind})")
        else:
            errors.extend(
                f"{op.id}.{k}" for k, v in op.inputs.items() if not isinstance(v, Ref)
            )
    if errors:
        raise ValueError("Isaac 不支持传递节点或输入 " + ", ".join(errors))
    if (
        graph.optimizer_factory is not None
        and getattr(graph.optimizer_factory, "__name__", None) != "selected_optimizer"
    ):
        raise ValueError("Isaac 不支持自定义优化器工厂")
    return dict(
        plan=graph.plan,
        root=repr(graph.root),
        end=repr(graph.end),
        codefy_optimizer=graph.optimizer_factory is not None,
        options={
            key: getattr(graph, key)
            for key in (
                "fixed",
                "backward",
                "inspect",
                "audit",
                "forward",
                "restore_mode",
                "limit",
                "compare_policy",
            )
        },
    )


def _restore_graph(spec):
    from flowrl.canvas import Graph, Op

    # Graph.plan is already topologically ordered. One Op per instance ID
    # preserves parameter sharing, recurrent state slots and update order.
    nodes = {}

    def ref(link):
        owner, port = link.rsplit(".", 1)
        return nodes[owner][port]

    for row in spec["plan"]:
        key, kind = row["id"], row["op"]
        if kind not in _ISAAC_NODES or key in nodes:
            raise ValueError(f"Invalid Isaac node {key} ({kind})")
        nodes[key] = Op(
            key, kind, {k: ref(v) for k, v in row["inputs"].items()}, row["params"]
        )
    factory = None
    if spec["codefy_optimizer"]:
        from codefy.nodes.flowrl_nodes import selected_optimizer

        factory = selected_optimizer
    return Graph(
        ref(spec["root"]),
        ref(spec["end"]),
        optimizer_factory=factory,
        **spec["options"],
    )


def prepare(path, modules):
    specs = {}
    seen = set()
    for key, obj in modules.items():
        if obj is None:
            continue
        if key == "graph":
            specs[key] = _graph_spec(obj)
        elif isinstance(obj, WeightedReward):
            if obj.formula is not None:
                raise ValueError("Isaac 跨进程仅支持无脚本的 FlowRLReward，请断开 formula")
            specs[key] = {"weighted": asdict(obj)}
        elif modules.get("graph") is not None:
            raise ValueError(
                f"FlowRLRun.{key} 显式 Isaac 图仅支持无脚本的 FlowRLReward"
            )
        elif key in ("actor_net", "critic_net", "encoder_net"):
            layers = getattr(obj, "_flowrl_layers", None)
            if not isinstance(layers, str):
                raise ValueError(
                    f"{key}: Isaac requires a native SequentialModel from the bundled CodefyUI."
                )
            if seen.intersection(obj.parameters()):
                raise ValueError(
                    "Shared weights across separate model objects cannot cross the Isaac process boundary."
                )
            seen.update(obj.parameters())
            specs[key] = {
                "layers": layers,
                "frozen": [k for k, p in obj.named_parameters() if not p.requires_grad],
            }
            torch.save(obj.state_dict(), path / f"{key}.pt")
        else:
            factory = getattr(obj, "_flowrl_factory", None)
            if factory is None:
                raise ValueError(
                    f"{key}: connect a PythonScript with no incoming wires. Use only a pure callback factory."
                )
            specs[key] = {"factory": factory}
    return specs


def rebuild(path, specs, device):
    result = {}
    for key, s in specs.items():
        if key == "graph":
            result[key] = _restore_graph(s)
        elif "weighted" in s:
            # Older graphs have only the base weights. Rebuild declarations as
            # plain data, never as a factory or implicit script permission.
            weighted = s["weighted"]
            if type(weighted) is not dict or weighted.get("formula") is not None:
                raise ValueError("Isaac 跨进程仅支持无脚本的 FlowRLReward")
            result[key] = WeightedReward(**{
                **weighted,
                "reward_terms": parse_terms(weighted.get("reward_terms", [])),
            })
        elif "layers" in s:
            from app.nodes.utility.sequential_node import SequentialModelNode

            model = SequentialModelNode().build_module({"layers": s["layers"]})
            model.load_state_dict(
                torch.load(path / f"{key}.pt", weights_only=True, map_location="cpu")
            )
            for name in s["frozen"]:
                model.get_parameter(name).requires_grad_(False)
            result[key] = model
        else:
            # Invoke the original validated PythonScript node in the worker.
            from app.nodes.utility.python_script_node import PythonScriptNode

            port, params = s["factory"]
            fn = PythonScriptNode().execute(
                {},
                params,
                context=SimpleNamespace(device=device, should_stop=lambda: False),
            )[port]
            if not callable(fn):
                raise ValueError(f"{key} must return a function on port {port}")
            result[key] = fn
    return result


def save_trained(path, modules):
    for key, obj in modules.items():
        if key.endswith("_net"):
            torch.save(obj.state_dict(), path / f"out-{key}.pt")


def restore_trained(path, modules):
    for key, obj in modules.items():
        if key.endswith("_net") and obj is not None:
            obj.load_state_dict(
                torch.load(
                    path / f"out-{key}.pt", weights_only=True, map_location="cpu"
                )
            )
