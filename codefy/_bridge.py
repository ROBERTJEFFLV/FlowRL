"""Transfer native declarative specs and tensor state, never Python objects."""

from types import SimpleNamespace

import torch


def prepare(path, modules):
    specs = {}
    seen = set()
    for key, obj in modules.items():
        if obj is None:
            continue
        if key in ("actor_net", "critic_net", "encoder_net"):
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
        if "layers" in s:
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
