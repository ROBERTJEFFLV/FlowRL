"""Small, isolated shape probes for the native SequentialModel editor."""

from __future__ import annotations

import math

import torch
from torch import nn


def inspect_layers(spec, shape, device="cpu"):
    from app.nodes.utility.graph_model import build_graph_model

    rows = []
    result = {"rows": rows}
    try:
        if (
            not 1 <= len(shape) <= 4
            or any(type(n) is not int or n <= 0 for n in shape)
            or math.prod(shape) > 4_000_000
        ):
            raise ValueError(
                "填写单个样本的正整数尺寸，如 1×84×84，最多四维、400 万个值"
            )
        if len(spec["nodes"]) > 256 or any(
            "device" in n.get("params", {}) for n in spec["nodes"]
        ):
            raise ValueError("检查仅支持最多 256 层和默认设备参数")
        with torch.no_grad(), torch.device("meta"):
            model = build_graph_model(spec).eval()
            result["count"] = sum(p.numel() for p in model.parameters())
            handles = []

            def before(module, args, *, key):
                dims = list(args[0].shape[1:])
                rows.append(
                    dict(
                        id=key,
                        name=type(module).__name__,
                        input=dims,
                        count=sum(p.numel() for p in module.parameters()),
                    )
                )
                if (
                    isinstance(module, (nn.Conv2d, nn.Conv1d))
                    and dims[0] != module.in_channels
                ):
                    raise ValueError(
                        f"实际输入 {dims[0]} 通道，请将 in_channels 改为 {dims[0]} 或调整上游"
                    )
                if isinstance(module, nn.Linear) and dims[-1] != module.in_features:
                    raise ValueError(
                        f"实际输入宽度 {dims[-1]}，请将 in_features 改为 {dims[-1]} 或调整上游"
                    )

            def after(module, args, output):
                rows[-1]["output"] = list(output.shape[1:])

            for key, layer in model.layers.items():
                handles.append(
                    layer.register_forward_pre_hook(
                        lambda m, a, k=key: before(m, a, key=k)
                    )
                )
                handles.append(layer.register_forward_hook(after))
            out = model(torch.empty(1, *shape))
            if not isinstance(out, torch.Tensor):
                raise ValueError("逐层预览适用于单输入单输出张量")
            result["output"] = list(out.shape[1:])
            for handle in handles:
                handle.remove()
        # Bound an automatic preview. No random initialization or mutation of
        # the modules that will later participate in the experiment.
        cost = sum(math.prod(row["output"]) for row in rows)
        if (
            result["count"] <= 4_000_000
            and cost <= 4_000_000
            and not model.merge_specs
            and all(
                isinstance(
                    m,
                    (
                        nn.Linear,
                        nn.Flatten,
                        nn.ReLU,
                        nn.Tanh,
                        nn.Conv2d,
                        nn.MaxPool2d,
                        nn.AvgPool2d,
                        nn.Sigmoid,
                        nn.GELU,
                    ),
                )
                for m in model.layers.values()
            )
            and sum(math.prod(r["output"][1:]) * r["count"] for r in rows)
            <= 150_000_000
        ):
            with torch.inference_mode():
                model.to_empty(device=device)
                for p in model.parameters():
                    p.fill_(0.001)
                actual = model(torch.ones((1, *shape), device=device))
                if (
                    list(actual.shape[1:]) != result["output"]
                    or not torch.isfinite(actual).all()
                ):
                    raise ValueError("数值前向检查失败")
                result["forward"] = str(actual.device)
    except (
        ValueError,
        TypeError,
        RuntimeError,
        IndexError,
        KeyError,
        AssertionError,
        OverflowError,
    ) as exc:
        result["error"] = str(exc)
    return result
