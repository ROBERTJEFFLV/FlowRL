"""A differentiable inner rollout, evaluated only on the learner's tensors.

All transitions use the same canvas operations as the surrounding loss. The
environment/time axes label independent seeds. The new horizon axis is inserted
after those axes, so future simulated controls are never passed to the body.
"""

from __future__ import annotations

import torch


def validate_loop(node):
    """Reject hidden reads of recordings and ambiguous state interfaces."""
    i = node.inputs
    for key, default, minimum in (("horizon", 3, 1), ("bptt", 0, 0)):
        value = node.params.get(key, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{node.id}.{key} 需要不小于 {minimum} 的整数")
    if not {"initial", "next_state"} <= i.keys():
        raise ValueError(f"{node.id} 必须连接 initial 和 next_state")
    if ("initial_memory" in i) != ("next_memory" in i):
        raise ValueError(f"{node.id} 的 initial_memory 和 next_memory 必须成对连接")

    # A model edge names shared weights. It does not evaluate its owner's x.
    fields = {"memory": "initial_memory", "control": "controls", "context": "context"}
    pending = [
        i[k]
        for k in ("next_state", "next_memory", "cost", "action", "valid", "reset")
        if k in i
    ]
    seen = set()
    while pending:
        ref = pending.pop()
        if ref in seen:
            continue
        seen.add(ref)
        op = ref.node
        if op.kind == "RLLoopFields":
            if ref.port in fields and fields[ref.port] not in i:
                raise ValueError(f"{ref} 需要连接 {node.id}.{fields[ref.port]}")
            continue
        if op.kind not in (
            "RLLayer",
            "RLCall",
            "RLAction",
            "RLPendulum",
            "RLMath",
            "RLFunction",
            "RLJoin",
            "RLCrop",
            "RLDetach",
        ):
            raise ValueError(
                f"{node.id} 循环体不能直接读取 {ref} ({op.kind})。请从 RLLoopFields 取值，"
                "外部条件接 context 或 controls，历史状态经 memory 传入"
            )
        pending.extend(
            value for key, value in op.inputs.items() if key not in ("model", "fn")
        )


def unroll(outer, node):
    i = node.inputs
    horizon = node.params.get("horizon", 3)
    bptt = node.params.get("bptt", 0)
    batch = outer.td.batch_size
    d = len(batch)

    def read(frame, key):
        value = frame.get(i[key], node, key)
        if (
            not torch.is_tensor(value)
            or not value.is_floating_point()
            or value.ndim <= d
            or value.shape[:d] != batch
            or not value.numel()
        ):
            raise ValueError(
                f"{node.id}.{key} 需要 [批次 {list(batch)}, 特征…] 浮点张量"
            )
        return value

    def mask(frame, key):
        value = frame.get(i[key], node, key)
        if (
            not torch.is_tensor(value)
            or value.dtype != torch.bool
            or value.device != seed.device
            or value.shape != (*batch, 1)
        ):
            raise ValueError(f"{node.id}.{key} 需要形状 {[*batch, 1]} 的同设备布尔张量")
        return value

    def choose(which, yes, no):
        return torch.where(which.view(*batch, *([1] * (yes.ndim - d))), yes, no)

    seed = read(outer, "initial")
    initial = {"state": seed}
    if "initial_memory" in i:
        initial["memory"] = read(outer, "initial_memory")
    constant = {"context": read(outer, "context")} if "context" in i else {}
    controls = read(outer, "controls") if "controls" in i else None
    if controls is not None and (controls.ndim < d + 2 or controls.size(d) != horizon):
        raise ValueError(
            f"{node.id}.controls 应为 [批次 {list(batch)}, {horizon}, 特征…]"
        )

    carry = initial
    states, actions, costs, valid_rows = [], [], [], []
    for t in range(horizon):
        if bptt and t and t % bptt == 0:
            carry = {key: x.detach() for key, x in carry.items()}
        # One local memo per step, shared by next_state, action, memory and cost.
        frame = type(outer)(outer.learner, outer.td, outer.phase)
        frame.time, frame.layer = t, 0
        frame.edge_views = outer.edge_views
        frame.loop_fields = dict(
            **carry, **constant, index=seed.new_full((*batch, 1), t)
        )
        if controls is not None:
            frame.loop_fields["control"] = controls.select(d, t)
        valid = mask(frame, "valid") if "valid" in i else None
        reset = mask(frame, "reset") if "reset" in i else None
        if valid is not None and reset is not None:
            reset = reset & valid
        post = {}
        for key, old in carry.items():
            x = read(frame, "next_" + key)
            if x.shape != old.shape or x.device != old.device or x.dtype != old.dtype:
                raise ValueError(
                    f"{node.id}.next_{key} 必须保持 {key} 的形状、精度和设备，"
                    f"预期 {list(old.shape)} {old.dtype}，实际 {list(x.shape)} {x.dtype}"
                )
            post[key] = choose(valid, x, old) if valid is not None else x
        states.append(post["state"])
        if "action" in i:
            action = read(frame, "action")
            # The branch that produces the action sequence can legitimately
            # be unused. Measure at its producer, before the branch to physics.
            ref = i["action"]
            source = frame.cache[ref.node][ref.port]
            if (
                frame.phase == "learn"
                and source.requires_grad
                and all(source is not x for x in frame.actions)
            ):
                source.retain_grad()
                frame.actions.append(source)
            actions.append(
                choose(valid, action, torch.zeros_like(action))
                if valid is not None
                else action
            )
        if "cost" in i:
            cost = read(frame, "cost").flatten(d).mean(-1, keepdim=True)
            if valid is not None:
                cost = torch.where(valid, cost, 0.0)
                valid_rows.append(valid)
            costs.append(cost)
        outer.actions.extend(frame.actions)
        # The terminal state is retained for loss and diagnostics, then reset.
        carry = (
            {key: choose(reset, initial[key], x) for key, x in post.items()}
            if reset is not None
            else post
        )

    result = {"final": states[-1], "states": torch.stack(states, d)}
    if "memory" in post:
        result["memory"] = post["memory"]
    if actions:
        result["actions"] = torch.stack(actions, d)
    if costs:
        result["costs"] = values = torch.stack(costs, d)
        if valid_rows:
            count = torch.stack(valid_rows, d).sum()
            if not count:
                raise ValueError(f"{node.id}.valid 没有有效的代价样本")
            result["loss"] = values.sum() / count
        else:
            result["loss"] = values.mean()
    return result
