"""PythonScript.out1 → FlowRLReward.formula。每减少一格加一分，补回格子不扣分。"""


def run(inputs, params):
    def formula(ctx):
        before = ctx["observation"]
        after = ctx["next_observation"]
        if before.ndim != 2 or before.shape[1] != 114 or after.shape != before.shape:
            raise ValueError("教学奖励要求前后观测均为 [B,114]。")
        old = before[:, :108]
        new = after[:, :108]
        for cells in (old, new):
            if not ((cells == 0) | (cells == 1)).all():
                raise ValueError("前 108 项须为 0 或 1。")
        return (old - new).sum(dim=1, keepdim=True).clamp_min(0)

    return {"out1": formula}
