"""PythonScript.out1 → FlowRLRun.observation_fn。只读人工编码的数值帧。"""

import numpy as np


def run(inputs, params):
    def decode(frame):
        if frame.shape != (7, 18, 3) or frame.dtype != np.uint8:
            raise ValueError("只支持 7×18×3 uint8 合成帧，无法识别真实 ALE 图像。")
        cells = frame[:6, :, 0]
        if (cells > 1).any() or frame[:, :, 1:].any() or frame[6, 4:, 0].any():
            raise ValueError("合成帧占据值须为 0 或 1，保留区须为零。")
        x, y, paddle, visible = [int(value) for value in frame[6, :4, 0]]
        if x >= 18 or y >= 6 or paddle >= 18 or visible > 1:
            raise ValueError("球、挡板位置或可见标志超出合成帧范围。")
        return cells, x, y, paddle, visible

    def observation(current, previous):
        cells, x, y, paddle, visible = decode(current)
        _, old_x, old_y, _, was_visible = decode(previous)
        dx = dy = 0
        if not visible:
            x = y = 0
        elif was_visible:
            dx, dy = x - old_x, y - old_y
        state = np.array([x, y, dx, dy, paddle, visible], dtype=np.float32)
        return np.concatenate((cells.reshape(-1), state))

    return {"out1": observation}
