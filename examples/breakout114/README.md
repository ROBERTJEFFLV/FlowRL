# 从空画布审阅一份 114 维观测提案

这份练习沿用 [ALE 接口说明](../Breakout.md) 中的函数签名，数据来自人工编码的数值矩阵。无需 ROM、画面或权重。它只验证数据流和编辑流程。真实 ALE 图像需要另外实现并验证视觉提取器，当前脚本会拒绝尺寸不符的输入。不要在此图点击执行。

## 先核对计算

在安装了项目依赖的解释器下，从仓库根目录运行以下命令。第一条只读测试夹具。第二条仅打印待审操作，不连接编辑器。

```bash
PYTHONPATH="$PWD:$PWD/vendor/CodefyUI/backend" python -m pytest -q tests/test_breakout114.py tests/test_breakout_proposal.py
python examples/breakout114/proposal.py
```

[观测脚本](observation.py) 读取相邻两份形状为 `[7,18,3]` 的 uint8 数组。第一个通道的前六行按行存 108 个 0 或 1，末行前四列是球的横纵坐标、挡板横坐标、球可见位。其余位置为零。输出前 108 项为占据量，后六项依次为球的 x、y、Δx、Δy、挡板 x 和可见位。球不可见时位置与位移为零，刚重现时位移为零。

[奖励脚本](reward.py) 对每个环境计算前一帧占据总数减当前总数，最小为零。108→107 得 1，108→106 得 2，0→108 得 0。输出形状为 `[B,1]`。环境基础计分、特征计分和结束项权重均为 0，公式权重为 1。

## 在编辑器中核对

1. 按 [MCP 接入](../../docs/mcp.md) 启动编辑器。给同一数据目录的 MCP 进程加 `--canvas-port 8000 --allow-write`，端口使用实际值。无需授予旧脚本读取权限。
2. 新建空白图，点击「AI 编辑」和「分享当前画布」。让客户端调用 `inspect_current_canvas()`，确认节点与边均为空。已有图请另开空白标签，不要覆盖。
3. 将 [proposal.py](proposal.py) 打印的整个数组作为 `operations`，带上刚读到的 `canvas_id`、`revision` 调用 `preview_canvas_edit`。检查 6 个节点、5 条线及静态警告。预览不会应用修改。
4. 以同一画布、版本和返回的 `plan_id` 调用 `send_canvas_edit`。在待审区展开两段新代码，对照下表。此时再读快照，原图仍应为空。拒绝后如需重试，应重新预览。
5. 点击「确认应用」。再次检查匹配计划的 `last.status=applied`，核对 `FlowRLRun.mode=preview`。确认只完成编辑。通过菜单导出 JSON 可独立核对脚本和连线。一次撤销应回到空图，最后点击「停止分享」。版本冲突时从第 2 步重新核对。

| 来源 | 接入位置 |
|---|---|
| Start.trigger | FlowRLEnv.__trigger |
| FlowRLEnv.env | FlowRLRun.env |
| 观测脚本 out1，ANY | FlowRLRun.observation_fn |
| 奖励脚本 out1，ANY | FlowRLReward.formula |
| FlowRLReward.reward_fn | FlowRLRun.reward_fn |
