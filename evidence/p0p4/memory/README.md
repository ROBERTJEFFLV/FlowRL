# P2 记忆与截断复核

## 操作与修复

- `before/02-blank.png` 至 `05-ppo.png` 是首次在隔离工作区操作的截图。原生 GRU 无初态入口，LSTM 缺少独立胞态输出。保留原节点和旧权重，给新图的 `RLGRU`、`RLLSTM` 增加独立的跨步状态。实现采用 PyTorch 的 GRUCell 与 LSTMCell，见 `flowrl/memory.py` 和 `flowrl/canvas.py`。
- `explore/` 是改造后首次手动引导浏览器从空画布预览。完整操作固化在 `tests/gui_memory.py`。所有图由浏览器保存和导出，结果路径取自界面的“运行结果与梯度”。
- `layout/blocked.png` 显示默认排版覆盖了待接线的 LSTM 输入。修改 `vendor/CodefyUI/frontend/src/utils/autoLayout.ts` 后，活动图给固定草稿留出空间。`layout/replacement-clear.png` 是相同操作重试。三组前端测试共 244 项通过，见 `layout-before.txt` 与 `layout-after.txt`。
- `acceptance/P2_Cell-train.txt` 和同名截图记录了第一次运行嵌套公式后，摘要被截在 65536 字符造成的结果面板解析失败。完整训练报告仍在运行目录。摘要改为紧凑显示，归档保留完整记录。
- `black-frame/` 记录一轮 LSTM 相机返回全黑帧，环境中止该轮。旧 MjrContext 的析构晚于 EGL 关闭，导致新环境同编号缓冲区被误删。改为按顺序释放两者，重新启动服务后重试。失败轮未用于统计。

## 复跑方法

每次用可丢弃的数据目录和工程目录启动服务。使用已安装 Playwright 和 Chromium 的独立环境运行脚本，核验脚本使用 FlowRL 自带解释器。示例在仓库根目录运行。

```bash
work=$(mktemp -d)
FLOWRL_CODEFY_DATA=$work/data CODEFYUI_PROJECTS_ROOT=$work/projects PORT=8142 MUJOCO_GL=egl bash start.sh
```

在另一终端执行以下命令。

```bash
python tests/gui_memory.py --port 8142 --out /tmp/p2-review
.venv/bin/python tests/check_memory_runs.py /tmp/p2-review
python tests/gui_memory.py --port 8142 --two-steps --out /tmp/p2-actions
.venv/bin/python -m pytest -q tests/test_memory_graph.py
```

## 如何查看

第一张工程从空白开始。依次另存、删除 GRU 并改接 LSTM、并联两种记忆、展开门公式、替换更新门的一根输入。画面取 MuJoCo 相机，向量取小车状态。采样段为 7 步、每轮最多 5 步、GRU 的 sequence 为 4、bptt 为 2。LSTM 的 c 初值单独设为 0.125，关闭跨批保留。每个变体采样两批，关闭重开图后从第 2 次更新的检查点进行 6 步独立评估。短跑用于核对算法执行和梯度，不能据此判断策略收敛。

双击 `GRU Cell` 再双击 `GRU Gates` 进入数学算子。按 PyTorch 的 r、z、n 顺序拆开两组线性投影，候选状态使用 r 乘隐藏投影。`P2_GateEdit` 仅将更新门的 iz 换为 ir。公式只对接入的 cell 生效。基础的单个 GRU 或 LSTM 节点本身仍从属性面板修改参数，双击进入的是可编辑子图。状态在端口上为 [B, layers×hidden]，重放为 [B,T,layers×hidden]，各子段从对应快照开始。

`twostep/` 是首次从空画布构建的两步动作实验。`actions/` 记录重新建空项目、独立自动复跑、导出、关闭和从图表重开，两个版本都实际读取损失与梯度。打开“設定”并开启“錄製節點輸出”和“擷取梯度”，运行后查看 Actions 的“反向”和 Loss 的“前向”。两个动作是 [1,2]，两次损失均为 9，State1 加入 detach 后梯度从 [6,6] 变为 [0,6]。`two-steps.txt` 是独立数值例子的输出，`tests/test_memory_graph.py` 用固定切点做截断有限差分，另含异步 reset、跨批、两层门公式与梯度、padding 掩码验证。异步重置和填充属于自动化数值测试，GUI 短跑使用单个相机环境。

## 本轮结果

`final/walkthrough.log` 为从零搭建五张图的连续操作日志，包含每次运行的结果目录。`final/P2_*-train/` 保存本轮检查点、初始参数、首批张量和两批更新记录。实际硬件为 RTX 4070 Ti，图像、模型、损失和梯度位于 cuda:0。独立复核使用 CPU 读取这批记录，不重新采样。

`comparison.json` 由 `tests/check_memory_runs.py` 生成。五图首轮概率比最大偏差 1.19e-7，逐步和序列重放最大差 2.98e-8。独立按 PyTorch 公式核对每步状态、价值和旧动作 log_prob，最大差 2.38e-7。首批 GRU 和 LSTM 第五步超时，融合分支第四步自然终止。两种终点之后的状态都从各自初值开始。

原生和展开 Cell 采用相同初始参数，动作完全相同，两批梯度、更新量与末权重的最大差均不超过 2.99e-8。只改更新门输入后初始参数保持相同，最大状态差 0.0816462、动作差 0.0341554、首批梯度及更新量最大差 0.0276755。

## 重启与移植

`restart/` 为服务重启和新浏览器复核。通过“圖表”重开两张门公式图并重新训练，各自的首批状态、动作和价值与原记录完全相同，末权重最大差 1.49e-8。另建独立的 P2_Portability，仅用于验证导出文件能否移植。通过“匯入…”选择 `examples/p0p4/P2_GateEdit.json`，无需重接内部子图即可执行两轮训练。在 FlowRLRun 设置 mode 为 eval，将 checkpoint 指向 `evidence/p0p4/memory/final/P2_GateEdit-train/latest.pt` 的本机绝对路径，eval_steps 设为 6，界面显示已恢复第 2 次更新。见 `restart/import-evaluate.png`。该导入检查独立于空画布搭建验收。
