# P1 双路视觉与向量融合

## 复跑

用独立工作目录和空数据目录启动 FlowRL，设置 `PORT=8141 MUJOCO_GL=egl`。在装有 Chromium 和 Playwright 的环境运行以下命令。项目名须在此工作区尚不存在。

```bash
python tests/gui_vision.py --port 8141 --output /tmp/p1-camera
```

`tests/gui_vision.py` 用全新浏览器建立 [P1_Camera](final/P1_Camera.json)，经节点面板、架构编辑器、原生连线与 PythonScript 编辑器完成。之后在 UI 预览、训练、保存、关图、重开、恢复检查点评估、移动裁剪、对调连线与粘贴副本。导出图来自工具栏，证据里的绝对路径仅指原机。可移植入口在 `examples/p0p4/`，评估时手选同名 .pt。

## 实际输入与独立复核

- 同一台 MuJoCo CameraPendulum 相机的 RGB 字节图 3×64×64。先除 255 一次，再按左右各 32 列裁剪。两个 CNN 由空模型分别逐层创建，每个有 8,404 个参数。4 通道 4×4 卷积、步长 4，ReLU、Flatten、512→16、ReLU。
- Pair 只定义局部函数，结果按 `a+2b`、`3a-b` 顺序拼接，再追加 `cart` 的位置和速度。34 维输入共用到 Actor、Critic 和经过 Cut 的下一步向量预测头。完整状态与目标没有接入策略。
- 在仓库目录运行 `.venv/bin/python tests/check_vision.py` 对照 [audit.json](audit.json)。独立 CPU PyTorch 读取 GUI 采样批与初始权重，重算卷积、融合、价值、广义优势递推、价值分项和辅助 MSE 梯度。核对 CUDA 轨迹中的前六项及极值、均值，逐参数核对两路 CNN 价值梯度与预测头辅助梯度。检测到辅助梯度止于 Cut。
- 主项目的反例保存在 `final/09-reference` 到 `final/12-swapped`，每组同一份初始权重、同一首帧。依次将 A.left 从 0 改至 4，单独将 B.left 从 32 改至 27，最后恢复两路并交换 Mix 输入线。各目录的 `graph.json`、`plan.json` 和 `execution.json` 分别记录 UI 结构、计划和运行摘要。核对调用顺序、端口、输出以及调用次数。每个预览阶段每个编码器调用一次。

## 独立权重、共享、嵌套

| GUI 操作与导出图 | 运行证据与结论 |
|---|---|
| [复制 A](final/P1_Copy.json)，接入 B，只有原 A 接优化器 | `final/13-only-A` 中复制的层 ID 一致，两个实例存储独立，B 的每个状态值保持不变。这里的 CNN 无 BatchNorm 运行缓冲。 |
| 第一轮 [双路](P1_DualVision.json)，在 B 上改接 A.model 得到 [共享版](P1_Shared.json) | `train` 两个编码器，`14-shared` 一个编码器，两个调用各自采样 8、引导 8、检查 1、学习 1 次。优化器登记独立张量从 14 降至 10。价值梯度的两项贡献范数 2.470876、1.797492，独立复算之和与共享总梯度最大差为 0。 |
| [恢复 B，并单选 A 优化](model-a-only.json) | `15-only-A` 只有 A 改变，B 与各 head 全量状态相同。 |
| [折叠两层](P1_Nested.json)，再粘贴、接线、保存、关闭、重开并[导出](P1_Duplicated.json) | `16-nested` 与 `17-duplicated`。两个实例内部路径相同，外层 ID 不同，更新了两个独立 CNN。顶层标签重开后随子图定义，界面临时别名 Mirror 不保留。 |

复制后的卡片可能互相遮挡。先接副本到新目标，再自动排版，原端口即可拖出。[遮挡实例](13-overlap.png)来自单独复测。主图 25 节点、33 边。以上是可达性与数值小样本，无法据此证明非开发者首次使用所需时间或策略已收敛。

## 偶发黑帧

初测仅挪动 A 时，[整帧](10-A/first_frame.png)变黑，B 同时变化，重试恢复。此组保留作失败证据。第一轮旧 `bindings` 曾误写视觉消费者，核对最终版 `RLInput.pixels` 和各调用的真实来源。

1. 在单线程两个环境切换时，Gymnasium 对单视图相机未主动切回原 OpenGL 上下文。复现并修正 `flowrl/vision.py` 的相机读取。全黑检测仅用于该已知场景。[失败](camera-red.log)与[复测](camera-green.log)。
2. P2 多次执行又触发黑帧保护。可重复复现旧相机关闭后延迟回收渲染资源，导致当前相机的帧缓冲失效。先在正确的上下文中释放 MjrContext，再关 OpenGL。对同一状态持有旧实例，在新相机激活后回收旧实例，前后逐像素一致。[失败](gc-red.log)与[三项复测](gc-green.log)。两种路径都实测会损坏观测，最初那次 GUI 黑帧没有记录上下文切换细节，无法唯一归因。
3. 运行 `MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/test_vision_camera.py` 可复测上述问题。

## 修复后空工作区复测

[完整操作记录](final/walkthrough.log)。第 3 次从头搭建使用独立数据目录、项目目录及新浏览器会话，重启后连续执行。RTX 4070 Ti 上参数、图像、损失和梯度均在 cuda:0。8 步采样后做一次 Adam，损失 1.725331，裁剪前梯度范数 1.428574。关闭并重开，恢复版本 1 后新回合独立评估 16 步，完成 2 局，平均回报 6.0。另做 [12 轮回收压力检查](camera-stress.log)，每次在新相机已渲染后丢弃前一个已关闭的相机并触发 GC，同种子复位和随后 5 步均有画面。
