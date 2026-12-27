# FlowRL 简化与复验 · 2026-12-28

## 打开实验

在独立目录解压，按[安装说明](../README.md)准备环境。用空闲端口和独立数据目录启动。浏览器打开 `http://127.0.0.1:8112/`。

```bash
work=$(mktemp -d)
FLOWRL_CODEFY_DATA="$work/user" CODEFYUI_PROJECTS_ROOT="$work/projects" \
  PORT=8112 MUJOCO_GL=egl FLOWRL_DEVICE=cuda:0 bash start.sh
```

选择「圖表 → 匯入...」，打开[示例目录](../examples/20261228/)里的 `P0.json`。先将 FlowRLRun 的 mode 设为 preview，核对单步数据，再切到 train 运行。点击「运行结果与梯度」，查看各损失、参数版本和梯度去向。保留同一次运行的 initial.pt 和 batch.pt。详情见[离线复查](visual-audit.md)。

| 想检查的内容 | 界面导出的文件 |
| --- | --- |
| 策略、价值、断开后接回 | P0、P0-restored |
| 自定义损失、可微物理、动作路径 | ActionView、ActorLab、P2_ActionPaths、P2_ActionCut |
| 模型、共享与重接 | R2_MLP、R2_Maps、R2_Fusion、R2_Rates、R2_Instances、R2_Shared、R2_Rerouted |
| 记忆、目标和脚本 | R2_GRU、R2_LSTM、R2_Cell、R2_Goal、R2_Script |
| 世界模型、PPO、SAC | P4_World、P4_PPO、P4_SAC |
| 独立外部窗口 | Pong_Visual_Trial |

最后一张图清空了目标授权。请先准备合法的本地游戏和独立模拟器，重新选择目标、校准画面与计数区域、同步键和复位起点。没有授权时应停止。其他示例无需游戏。导入前请审查来源和自定义代码。

## 改动与回归

基线为 `410e46e`。八个 Python 运行文件和五个界面源码文件共增 458 行、删 477 行。统计排除测试、文档、核验脚本及编译产物。完整差异在交付包 `evidence/20261228/source.patch`。下列证据路径都相对于该目录。

| 问题 | 处理与核验 |
| --- | --- |
| 两条执行路径各自解释动作分布、奖励和采样 | 在 models、canvas、rollout 和 rewards 复用同一组构造及批处理逻辑。九组相同种子用例的模型、优化器、批次与随机状态逐张量相等，容差为零。见 repro/reference 与 repro/complete-exact。 |
| 恢复状态、参数别名和序列损坏容易被遗漏 | 在 checkpoint、runner 和 canvas 校验恢复数据与边界，保留冻结语义。SAC 缺失或重复 sample 会指出接线错误。见 tests 中的 restore、alias 和 replay 记录。 |
| Python 损失返回参数视图，更新后显示成另一个值 | 在更新前记录损失。ActionView 的该项由错误的 0.0306357 改为 0.0309357，分项和与总损失相差小于 1e-7。见 callback。 |
| 多层记忆门按调用次数限流，遗漏后几步 | 改为按时间步采集。两层十步重跑，1,037 次调用、1,623 次读取、1,705 项输出，漏记为零。新增篡改步号和层号的反例。见 before 和 modules/memory。 |
| 小屏图例遮挡，复算脚本忽略用户目录 | 调整界面排版并在两种分辨率与三档缩放下检查。保留旧核验命令，指定无效目录返回 2。见 layout 与 tests/verify-select-*。 |

## 真实操作与数值

- 在独立工作区从空白图接线。P0 有 11 节点、14 连线。相同 8 步批次仅反向，首损失 1.70923758。价值分支插入 RLDetach 前、后、接回时，共享层收到的价值梯度依次为 0.483629、无路径、0.483629。见 gradient/result.json。
- 四张算法图完成训练、关闭、重开、恢复、独立评估。固定批误差为零。另行复算 222 项参数差值，最大绝对误差 1.04e-7。记忆、嵌套和特征图 35 项复算最大误差 1.03e-6。见 algorithms/complete 及 modules。
- 全部 22 张图在新浏览器页面中用文件选择器导入再导出。交替使用 1366×768 和 1920×1080。核对 426 个顶层节点的 ID、类型和参数，564 条带端口的连线及 6 个子图。见 import/roundtrip.json。
- FCEUX 独立运行开源 Pong。空白图接成 31 节点、44 连线的 CNN、GRU、PPO 和辅助预测。预览 1 步、训练 8 步、恢复评估 8 步，每步 30 帧，计数确认共 510 帧。两次更新损失 0.093244、0.081333，独立最大误差 5.89e-7。训练平均推理 4.00 ms、预处理 1.98 ms、传输 0.27 ms、外部步进 504.04 ms。失焦、超时、急停、断开、目标退出均停止控制。见 window/verification.json。报告已去除窗口标识，复算结果相同。

**学习效果的限制**　Pong 短评估八步均选择 DOWN。CartPole 三个种子中一个提升。世界模型在 1、3、5 步预测均未超过保持当前观测的基线。上述结果支持执行链路的正确性，无法据此推断长期收敛或游戏胜率。

## 资源对照

Ubuntu 22.04.5、RTX 4070 Ti、Python 3.12.11、Torch 2.11.0+cu128、Torchvision 0.26.0+cu128、TorchRL 0.14.1、TensorDict 0.14.3、NumPy 2.3.1。MuJoCo 物理运行在 CPU，模型在 GPU。Isaac 本地 CartPole 的 Torch、Warp、Newton 和封装器均报告 cuda:0。

| 固定负载 | 旧版 | 本版 |
| --- | ---: | ---: |
| CartPole 2,049 行评估统计，CPU | 43.80 ms | 2.69 ms |
| 同一统计，CUDA | 45.65 ms | 4.71 ms |
| 梯度夹角计算中位数，CPU / CUDA | 5.96 / 2.56 ms | 2.66 / 1.23 ms |
| 图像批次统计额外分配峰值 | 62,972,928 B | 56,832 B |
| 相机 PPO 填充批次更新峰值，8×32 中 144 个有效样本 | 44,083,200 B | 32,254,464 B |

评估按列取回数值，摘要跳过图像，追踪只找一次有效行，更新复用填充结果，归一化写入刚分配的浮点张量。相机更新损失同为 1.63385379。单测编码器显存减半，但 CUDA 耗时从 0.612 到 0.703 ms。结果受并发负载影响，局部节省不代表端到端加速。原始计时见 tests/account-* 和 repro 下的 JSON。

## 从交付包复算

```bash
sha256sum -c --quiet SHA256SUMS
export MUJOCO_GL=egl FLOWRL_DEVICE=cuda:0
bash verify.sh
bash verify.sh --round2
bash verify.sh --round2 evidence/20261228
bash verify.sh --cuda
bash verify.sh --tensor
bash verify.sh --camera
# 已按 README 安装独立 Isaac 环境时运行
FLOWRL_ISAAC_LOCAL_CARTPOLE=1 bash verify.sh --isaac
```

基础套件 253 通过、2 跳过，另有 27 个子测试和 16 个 Codefy 测试通过。前端 8,487 通过、2 跳过。CUDA、FP32/BF16 张量、相机与 Isaac 分项均通过。原始日志见 tests/ship-*.log、tests/scale-tensor.log 和 tests/front-complete.log。保留带 red 的原始故障记录供对比。
