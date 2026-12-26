# RTX 4070 Ti 上的 FlowRL 实机验收

**2026-12-26，Ubuntu 22.04.5。驱动已修复，重启后 CUDA 可用。** 在这台电脑的现有目录执行 `bash start.sh`。已有环境无需重装。查看 [逐步记录](../../evidence/index.html)、[空画布操作指南](../../examples/README.md) 与 [完整验收范围](../../ACCEPTANCE_REPORT.md)。

## 修复内容与重启验证

[修复前](before.txt)，PCI 能看到 `10de:2782`，`cuInit` 却返回 100。驱动库 580.173.02 和 cu128 已在磁盘上，只有 136、138 两个旧内核有 NVIDIA 模块。运行中的 `6.8.0-149-generic` 和下一启动项 `6.8.0-163-generic` 都缺少 `nvidia` 和 `nvidia-uvm`。

按 [Ubuntu 驱动说明](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/) 核查后，从 [Ubuntu 官方快照](https://snapshot.ubuntu.com/) 取得同版 `nvidia-dkms-580-open`。校验发行签名、包索引与 SHA-256，使用已有驱动源码与头文件试编译，预演仅新增一个包。[签名和预检](preflight.txt) 留有版本和摘要。用户通过本机认证后完成安装，未更换驱动分支、移除内核或更改 Secure Boot。

[重启记录](after-reboot/system.txt) 显示 149、163 均有 DKMS 模块，实际启动 163，NVIDIA 设备及 UVM 正常。`nvidia-smi` 实测 GeForce RTX 4070 Ti，计算能力 8.9，显存总量 12,282 MiB。窗口面板显示 PyTorch 设备属性 11,851 MiB，二者查询口径不同。训练报告的峰值表示当前进程内 PyTorch 分配器的最大分配量。它不包含独立模拟器和桌面全部显存占用。

[启动日志](after-reboot/kernel.log) 仍有内核模块签名验证警告。Secure Boot 原本关闭，当前内核允许加载。若今后启用 Secure Boot，需要确认内核信任模块的签名。`dpkg --audit` 无输出。

## 用户可以怎样复查

```bash
nvidia-smi
bash flowrl.sh doctor
bash verify.sh --cuda
MUJOCO_GL=egl bash verify.sh --camera
```

[doctor](after-reboot/doctor.log) 执行矩阵前向与反向，报告 Python 3.12.11、torch 2.11.0+cu128、torchvision 0.26.0+cu128、TorchRL 0.14.1、TensorDict 0.14.3、NumPy 2.3.1 和 CUDA 12.8。这里验证的是当前 Python 环境运行时和真实设备。终端末行分别为 [PASS 02_mujoco cuda:0](after-precision/ppo.log) 和 [PASS 08_camera_gru cuda:0](after-precision/camera.log)。

首次使用的浏览器跟随启动设备。已有图或浏览器中保存的选择会保留。若工具栏与后端冲突，选择顶部的 NVIDIA CUDA，再次执行。可对照 [原始故障](before-gui/error-build.png)、[具体报错](retry-gui/08-error-shown.png) 和 [重新训练](retry-gui/09-actual-update-设备与输入.png)。在「运行详情 → 设备与输入」核实 `cuda:0`。单步预览和评估不执行反传，只有训练才能核验梯度与损失。

## 修复后从空画布搭建

全新程序副本、独立项目库、数据目录、Chromium 和模拟器用户目录。未预设 `FLOWRL_DEVICE`，启动脚本默认选取 `cuda:0`。端口 8825，PID 13254 为 FCEUX 2.5.0，ROM 与 [MIT Homebrew 构建记录](../../evidence/environment/emulator.txt) 的摘要一致。全程只通过外部像素、键盘、暂停和可见帧号交互。没有访问内部游戏状态。所有实验图通过浏览器导出。

- [空白项目](acceptance/02-blank.png) → [窗口选择](acceptance/03-live.png) → [起始帧 4522](acceptance/04-read-counter.png) → [七种动作](acceptance/13-UP_A.png) → [复位](acceptance/20-reset.png)。窗口为 512×470 RGB，Crop 后 480×376。单帧经缩放、转灰度、归一化及 CHW 排列，首批为 `[1,1,84,84] float32`，CNN 接收范围 0–0.988235，均值 0.052099。计数器位于裁剪区外。
- [逐层 CNN](acceptance/22-network.png) 编码器 874,912 项参数。首层通道改为 31 后 [拦截不匹配](acceptance/24-channel-error.png)，末层改 128 后 [下游同步](acceptance/23-downstream.png)。8 步无记忆 CNN + PPO 梯度范数 0.556012。只改模型框为 GRU 后，第二批首帧接收到上批记忆，范数 0.309027。
- 在同一检查点、观测、动作 DOWN、价值及对数概率下，将测量权重 [0.1](acceptance/32-weight-01.png) 改为 [0.3](acceptance/33-weight-03.png)。总奖励从 0.057237 变成 0.170358。变化量符合 `0.2 × 0.565605`。未识别的分数、死亡、进度保持缺失。
- [接入辅助头](acceptance/35-loss-wiring.png)，CNN 输出 256 维与 7 维动作拼接，预测下一帧特征。目标停止梯度。主图 11 个节点、12 条边，共 1,339,304 项可训练参数。独立工程在此阶段没有导入先前图或修改源码。

### 训练、同步和梯度

[主训练记录](acceptance/runs/20261226T103240Z-b3b438b1/report.json) 和 [实际设备](acceptance/39-final-train-设备与输入.png) 显示模型、观测、图像、损失、损失缓冲区和梯度均在 `cuda:0`，`cudnn_conv_fp32=ieee`。实测 PyTorch 进程峰值 111.81 MiB。每次 30 帧，39 次决策逐帧核对 1,170 次。第 11、22、33 步到达 4852 帧并触发视觉终止，下一步回到 4522。全部按键均已释放。更新期间保持暂停。

| 计量项目 | 主训练均值 |
| --- | ---: |
| 最后一次窗口读取 | 0.265 ms |
| 预处理和信号统计 | 1.777 ms |
| 每步传至 GPU 的图像与信号 | 28,240 字节，0.216 ms |
| 策略推理 | 0.863 ms |
| 观测到发键 | 9.523 ms |
| 发键至释放 | 496.973 ms |
| 30 帧窗口步进 | 498.172 ms |
| 每次 PPO 更新，两遍 Adam | 20.887 ms |

主机各计时段有重叠。传输耗时含构建 TensorDict 和同步。按键时间以系统调用为界，不能直接测量模拟器内部何时锁存输入。三批各 13 步。末批策略项 −0.004339、价值项 0.070484、预测 MSE 0.004346，权重 0.2，合计 0.067014。梯度范数 0.494953。CNN、GRU、Actor、Critic 和预测头均更新，无重复优化参数。[GRU 时序](acceptance/39-final-train-GRU%20序列.png) 逐步和整批最大差 1.49×10⁻⁸，跨步传递误差为 0，重置输入记忆为 0。初始概率比误差最大 1.19×10⁻⁷。

### 独立评估、重启、替换环境

1. [关闭前](acceptance/runs/20261226T103305Z-e0d288f3/report.json) 读取第 3 次更新的检查点。32 步动作均为 UP_A，共完成两个回合，平均回报 −0.986925。该值是自定义视觉奖励。游戏胜率未知。
2. 关闭浏览器和后端，保留独立 FCEUX。新浏览器打开已保存的图，重新授权校准。[重启后](acceptance/runs/20261226T103350Z-a853cc21/report.json) 的全部动作、可见帧号、奖励分项、终止、截断及评估汇总完全相同。[再训练 13 步](acceptance/runs/20261226T103410Z-6e65eb96/report.json) 后更新编号从 3 到 4。[18 个 Adam 参数状态](acceptance/optimizer-restore.log) 从 6 步到 8 步，均有 CUDA 随机状态。恢复时重新开始回合。
3. 通过「另存新檔」切到 [MuJoCo 相机](acceptance/46-camera-env.png)。输入为 `[1,3,64,64] uint8`。编码器转浮点、除以 255。重设动作头、预测头和奖励，使用 TanhNormal。[8 步更新](acceptance/runs/20261226T103444Z-60aeaa56/report.json) 梯度范数 0.566591。[8 步评估](acceptance/runs/20261226T103447Z-39fe1b5b/report.json) 回报 5.995958。CPU 物理、GPU 网络，PPO 循环代码没变。

[从头构建](acceptance/build.log) · [关闭与恢复](acceptance/restore.log) · [环境替换](acceptance/transfer.log) · [浏览器日志](acceptance/browser.log) · [验收源码摘要](acceptance/source.sha256)。浏览器中的 204 表示该次运行没有可选的曲线输出。保存的服务日志已移除 WebSocket 查询参数。

## 附加对照与精度修复

在较早的 [GPU 首轮](gui/) 上另存实验，把测量框移至左侧挡板下方 `24,304,16,96`，K=8，每回合最多 12 步。初始帧 1481。基础权重 0，测量亮度权重 1，视觉终止权重 −1。以同一第 3 次更新检查点分别续训 18 批，每批 24 步、3 遍优化。比较两次实际独立运行，不据此推断最佳超参数。

| 配置 | 末批预测 MSE | 触发裁剪的末遍次数 | 最大记忆偏差 | 24 步评估回报 |
| --- | ---: | ---: | ---: | ---: |
| 原卷积设置，学习率 0.0003 | 5.5864 | 8 / 18 | 3.21×10⁻⁵ | 1.696814 |
| 原卷积设置，学习率 0.0001 | 0.0150 | 0 / 18 | 1.22×10⁻⁵ | 1.696814 |
| IEEE FP32，学习率 0.0003 | 6.0219 | 8 / 18 | 4.77×10⁻⁷ | 1.696814 |

[原始对照](target/metrics-check.log) 和 [原项目复测](retry-precision/metrics-check.log) 同时列出裁剪前与裁剪后范数。画面 [续训前](target/14-before-four-actions.png) 和 [续训后](target/12-four-actions.png) 均取第 1513 帧。动作由持续 UP_A 变为持续 DOWN_A，经过目标区后继续下移。此任务没有训练停留和追球。

[同帧诊断](target/precision.log) 用真实检查点、重复的首帧和重置掩码隔离卷积与 GRU 的误差。等特征时记忆完全相同。FlowRL 现在只在 CUDA 图像运行期间调整 [cuDNN 的卷积精度](https://docs.pytorch.org/docs/2.11/notes/cuda.html)，退出后恢复。该设置在同一进程内共享。精度修正没有抑制高学习率下的特征误差增长。以下为可选的只读复核，第一条无需 PyTorch 或网络。

```bash
python3 tools/verify_evidence.py
PYTHONPATH=.:vendor/CodefyUI/backend .venv/bin/python verification/cuda/target/precision.py
```

## 随包的低学习率示例

用最终验收主图复制出 [续训图](../../examples/Window_CUDA_Target.json) 和 [独立评估图](../../examples/Window_CUDA_Eval.json)，第 3 次与第 21 次更新的权重分别保存在 `verification/cuda/acceptance/` 和 `examples/`。使用 `lr=0.0001`，其余按上方目标区对照配置。图保留了动作和区域，目标窗口已解绑。请使用 [读档与授权说明](../../examples/README.md)。

以 4522 帧为起点，[原检查点](example/runs/20261226T103535Z-e1defcb0/report.json) 24 步全为 UP_A。用界面继续 [432 步训练](example/runs/20261226T103550Z-8fe7ab41/report.json)，3,456 次逐帧确认，18 批中 2 批末遍触发裁剪，末批预测误差 0.030122，最大记忆差 2.98×10⁻⁸。独立评估 24 步均为 DOWN_A，平均回报从 0 到 1.696814。更换为 [随包相对路径](example/runs/20261226T103726Z-6c8d7a91/report.json) 后复现。第 4554 帧 [续训前](example/08-before-image.png) 亮度 0，[续训后](example/12-after-image.png) 为 0.282802。该实验独立于首轮 1481 帧的对照。

## 自动化核验

| 范围 | 结果 |
| --- | --- |
| [基础回归](after-precision/regression.log) | 64 项通过，1 项跳过（独立 Isaac Lab），另有 22 项子测试和 8 项原生集成测试通过。 |
| [设备与外部环境](after-precision.log) | 17 项通过，含设备、实际 CUDA 权重恢复、卷积精度与异常恢复。此组和基础回归有重叠。 |
| [上游设备相关用例](after-reboot/upstream.log) | 169 项通过，7 项跳过。 |
| [前端](frontend-tests.log) 与 [构建](frontend-build.log) | 8,445 项通过，2 项跳过。483 个颜色对比关系、TypeScript 和生产构建通过。 |
| [图结构](after-precision/validation.log) | 8 张 examples 图及 6 张验收与对照图通过。 |
| [离线数值与摘要](evidence-check.log) | 实测记录、逐帧链、回报、检查点及 2,182 份程序和资源摘要均已核验。 |
| [离线浏览器](offline-page.log) | Chromium 1360、390、320 像素，15 组实验、两轮主训练梯度和对照截图可查看。 |
