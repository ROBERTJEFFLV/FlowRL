# FlowRL 外部模拟器验收报告

## 2026-12-26　P0–P4 可视化算法

参见[本轮验收矩阵](evidence/p0p4/ACCEPTANCE.md)和[空画布教程](examples/p0p4/README.md)。所有主项目均由实际 UI 搭建和导出。外部 Pong 仅核实画面、动作、代理奖励和训练链路。两个配对开局未测到训练后收益增加。下文的 Breakout 与早期版本为历史记录。

## 2026-12-26　Breakout 原生环境补充验收

**已完成一次两墙满分并可重复运行。** 按 [Atari 说明书](https://www.digitpress.com/library/manuals/atari2600/breakout.pdf#page=2)认定 864 分为胜利。环境为 Gymnasium 1.2.3、ale-py 0.12.1，`ALE/Breakout-v5`，每步一帧，粘滞动作概率 0.25。与 [ALE 默认四帧](https://ale.farama.org/environments/breakout/)区分。训练和评估均通过 Chromium 操作 FlowRL。复现见[使用指南](examples/Breakout.md)。

1. [训练图](examples/Breakout_Train.json)从空权重开始，种子 7。两段可编辑脚本从相邻画面计算四项特征并提供训练奖励。两层 64 单元 Tanh MLP，Categorical 动作，GAE、ClipPPOLoss、Adam。共 12,288 步、48 次更新。[参数、观测、损失、梯度在 RTX 4070 Ti 上](evidence/breakout/31-repeat-train-设备与输入.png)，模拟器在 CPU 上。无游戏内存输入。
2. [评估图](examples/Breakout_RL.json)移除了训练奖励。检查点加载后从新回合开始，原始游戏分数第 12,280 步到 432，第 22,689 步到 864。共 216 次击砖，余 3 条命。[独立回放核对](evidence/breakout/score-recheck.txt)使用已记录动作，逐步比对得分。第 22,720 步停止，环境未发出结束或截断标记。[报告](evidence/breakout/eval/report.json)与 [CSV](evidence/breakout/eval/evaluation.csv)可逐步检查。
3. 在隔离的代码副本、项目目录和浏览器会话里共用已安装的 Python 环境。从[空白图](evidence/breakout/newuser/02-blank.png)重新拖入 6 个节点、连接 5 条边，使用内置编辑器输入两个函数。[重新训练](evidence/breakout/newuser/10-trained.png)所得 Actor 的 4,740 和 Critic 的 4,545 个参数均与交付权重逐个相等。另存评估图、移除奖励、关闭浏览器、重启后端，[重新打开图](evidence/breakout/newuser/12-reopened.png)并加载新检查点。[重启后结果](evidence/breakout/newuser/15-restored.png)同样为 864，[逐步记录](evidence/breakout/newuser/eval/evaluation.csv)和末帧均与先前逐字节一致。
4. [初始三局](evidence/breakout/trials.json)的评估种子 10007、10008、10009 分别得到 849、864、805 分。三局均用第 48 次更新的相同权重。选取已知可胜的 10008 作为复现实例。训练奖励移除前后，该种子的前 22,720 个动作和游戏原始得分完全一致。

## 独立外部模拟器验收

2026-12-26，UTC。Ubuntu 22.04.5，Linux x86_64。浏览器使用 Chromium 和 Playwright 1.59.0。打开 [交互证据页](evidence/index.html) 可逐次检查动作与奖励，[操作指南](examples/README.md) 说明怎样从空画布复做。

## 结论与边界

| 要回答的问题 | 实测结论 |
| --- | --- |
| 能从真实外部画面完成训练吗 | **CUDA 和 CPU 分别通过**。FCEUX 独立进程，定向按键、画面确认、TorchRL ClipPPOLoss、GAE、Adam、独立评估与续训均已执行。 |
| 能否不写代码搭完这张图 | **界面流程通过**。独立工作区从 0 节点到 11 节点、12 条边，核心实验全程未写 Python 节点。实际操作者是自动化浏览器。尚未由独立的非编程研究人员做盲测。安装、启动和选择适合任务的视觉奖励仍需指导。 |
| 能更换环境吗 | **通过本次对照**。副本改用 MuJoCo 相机，又另存向量 MLP 版本，二者都使用同一入口完成训练与评估。 |
| 能在 CUDA 上跑通吗 | **重启后实机通过**。RTX 4070 Ti 上模型、输入、损失与梯度均为 `cuda:0`。见 [复验详情](verification/cuda/README.md)。Ubuntu 24.04 尚未实测。 |
| 学会玩游戏了吗 | **没有证据支持**。GPU 主模型在独立评估持续选择 UP_A，CPU 主模型持续 NOOP。额外的区域目标只考察挡板位置。没有验证追球、胜率、跨局泛化或收敛。 |

## 最新一轮 GPU 验收

修复内核缺少驱动模块、空白图首次选错设备和失败详情丢失后，在端口 8825 使用独立程序目录、项目库、浏览器和 FCEUX，重新从 [零节点](verification/cuda/acceptance/02-blank.png) 开始。沿用同一套浏览器操作，未导入旧图，也未在验收中改源码。结果为 [11 个节点、12 条边](verification/cuda/acceptance/38-ready.png)。[13 次运行](verification/cuda/acceptance/runs/) 全部完成。

| 检查 | CUDA 结果 |
| --- | --- |
| [主训练](verification/cuda/acceptance/runs/20261226T103240Z-b3b438b1/report.json) | 39 次决策，1,170 个连续单帧反馈，3 次 PPO 更新，5 组参数都改变。进程峰值分配 111.81 MiB。 |
| [评估](verification/cuda/acceptance/40-eval.png) 和 [重启后重放](verification/cuda/acceptance/44-repeated-eval.png) | 两次各 32 步，动作、奖励、帧号和终止条件逐步一致。每次完成两个回合，平均回报均为 −0.986925。 |
| [检查点恢复](verification/cuda/acceptance/optimizer-restore.log) | 更新编号 3 → 4，18 份 Adam 状态各自从 6 → 8 步。 |
| [MuJoCo 相机](verification/cuda/acceptance/51-mujoco-ppo.png) | GPU 训练，CPU 物理。连续动作评估 8 步，回报 5.995958。 |
| [附加的 GPU 目标区对照](verification/cuda/example/10-train.png) | 续训 432 步，实测 3,456 次单帧反馈。两个 24 步独立评估的平均回报由 0 提高到 1.696814。 |

对照实验中，初始挡板在测量框上方。第 4554 帧截图显示 [原策略](verification/cuda/example/08-before-image.png) 向上移动，[续训策略](verification/cuda/example/12-after-image.png) 已向下进入框内。第 4 步亮度从 0 升至 0.282802。模型仍持续向下，随后离开目标区。独立评估可以复做，见 [GPU 评估图](examples/Window_CUDA_Eval.json) 和 [原始记录](verification/cuda/example/runs/20261226T103726Z-6c8d7a91/report.json)。

下方保留早期 CPU 轮次及开发对照的记录。两轮独立初始化，存档帧号和策略不同。可用 [离线证据页](evidence/index.html) 的下拉框分别查看。最新源码核验使用 [GPU 验收摘要](verification/cuda/acceptance/source.sha256)。

## 历史 CPU 轮次的实验条件

- [硬件原始记录](evidence/environment/baseline.txt) 显示 PCI ID 10de:2782。[NVIDIA 支持表](https://download.nvidia.com/XFree86/Linux-x86_64/565.57.01/README/supportedchips.html) 将其列为 GeForce RTX 4070 Ti，[标称规格](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/) 为 12 GB。无 /dev/nvidia*，nvidia-smi 无法连接驱动。[CUDA 自检退出 1](evidence/tests/cuda.log)。该板卡实际显存不可读。没有更换驱动。
- Python 3.12.11、torch 2.11.0+cu128、torchvision 0.26.0+cu128、TorchRL 0.14.1、TensorDict 0.14.3、NumPy 2.3.1，另有 Gymnasium 1.2.3 和 MuJoCo 3.4.0。明确设置 `FLOWRL_DEVICE=cpu`。[CPU 探测](evidence/environment/doctor-cpu.log) 与 [实际训练设备](evidence/acceptance/39-final-train-设备与输入.png) 一致。
- 未发现用户 ROM。使用 [MIT Homebrew NES Pong 的固定版本](https://github.com/ZapadRo97/nes-pong-game/tree/baf4719f2af0889c9154c0311acf75a045807795)，在项目外用 ca65 和 ld65 构建。独立 FCEUX 2.5.0，静音，私有 Xvfb。只用外部窗口和按键，屏幕上的计数器用于反馈。没有访问游戏内存、模拟器原生接口或使用 Retro。见 [环境与哈希](evidence/environment/emulator.txt)。
- 第一轮 [开发日志](DEVELOPMENT_LOG.md) 和 [失败复现](evidence/development/) 保留了产品问题。修复检查器空端口和相机数据说明后，重新从独立目录重做。`rehearsal` 与 `transfer-check` 是较早的验证记录。下文以 `evidence/acceptance` 中最终的 13 份报告为准。附加对照及导入测试各自归档。

## 从空白到最终模型

1. 另建程序目录、项目库、SQLite、用户数据、模拟器 HOME 和浏览器上下文。仅复用安装好的解释器。端口 8817，PID 185492 为本轮外部游戏。普通启动会初始化原版八张示例图，未打开或导入已有训练图。通过 [新建项目](evidence/acceptance/01-create.png) 和 [空白图](evidence/acceptance/02-blank.png) 开始。浏览器测试只使用可见控件、按键、拖拽、页面文字和下载，无 HTTP 建图或写入 Graph JSON。
2. 选择新窗口，检查 [实时预览](evidence/acceptance/03-live.png)。窗口图像从 470×512×3 经 [裁剪](evidence/acceptance/06-Crop.png) 到 376×480×3，缩放为 84×84×3，转单通道、除以 255、变 CHW。实测第一批 `[1,1,84,84] float32`，最小 0、最大 0.988235、均值 0.0520992。CNN 输入范围保持不变。奖励向量和结束区域不会作为额外状态输入策略。
3. 手动通过七个动作，组合 Up+f 后 NOOP。[存档复位](evidence/acceptance/20-reset.png) 返回 1370。[首个真实决策](evidence/acceptance/runs/20261226T065518Z-03751765/report.json) 选择 UP，先后读取 1371、1372、1373，基础奖励 0.00135308。计数器位于观测裁剪框外。
4. [CNN 逐层检查](evidence/acceptance/22-network.png) 显示 `1×84×84 → 32×20×20 → 64×9×9 → 64×7×7 → 3136 → 256`，三个卷积和全连接后各有 ReLU。首层改 31 通道时 [阻止套用](evidence/acceptance/24-channel-error.png)，末层改 128 时 [下游同步改变](evidence/acceptance/23-downstream.png)。编码器 874,912 个参数。无记忆模型共 876,968 个参数，[8 步训练](evidence/acceptance/runs/20261226T065521Z-b2761a38/report.json) 初始概率比最大误差为 0，梯度范数 0.197210。
5. 只在 PPO 属性中切换 gru，hidden 256。两批各 5 步，每 4 步截断回合。第 2 批首步带入记忆范数 0.317403，回合首步为 0。整批和逐步最大偏差 1.49×10⁻⁸，传递误差 0，清零对照最大偏差 0.052099。按时间顺序在每批内重算，批首 detach，遇 reset 屏蔽前态。见 [界面](evidence/acceptance/28-gru-GRU%20序列.png)、[记录](evidence/acceptance/runs/20261226T065527Z-25d639f2/report.json) 和 [跨边界梯度测试](tests/test_external.py)。
6. 在图中加入 FlowRLReward、预测头、Loss 和 FlowRLAuxLoss。[最终图](examples/External_Simulator_RL_Demo.json) 为界面原样导出，target 空，checkpoint 空。分享时主动解绑，训练前重新选择与校准。[浏览器日志](evidence/acceptance/browser.log) 中 204 表示本次无可选输出，未记录前端异常或 4xx/5xx。

## 奖励是否与动作对应

窗口主实验采用 `0.5 × 覆盖区域的平均绝对像素差 + 0.3 × 测量区亮度 − 1 × 结束标志`。前两项均除以 255。测量框在挡板初始位置。结束框在右上角，比较本帧与复位帧的平均绝对差，达到 0.05 就终止。只观察到区域变化，得分、进度和死亡均为缺失。

- 同一检查点、相同画面、动作 DOWN_A 和价值估计，将 [0.1](evidence/acceptance/32-weight-01.png) 改为 [0.3](evidence/acceptance/33-weight-03.png)。原始亮度 0.565605，总奖励 0.0572370 → 0.170358，实测差值 0.113120917 与权重差乘亮度相符。
- 正式训练 39 次动作，3 次终止都发生在 1700 帧，区域差 0.247059。每次下一条记录从 1370 开始。奖励在复位前计算。第一次终止时总奖励 −0.996882。[逐步数据](evidence/acceptance/runs/20261226T065557Z-05900e74/report.json)
- 开发轮还测试了 PythonScript 公式，时间项 −0.05、权重 0.01、贡献 −0.0005。语法错误和整数奖励分别有可见报错。见 [两项自定义损失](evidence/development/runs/20261226T060148Z-a09ee972/report.json)、[错误语法](evidence/development/104-invalid-message.png) 和 [错误类型](evidence/development/105-invalid-dtype.png)。

## 梯度和更新

[正式训练结果](evidence/acceptance/39-final-train.png) 使用共享 CNN、GRUCell、Categorical、TorchRL ClipPPOLoss、GAE 和 Adam。每批 13 步、3 次采集、每批优化 2 遍。学习率 0.0003，γ=0.99，GAE λ=0.95，PPO 裁剪 0.2，价值系数 0.5，熵系数 0，梯度范数上限 1。

预测头读取 256 维特征和 7 维独热动作。目标为下一图像经过同一编码器的特征，复位前取样，停止梯度。最后一遍的目标形状为 [1,13,256]。策略损失 −0.00450244、价值损失 0.07011739、MSE 0.00540520，辅助权重 0.2，合计 0.06669599。初始概率比误差最大 1.19×10⁻⁷。整体验证中未见非有限梯度或重复优化参数。

| 模块 | 训练参数 | 最后一遍梯度 L₂ | 参数变化 L₂ | 损失路径 |
| --- | ---: | ---: | ---: | --- |
| CNN | 874912 | 0.146757 | 0.107559 | 策略、价值、辅助 |
| GRU | 394752 | 0.158659 | 0.114034 | 策略、价值 |
| Actor | 1799 | 0.257620 | 0.008913 | 策略 |
| Critic | 257 | 0.158104 | 0.004264 | 价值 |
| 预测头 | 67584 | 0.002286 | 0.037753 | 辅助 |

梯度由 autograd 在实际更新中测量。末批总范数 0.371592，未触发裁剪。批量重放与逐步执行最大差 2.98×10⁻⁸。另测 [允许目标梯度](evidence/development/runs/20261226T055600Z-84ea7b18/report.json)、[仅切断辅助到 CNN](evidence/development/runs/20261226T055608Z-00e46a88/report.json) 和 [冻结预测头 67584 项](evidence/development/runs/20261226T055610Z-8b5bb061/report.json)。另接 Actor 参数正则时，其梯度 2.565×10⁻⁵ 只到 Actor。

## 真实时钟、停止和故障

| 指标 | 正式同步训练均值 |
| --- | ---: |
| 最后一次 X11 图像读取 | 0.220 ms |
| 观测处理与信号统计 | 1.944 ms |
| 推理 | 1.508 ms |
| 当前观测到开始发送 | 14.191 ms |
| 发送到释放 | 498.684 ms |
| 外部步进 | 500.019 ms |
| 每批训练更新（两遍） | 103.741 ms |

同步时以屏幕等宽数字校准，逐帧比对每次前进。39×30=1170 次均连续。时间来自单调时钟。上表为不同测量区间，存在重叠，不能相加。记录的发送时间在发键调用前，释放时间在完成调用后。未测量模拟器内部处理输入的时刻。训练更新期间游戏暂停，下一步重新核对帧号。CPU 模式下没有 CPU 到 GPU 传输，GPU 峰值为空。

[异步实时实验](evidence/development/runs/20261226T061131Z-ecb619eb/report.json) 独立于上表。46 ms 动作时，实际两次观测间隔为 51.686–55.813 ms，计数增量 3 或 4。按实测间隔调整 γ 和 λ，优化前截断，优化后复位重新取样。改为 [1 ms](evidence/development/runs/20261226T061142Z-d1de4090/report.json) 时 12 次有 6 次帧号相同。[未校准时](evidence/development/runs/20261226T061203Z-f6427ce4/report.json) 精确帧差、重复与未采样帧数为空。画面相同不等于计数器没有前进。

- 持续触发时 [紧急释放](evidence/development/25-stop.png) 和 [切走焦点](evidence/development/26-focus.png) 均停止控制。暂停产生约 22.73 秒的观测到发键间隔，恢复后首先核对原帧号。运行中改图在下一次执行生效。
- 副本删除及恢复必需连线、改变图像尺寸、动作数和动作顺序、替换预测头、换回无记忆配置、读入不兼容检查点，均保留实际结果。检查点动作不匹配在环境复位前被拒绝。[开发日志第 9–10 节](DEVELOPMENT_LOG.md)
- [取消](evidence/development/runs/20261226T060202Z-8f1350d7/report.json) 保留 9 次完整动作，无更新。强制关闭浏览器后 [采样中止](evidence/development/runs/20261226T060717Z-2d259486/report.json)。[杀掉模拟器](evidence/development/runs/20261226T060737Z-e787d912/report.json) 后报告目标消失且无法确认释放，未向其他窗口重定向。

## 独立评估、持久化与额外对照

- [独立评估](evidence/acceptance/runs/20261226T065622Z-62952341/report.json) 使用第 3 次更新检查点。32 步全为 NOOP，两个 16 步回合达到时间上限，平均回报 2.72313046，无结束框变化。
- 保存并关闭图和浏览器。后端退出后重新启动，在新浏览器中从项目打开，显式再次授权与校准。[再次评估](evidence/acceptance/runs/20261226T065712Z-e2e98ea6/report.json) 的动作、逐帧序列、奖励各项、两个结束标记及汇总完全一致。[继续训练](evidence/acceptance/runs/20261226T065731Z-21930281/report.json) 的更新编号 3 → 4，[18 份 Adam 状态](evidence/acceptance/optimizer-restore.log) 的步数均为 6 → 8。恢复从新回合开始。
- 单独更换目标区域，固定复位状态、K=8、12 步截断。旧模型 [24 步回报 0](evidence/additional/runs/20261226T065850Z-8d0566ba/report.json)。[继续训练 432 步](evidence/additional/runs/20261226T065905Z-3c2bfb7e/report.json) 后，独立评估 [24 步均为 UP](evidence/additional/runs/20261226T070021Z-bdd17e8b/report.json)，平均回报 1.67123437。这里的目标区与主实验不同，两个实验的回报不可直接比较。
- 最后用另一目录的空项目依次导入六张导出图。窗口图重新选择 PID、校准并运行。两个相对路径检查点均可载入。第 21 次更新的 [导入评估](evidence/portability/runs/20261226T070301Z-9cc1b8a9/report.json) 重现 1.67123437。原始独立验收阶段没有使用导入。

## 更换 MuJoCo

将主图另存为 MuJoCo_Camera_Transfer。环境选择 Gym，任务 FlowRL-CameraPendulum-v0，小车向量 cart 用于奖励，camera 送入共享 CNN。实际相机 `[1,3,64,64] uint8`，编码器接收 float32，最大值 131/255。首层改 3 通道，Flatten 后 1024，连续动作头输出均值和尺度共 2 维，预测头输入 257。奖励改成环境分减去 0.5 倍位置误差平方和终止扣分。未改动 PPO。真实物理在 CPU 运行，EGL 渲染。

[单步](evidence/acceptance/50-physical-step.png) 后执行 [8 步训练](evidence/acceptance/runs/20261226T065805Z-64fb29c2/report.json)。TanhNormal，799907 个参数，初始比误差 0，梯度范数 0.577822，五个模块均有更新。[独立评估](evidence/acceptance/runs/20261226T065808Z-1a9463de/report.json) 8 步完成一个回合，回报 5.995747。

再另存 MuJoCo_Vector_MLP，删除编码器和预测支路。切换 InvertedPendulum-v5，用四个观测量及一个常量目标，Actor 和 Critic 为 5→64→2 与 5→64→1。总计 963 个参数。[两轮更新](evidence/additional/runs/20261226T070127Z-05d05cc0/report.json) 后 [评估](evidence/additional/runs/20261226T070130Z-cd361b88/report.json) 8 步完成一个回合，回报 5.98828。

## CPU 轮次当时的回归记录

| 检查 | 本机结果 |
| --- | --- |
| [bash verify.sh](evidence/tests/verify-final.log) | 61 通过、2 跳过（物理 CUDA、Isaac Lab 环境），22 个 subtests 通过。另有原生 CodefyUI 7 项、八张原图结构、行为克隆与可微动力学检查通过。 |
| [CPU 相机示例](evidence/tests/camera-final.log) | PASS 08_camera_gru cpu |
| [CodefyUI 后端选测](evidence/tests/backend.log) | 认证、配置、项目根及结果查询 36 项通过。未运行上游后端全部插件测试。 |
| [前端测试](evidence/tests/vitest.log) 与 [生产构建](evidence/tests/frontend-build.log) | 332 个文件，8442 通过、2 跳过，TypeScript、483 个对比度检查和构建通过。 |
| [导出图结构](evidence/tests/export-validation.log) 与 [离线核验](evidence/tests/evidence-check.log) | 六张图通过。当时 2182 个程序及资源文件与首版匹配，另核对浏览器脚本和随包模型摘要。 |
| [最初 CUDA 诊断](evidence/tests/cuda.log) | 当时驱动不可用。修复并重启后 [CUDA 已通过](verification/cuda/after-reboot/ppo.log)。 |

## 浏览器复跑

使用全新目录、独立模拟器、干净的存档目录和新的浏览器。脚本针对本次实测的 FCEUX 512×470 默认键位与中文界面。只在自己启动的隔离窗口上运行。该流程会创建名为 External_Simulator_RL_Demo 的项目，写入选定的模拟器存档槽，并产生短训练记录。

1. 按 [安装及窗口准备](examples/README.md) 打开独立 FCEUX，停在标题页，保持游戏运行。此阶段不要手动开局。复制启动器打印的显示会话环境到后端终端。使用新的项目库并记住本次 shell 变量，重启时沿用。

```bash
export FLOWRL_CODEFY_DATA="$(mktemp -d)"
export CODEFYUI_PROJECTS_ROOT="$(mktemp -d)"
export FLOWRL_DEVICE=cuda:0 MUJOCO_GL=egl PORT=8817
bash start.sh
```

2. 在另一个终端使用独立的 Python 浏览器环境。执行下列命令，把 FCEUX 的实际 PID 作为输入。请等游戏运行至少 20 秒，以便在计数器上读到四位数。构建停下来时查看 `04-read-counter.png`，输入实际帧号。

```bash
B="$(mktemp -d)"
python3 -m venv "$B/browser"
"$B/browser/bin/python" -m pip install playwright==1.59.0
"$B/browser/bin/python" -m playwright install chromium
read -r -p 'FCEUX PID > ' PID
"$B/browser/bin/python" tests/gui_external.py build --pid "$PID" --port 8817 --out "$B/results"
```

3. 等 `42-closed` 后，在后端终端按 Ctrl+C，保持模拟器和原变量。再次 `bash start.sh`，等服务就绪。回浏览器终端依次执行下面两条命令。第二条使用上一步已保存的项目副本，无需模拟器控制。截图、下载和可见面板文字写入 `$B/results`，运行报告仍在程序的 `runs/`。

```bash
"$B/browser/bin/python" tests/gui_external.py restore --pid "$PID" --port 8817 --out "$B/results"
"$B/browser/bin/python" tests/gui_external.py transfer --port 8817 --out "$B/results"
```

这是复跑真实 UI 的方法。若只需核验包内历史证据，在项目根目录运行 `python3 tools/verify_evidence.py`。不同工作区可能生成不同帧号、模型初始化及动作。请根据可见计数、计算关系和同一检查点的复现结果判断。当前支持范围见 [已知问题](KNOWN_ISSUES.md)。
