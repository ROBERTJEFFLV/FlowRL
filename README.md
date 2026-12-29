# FlowRL · 在 CodefyUI 里搭建 TorchRL 实验

## 先审阅一张图

首次安装见下节。安装完成后，可把编辑器与 MCP 指向同一隔离数据目录。以下命令按已配置的设备启动本机服务，启动脚本会执行设备检查。只做结构检查可直接用 `bash start.sh --validate docs/ActorLab.json`。

```bash
export FLOWRL_CODEFY_DATA="$PWD/.flowrl-mcp/editor"
export CODEFYUI_PROJECTS_ROOT="$PWD/.flowrl-mcp/projects"
mkdir -p "$FLOWRL_CODEFY_DATA" "$CODEFYUI_PROJECTS_ROOT" .flowrl-mcp/graphs runs
PORT=8112 bash start.sh
```

1. 打开 [本机编辑器](http://127.0.0.1:8112/)，从图表菜单导入 [ActorLab.json](docs/ActorLab.json)。点击模块追踪端口、查看源码和公式，切换到全部节点可核对完整接线。
2. 在同一仓库的另一终端按 [MCP 安装步骤](docs/mcp.md) 安装依赖，再用下方命令注册本机 stdio 服务。编辑器里点「AI 编辑」和「分享当前画布」。
3. 让客户端检查当前画布的模块、版本和连线。按字段[预览奖励修改](docs/mcp.md#使用-mcp-核对变量和改奖励)，核对单位和权重。发送提案后由本人确认，整批可一次撤销。停止分享即结束会话。

```bash
codex mcp add flowrl-review -- env FLOWRL_CODEFY_DATA="$PWD/.flowrl-mcp/editor" bash "$PWD/mcp.sh" --runs runs --canvas-port 8112 --allow-write
```

这里没有指定离线可写图目录。其他练习包括 [114 维合成观测](examples/breakout114/README.md)、[独立 EVAL 模板](docs/eval-layout.md) 和 [外部训练演示计划](docs/instinct-plans.md)。真实外部训练仍需可信适配器和独立授权。

## 从画布检查训练

在 Ubuntu 的仓库根目录首次安装用 `bash install.sh`。已有环境可直接重启服务，再刷新浏览器。预编译前端随仓库提供。默认沿用 CUDA 12.8，使用 CPU 可在启动命令前加 `FLOWRL_DEVICE=cpu`。

```bash
bash flowrl.sh doctor
MUJOCO_GL=egl PORT=8112 bash start.sh
```

在本机打开 `http://127.0.0.1:8112/`。从[新建空白图](examples/round2/README.md)开始，或在「圖表 → 匯入...」选择 `examples/round2/Release.json`。先执行 preview，再改成 train。诊断模式默认 summary。需要逐参数梯度和离线重放时，采集前把 audit 设为 full。检查点与固定批只加载可信项目产物。

**看哪条连线收到了梯度**　把 FlowRLRun 的 audit 设为 full，运行后进入「运行结果与梯度」→「在画布显示梯度」。修改图后旧标记自动清除。参阅[操作说明和真实截图](docs/visual-audit.md)，了解只读对比、门控记忆、变长批和多窗口离线合批。

## 可编辑循环和可微训练

入口是[共享 Actor 摆杆图](docs/ActorLab.json)。导入后可直接跑一批，在「运行结果与梯度」中选择数据示波器、损失分项或连线梯度。双击 FlowRLRun 可做接线预检。已有安装更新代码后请重启后端并刷新页面。

- [从空白画布搭循环](docs/differentiable.md)　复用采样 Actor，在 TorchRL 摆杆上展开多步，通过物理模型反向传播，切换完整和截断 BPTT。
- [设计优化顺序和分批训练](docs/training.md)　拆分 Actor 与 Critic、查看损失冲突，用 `FLOWRL_DEVICE=cuda:0 bash verify.sh --tensor` 核对单卡张量采样与更新。也可将设备改为 cpu。
- [用 MCP 接入 Codex 等客户端](docs/mcp.md)　默认只读，可在内存中设计计算图，核对梯度和损失冲突。
- [用 MCP 做消融和调参](docs/mcp-research.md)　选择性开启本地实验队列，用 Optuna 建议参数，在新种子上重训并复验。包含开源组件取舍、实测和复现步骤。
- [让 Agent 排查连线](docs/agent.md)　本地静态检查、预览修改、撤销与最小上下文。可运行 `bash start.sh --agent-check docs/ActorLab.json`。

## 已有示例与历史实测

- [12 月 28 日复验与性能对照](docs/validation-20261228.md)涵盖 22 个[界面导出示例](examples/20261228/)、九组逐张量比较、固定批梯度、CUDA 与独立模拟器。解压交付包后可用 `bash verify.sh --round2 evidence/20261228` 复算该批结果。
- [第二轮验收表](evidence/round2/ACCEPTANCE.md)记录真实 UI、运行目录、数值对照与未覆盖范围。[独立重建项目](examples/round2/)包含 CartPole、相机、记忆、PPO、SAC、世界模型和外部模拟器。
- `MUJOCO_GL=egl bash verify.sh` 跑基础回归。`bash verify.sh --cuda` 和 `MUJOCO_GL=egl bash verify.sh --camera` 复查实际设备。`bash verify.sh --round2` 用 CUDA 重算四张算法图及两次独立重建的梯度与更新，用 CPU 和 Gymnasium 对比配对开局。它不训练新策略。
- 兼容旧 PPO 时保留原节点。显式图必须同时接 rollout 和 optimize。旧检查点信息不完整时先看兼容提示，需要变更结构时先预览迁移。回退请保留原工作副本、用户目录和旧权重，另解压本版到新目录。新开实例可分别设置 `FLOWRL_CODEFY_DATA`、`CODEFYUI_PROJECTS_ROOT` 和空闲端口。
- 下方旧版安装示例仍适用于依赖安装。请将 ZIP 文件名替换成本轮包名。P0–P4 历史验收单独保留，Breakout 只附文档引用的历史记录，未附游戏与早期大附件。

**P0–P4 可视化算法版**　解压 `FlowRL-P0-P4-CUDA.zip`，进入 `FlowRL-cu128/`。新安装用 `bash install.sh`，已有环境用 `MUJOCO_GL=egl PORT=8112 bash start.sh`。按[空画布教程](examples/p0p4/README.md)连接第一个共享网络，或导入 `examples/p0p4/P4_SAC_Eval.json`。本轮[验收表与证据](evidence/p0p4/ACCEPTANCE.md)独立于下方历史实验。新版包省略早期大体积验收附件和 MNIST 下载缓存，旧记录中的相关链接仅在原工作副本可用。

打开画布，选任务和输入，展开网络或奖励子图，先看真实样本，再训练。这是一个本地研究工具。默认要求第一张可见的 NVIDIA 显卡，前端已编译，首次安装需要联网下载 Python 和依赖。无需 API 密钥。

**第一次使用**　先按下面的步骤安装。没有 ROM 时可以直接试 MuJoCo。要从空画布连接独立模拟器，按 [图解操作指南](examples/README.md) 逐步搭建。查看 [本次验收](ACCEPTANCE_REPORT.md)、[可交互的离线记录](evidence/index.html)、[已知限制](KNOWN_ISSUES.md) 和 [开发日志](DEVELOPMENT_LOG.md)。

**Breakout 打砖块**　使用 `FlowRL-Breakout-CUDA.zip` 时，把下方 unzip 命令中的文件名换成这个包名。[从界面训练或加载策略](examples/Breakout.md)，查看 [864 分实测画面](evidence/breakout/38-score-864.png)。这是 Gymnasium 的 ALE 原生环境，使用每步一帧的设置。

## 固定 CUDA 12.8 的训练环境

训练部分固定 `torch==2.11.0+cu128`、`torchvision==0.26.0+cu128`、TorchRL 0.14.1、TensorDict 0.14.3、NumPy 2.3.1、Python 3.12。启动脚本默认选择 CUDA。这里固定的是 [PyTorch 预编译包](https://pytorch.org/get-started/previous-versions/) 的 CUDA 构建版本。无需手工把系统 nvcc 换成 12.8。驱动和系统 Toolkit 由宿主管理。此包不修改系统驱动、其他虚拟环境和既有训练项目。

**历史 CUDA 实测**　Ubuntu 22.04.5、Python 3.12.11、RTX 4070 Ti、驱动 580.173.02。重启电脑后，从空白画布运行了独立 FCEUX 和 MuJoCo 相机实验。采样输入、模型、损失、梯度均在 `cuda:0`，独立评估和检查点续训通过。见 [GPU 记录](verification/cuda/README.md) 和 [设备面板](verification/cuda/acceptance/39-final-train-设备与输入.png)。早期 CPU 验收单独保留。Ubuntu 24.04 尚未实机验证。

**这台已修复的电脑**　在已有项目目录运行 `bash start.sh` 即可，无需重装。新浏览器默认跟随启动设备。旧浏览器或图若已选 CPU，可在顶部设备菜单选「NVIDIA CUDA」。执行后在「运行详情 → 设备与输入」检查 `parameter_devices`、`observation_device`，训练还应检查 `loss_device` 和 `gradient_devices`。若要用 CPU，明确以 `FLOWRL_DEVICE=cpu` 启动，并把固定为 CUDA 的图切到「跟隨設定（CPU）」或 CPU。

## 先跑一次

下载压缩包后，在它所在的目录打开终端。系统依赖只需安装一次。已有 Python 3.12 和可用虚拟环境支持时也可以直接解压。

```bash
sudo apt update
sudo apt install -y unzip ca-certificates python3-pip python3-venv libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri
unzip FlowRL-cu128-Ubuntu-CUDA.zip
cd FlowRL-cu128
nvidia-smi
bash install.sh
bash verify.sh --cuda
bash start.sh
```

如果只做 CPU 功能验证，请在解压目录执行下面一组命令。仍然安装固定的 cu128 包。启动检查失败时不会自动切换设备。

```bash
export FLOWRL_DEVICE=cpu
bash install.sh
bash verify.sh
MUJOCO_GL=egl bash start.sh
```

默认选择 `cuda:0`。多卡机器要指定物理卡 1，可在运行安装、自检和启动命令前执行 `export CUDA_VISIBLE_DEVICES=1`，在这个进程中它会成为 `cuda:0`。多卡并行训练不在此版本范围。请使用全新目录，保留旧包。只运行已审阅的模型、脚本和图。

- `bash flowrl.sh doctor` 检查精确的构建版本、可用显卡和真实矩阵前向及反向计算。缺卡、错卡或错误构建会报错退出。
- `bash verify.sh --cuda` 在临时目录用 02 图执行 MuJoCo + PPO 的采样、反传、更新、检查点和独立评估，检查参数、Loss、观测与梯度所在设备。输出应包含 `PASS 02_mujoco cuda:0`。训练结果的 `hardware` 和 `physics` 分别显示模型设备和物理设备。`process_peak_cuda_mib` 是整个进程中 PyTorch 记录的峰值分配量。
- 01–04 和 08 使用 Gymnasium 的原生 MuJoCo，物理步仍在 CPU 执行，网络可用 CUDA。小任务可能受张量往返和同步开销限制。08 的图像渲染还依赖独立的 OpenGL 设置。05、07 使用独立 Isaac Lab 环境，参照下表。
- 临时用 CPU 排错，可运行 `FLOWRL_DEVICE=cpu bash flowrl.sh preview` 或 `FLOWRL_DEVICE=cpu bash start.sh --run codefy/graphs/02_mujoco.json`。无头入口以环境变量选择 FlowRL 设备。GUI 运行时需让工具栏选中的设备与启动设置一致。CLI 的 `--device` 优先。直接从 Python 创建 Config 时仍需明确指定 `device="cuda:0"`。纯 PyTorch 数值例子和行为克隆例子保留 CPU 路径。

浏览器打开 [本机编辑器](http://127.0.0.1:8000/)。左边第二个图标 **Graphs** 是文件夹，首次进入看到空白画布属于正常情况。

1. 点 **01_preview → Run**。在下方 **Execution Log** 看当前观测、动作、下一观测和得分。此图只走一步。
2. 点 **02_mujoco**，双击 **Actor · Critic**，点击上方模型的 **Edit architecture**。修改层参数后点 **Apply**，再点 **Back** 返回。首次建议保持默认设置，点 **Run**，训练面板会出现 3 次更新。
3. 点 **03_custom**，展开 **Reward · Loss**，分别编辑两个 PythonScript。要直接体验图像和记忆，打开 **08_camera_gru**。远程或无显示器的 Linux 请在启动前设置 `export MUJOCO_GL=egl`。
4. 退出时在启动终端按 Ctrl+C。只运行自己信任的图和代码。服务监听本机回环地址。端口冲突可用 `PORT=8112 bash start.sh`。

首次启动会创建 `.codefyui/graphs/` 工作副本，不覆盖已保存图。要改实验建议先另存。实际结果位于 `runs/`。勿在脚本、图参数和文件名里写密钥。浏览器使用 CodefyUI 原生界面，部分菜单为英文。

## 八张界面导出图

进入 **檔案 → 匯入...**，选择 `examples/` 中的 JSON。首次运行请打开运行节点，先选择 `preview`，核对真实输入。下表列出每张图保存时的配置。使用 `eval` 的图请保留相应检查点。

| 图名 | 使用方式 |
| --- | --- |
| `MuJoCo_Camera_Transfer` | 本地相机、共享 CNN、GRU、辅助预测和连续动作。无独立窗口时先试这一张，需要 EGL。 |
| `MuJoCo_Vector_MLP` | 向量观测和两个可编辑 MLP，无需相机或 ROM。 |
| `Window_CNN_PPO` | 独立窗口、无记忆的 8 步 PPO。 |
| `External_Simulator_RL_Demo` | 从头训练，3 次更新。评估随包第 3 次更新时把 checkpoint 填为 `examples/External_Simulator_RL_Demo.pt`。 |
| `Window_Paddle_Target` | 从上述检查点继续训练 18 轮。测量区移出挡板初始位置。 |
| `Window_Paddle_Eval` | 读取 `examples/Window_Paddle_Target.pt`，独立评估 24 步。 |
| `Window_CUDA_Target` | 从最终 GPU 主图的第 3 次更新续训。测量挡板下方的区域，学习率 0.0001，18 轮。 |
| `Window_CUDA_Eval` | 读取 `examples/Window_CUDA_Target.pt`，评估 24 步。用来快速复核 GPU 示例。 |

所有窗口图都已解绑。需要独立启动 FCEUX，重新选择目标并校准读档后的帧号。见 [模拟器准备、逐层连线和故障处理](examples/README.md)。包内无游戏 ROM、模拟器、存档、凭证和 Python 虚拟环境。请保留检查点在 `examples/` 与 `verification/cuda/acceptance/` 下的相对路径。原版 CPU 和新 GPU 主图的层标识不同，请分别使用配套权重。窗口启动器只适用于本机 X11，首次运行前请确认开启的游戏和窗口属于自己。

## 八张原生图

| 文件名开头 | 用途 | 默认行为 |
| --- | --- | --- |
| 01_preview | 检查输入、单位和动作维度 | MuJoCo 真实一步 |
| 02_mujoco | 修改 Actor、Critic 和 CSV 参考曲线 | 连续 PPO，3 次更新 |
| 03_custom | 自定义奖励和附加损失 | 两个可编辑的 PythonScript |
| 04_gru | 连续采样、记忆重置和辅助预测 | GRU 在 64 步窗口内反传 |
| 05_isaac | 检查 Isaac Lab 安装和字段 | 4 个环境并行预览，需独立安装 |
| 06_discrete | 检查离散动作 | Gymnasium CartPole，两个并行环境 |
| 07_isaac_custom | 在 Isaac Lab 中使用画布定义的网络、奖励与损失 | 4 × 16 步后更新一次，另评估 32 帧 |
| 08_camera_gru | 真实 MuJoCo 相机、图像编码器、GRU 和独立 Critic | 64 × 64 RGB，短训练和评估，需 OpenGL |

**建议第一项修改**。在 02 中让 FlowRLTracking 的 weight 从 0.25 改为 0，检查样本中的 tracking 归零、reward 等于 env_reward。换回原值后，策略在动作前读目标，执行动作后用实际位置打分。只改参考值不会直接推动小车。若要换成自己的环境，先留空模型端口，用 preview 查维度，再接网络。

## Ubuntu 和两个运行环境

| Linux x86_64 | CodefyUI、TorchRL 和 MuJoCo | 随包的 Isaac Lab 3.1 安装脚本 |
| --- | --- | --- |
| Ubuntu 20.04 | 仅作兼容目标。脚本准备 Python 3.12，还需兼容驱动 | glibc 2.31 太旧。建议改用 22.04 或 24.04 主机或容器 |
| Ubuntu 22.04 | 优先使用已有 3.12，缺少时用 uv 下载 | 满足所测依赖的 glibc 版本要求 |
| Ubuntu 24.04 | 优先使用系统 3.12 创建项目虚拟环境 | 满足所测依赖的 glibc 版本要求 |

原包保留了 Debian 13 的历史记录。本次在 Ubuntu 22.04.5 上运行了编辑器和训练链路。Ubuntu 24.04 尚未实机验证。两个 CUDA 环境都需下载数 GB 依赖。请为 wheel 缓存和编译预留足够空间。项目内不要使用 sudo 运行安装或编辑器。安装完成后如移动项目，请在新位置重新安装虚拟环境。

**可选 Isaac Lab**。以下命令在 FlowRL 根目录执行。用 Newton 自带的本地倒立摆 USD 测试，无需下载远端地面资产。先停止已开的编辑器，确保新进程继承这些变量。

```bash
bash tools/isaac_install_cuda.sh
export FLOWRL_ISAAC_PYTHON="$PWD/.isaac-cuda-venv/bin/python"
export FLOWRL_ISAAC_LOCAL_CARTPOLE=1
export FLOWRL_ISAAC_DEVICE=cuda:0
bash verify.sh --isaac
bash start.sh
```

先打开 05，再试 07。Isaac 脚本选用 NVIDIA Warp 1.20.1 的 CUDA 12 构建，实际运行时检查 Newton 设备。首次启动编译物理内核可能较久。需要完整场景、外部 Isaac Lab 环境或其他任务时，读 [ISAAC.md](ISAAC.md)。两个环境的包版本不同，勿混装。本轮未验证 Isaac Sim、Lab 2.x、Newton GPU 物理或远程原场景。

## 训练时每条线做什么

- 环境提供当前观测。FlowRLTarget 可接常量、CSV 和本机 UDP 单标量。`include_target` 控制是否拼入策略与价值输入。FlowRLTracking 使用当步参考和动作后的观测，在 reset 前计算误差。`metric` 只统计，`add` 追加奖励，`replace` 替换奖励。自定义 reward_fn 最后执行。
- 环境交互不保留梯度。学习时重算动作概率，利用 TorchRL GAE 和 ClipPPOLoss 更新参数。自定义 loss_fn 必须返回连接当前参数的可微标量。普通仿真器给出的误差可作为奖励或预测标签。随包的纯 PyTorch 小例子单独演示可微动力学。
- 08 中图像由可编辑 CNN 提取 64 维特征，与小车位置、速度和标量目标拼接，共 67 维，送入内置 GRUCell。Actor 头收到 64 维记忆。Critic 只读完整状态和目标，共 5 维。`bindings` 与 `trainable_groups` 显示实际接线与可训练参数。图像首帧按需写入 `first_frame.png`。
- PPO 是训练算法，Actor 是供它优化的网络。当前可改网络、小段脚本、损失权重、梯度裁剪和冻结选项。GRU 内部门、GAE 和 PPO 的公式仍由库或后端实现。画布外层保持有向无环图。时间循环、环境重置和反向传播在 Python 内执行。

详细接线和端口见 [codefy/README.md](codefy/README.md)。CSV、UDP 报文、回放与行为克隆见 [SIGNALS.md](SIGNALS.md)。外部 Agent 可按 [AGENTS.md](AGENTS.md) 预览、校验、修改和撤销参数。支持单次引用子图里 Linear 的宽度调整。无需在线模型也能手工编辑和训练，未附带预配置的对话服务。

## 无图形界面与复现

```bash
bash start.sh --validate codefy/graphs/*.json
bash start.sh --run codefy/graphs/03_custom.json
bash flowrl.sh doctor
bash flowrl.sh train --model gru --source csv --csv-path examples/targets.csv --weight 0.5 --num-envs 2
.venv/bin/python -m examples.behavior_clone
.venv/bin/python -m examples.differentiable
```

单次运行创建独立目录。查看 `report.json`、`metrics.jsonl`、`trace_*.json` 与 `latest.pt`。只有完成训练更新才有新权重。界面训练要在同一张图设置 FlowRLRun 的 checkpoint 后选择 eval 或 train。无头图会保存 `graph.json`，浏览器用原生运行历史。**只用 config.json 无法恢复自定义模型和脚本**。纯 CLI 实验可以这样评估，把目录换成自己的输出。

```bash
D=runs/你的运行目录
bash flowrl.sh eval --config "$D/config.json" --checkpoint "$D/latest.pt"
```

恢复训练会加载权重、优化器、CPU Torch 随机状态及所选 GPU 的随机状态（如存在），重开回合。不能精确续接仿真器中间帧、实时流及记忆。评估使用训练种子加 10000。`episodes=0` 时未完成整回合，`mean_return=null`，请增加评估步数。

## 自检和故障定位

- `bash verify.sh` 运行以 CPU 为主的普通测试、图校验、编辑器集成、行为克隆和梯度数值检查。`bash verify.sh --camera` 使用 EGL 验证 08。`bash verify.sh --isaac` 验证本地变体的部分及整批重置，再跑 07。见 [验证说明](verification/README.md)。
- 下载失败时检查 PyPI、PyTorch cu128 wheel 索引和 uv 的 Python 下载源。也可用 `PYTHON=/已有路径/python3.12 bash install.sh`。脚本只建项目内虚拟环境，缺少 3.12 时优先复用 uv，否则通过系统 pip 将 uv 装在 `.tools/`。命令行核心可单独用 `bash install.sh --core-only`。
- 如遇 EGL 或 GLFW 错误，先检查显卡驱动和上述 Mesa 包，再在新终端用 `MUJOCO_GL=egl bash start.sh`。01 到 04 的向量观测不需要渲染窗口。
- 运行时形状不符，先查 `obs_key`、`critic_key`、`image_key`、目标是否拼入及动作维度。连续动作要求有限边界的一维 Box，离散要求单个 Discrete。矩阵动作、任意图循环、SAC、多智能体、硬件控制及自动部署暂未接入。Gym 的多环境使用 SerialEnv。当前整批更新，注重实验正确性，尚未做大规模 GPU 性能优化。

## 复核本次交付

1. 运行 `python3 tools/verify_evidence.py` 核对发布时的源码摘要、记录、时序、权重、梯度和检查点。无需连接显示器或加载模型。修改代码后发布摘要会失配。
2. 解压后用浏览器打开 `evidence/index.html`，可选择实测片段、逐条查看时序、动作和奖励。所有文件都在本地。
3. 需要重新通过浏览器搭建时，见 [实机复跑步骤](ACCEPTANCE_REPORT.md#浏览器复跑)。自动化浏览器与 FlowRL 使用不同 Python 环境。窗口控制需要显式选定目标。

## 源码和许可证

随包包含 [CodefyUI](https://github.com/CodefyUI/CodefyUI/tree/c87386f1f55ac73c150afa288971d056afd3be91) 3.5.0 源码及已构建的前端。新增部分按 AGPL-3.0-only 发布，见 [LICENSE](LICENSE)。保留上游 [NOTICE](vendor/CodefyUI/NOTICE)、[第三方声明](vendor/CodefyUI/THIRD_PARTY_NOTICES.md) 和许可文件。原包的 [Isaac 差异文件](codefy/isaac-origin.patch) 已应用。本次另有工作区、输出、层编辑和本机界面集成改动，详见 [开发日志](DEVELOPMENT_LOG.md)。未改动远端仓库。前端重建可在 `vendor/CodefyUI/frontend` 用 Node.js 22 和 pnpm 9.15.0 运行 `pnpm install --frozen-lockfile`、`pnpm build`。TorchRL、PyTorch、Gymnasium、MuJoCo 和可选 Isaac Lab 由安装脚本另行下载，保留各自许可。
