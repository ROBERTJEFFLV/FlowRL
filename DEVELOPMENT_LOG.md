# FlowRL 开发记录

## 2026-12-26　第二轮 P0–P4

本轮基于 main 的 212c7b89，在隔离的项目目录和用户目录使用普通屏幕与真实浏览器交互。仓库中原有的 breakout 附件留在原处。详细失败、恢复操作与运行 ID 见[本轮验收表](evidence/round2/ACCEPTANCE.md)。

1. CartPole 画布两条训练线同时删除后，旧执行器返回 9283 参数的预览。第一次只在展开图检测失败，因孤立节点已被剪枝。图执行器改查提交图和展开图，沿用已有运行入口。恢复两条线重新预览通过。
2. 扩展 Graph、Frame、CanvasLearner 的输入校验、实际读取计数、分项、调用版本和有界诊断。固定批从记录的动作规格和原始数据重建，复用 scores 和实际优化器。检查点新增输入、策略和严格训练三个层次的预检。参数组顺序乱序、手写 backward 和直接连接特权观测的负例均先失败再修复。
3. 记忆层复用 PyTorch 参数、状态与子图。修正子序列起点、逻辑批边界和截断自举。图像轴、分支共享和双输出脚本用相机图和 CSV 扰动核验。重命名丢失和删除端口无告警在嵌套副本复现并修复。
4. 结果页提供按实例、端口、环境、时间和版本定位，以及固定批切回在线、配置预览和对比。预测宽度故意错配时，初次定位落在外层汇总。Frame.get 改为根因优先，复测点击后直达 Error.out。两种分辨率的完整 UI 证据分构建保存。
5. 在同一画布执行三张新算法图。SAC 的回放槽位和写指针经过容量回绕复查。复用 ParallelEnv、原有窗口控制与独立 worker 入口。短跑与故障试验不改变默认采样方案。高并发一度使浏览器操作超时，保留现场，减少同时运行的后端后重开原图继续。
6. 交付目录包含匹配的前端构建、项目、独立计算程序和证据。未改系统驱动、安装锁或旧版证据。外部窗口只在获授权测试环境运行，交付不包含游戏、私有存档或控制权限。

## 2026-12-26　P0–P4 空画布迭代

| 用户操作和故障 | 原因与最小改动 | 复验 |
|---|---|---|
| 在空图寻找共享网络、单项梯度与优化顺序 | 旧入口在 Learner 内固定目标，CodefyUI 还有自动反传。用 `codefy/nodes/canvas_nodes.py` 传来源引用，`flowrl/canvas.py` 绑定真实采样和分阶段更新，`graph_engine.py` 避免 FlowRLRun 二次反传。保留旧入口。 | [空白起点](evidence/p0p4/base/02-blank.png)、[单边反例](evidence/p0p4/numeric.json)、[自定义标量及断开错误](evidence/p0p4/final/) |
| 右栏展开挡住环境端口、复制后布局重叠 | `FlowCanvas.tsx` 按可见区域避让小地图，右键插入真实截断节点。`autoLayout.ts` 处理断开的卡片。 | [36 组测量](evidence/p0p4/viewport/README.md)、[布局复测](evidence/p0p4/memory/layout-after.txt) |
| 双路输入、记忆与门公式无独立连接方式 | 复用 SequentialModel、子图实例、TensorDict 和 torch.nn 的 Cell。在 `flowrl/memory.py` 隔离 h/c、复位与截断。采样记录终止前观测及旧策略。 | [视觉换线](evidence/p0p4/vision/README.md)、[门输入单线变化与独立重放](evidence/p0p4/memory/README.md) |
| 关闭旧相机后新相机间歇黑帧 | EGL 上下文和帧缓冲释放先后不匹配。`flowrl/vision.py` 绑定所属上下文后释放资源，拒绝异常空帧。 | 3 项回归和 12 轮压力检查，新工作区重建 P1、P2 |
| 调试时动作梯度重复累计、无关参数组选中后才报错 | 分项观测污染 retained grad。清空动作梯度再总反传。优化前校验选择的参数可达，真实步数在采样成功后累加，仅反向时隔离 RNG。 | [失败](evidence/p0p4/base/preflight-red.log)、[修复](evidence/p0p4/base/preflight-green.log)、P3 两种执行比例和断点恢复独立复算 |
| SAC 恢复第二批时设备冲突 | TorchRL 存储从 CPU 快照按原设备恢复有误。只存有效槽，按采样设备还原并恢复写指针。 | [原错误](evidence/p0p4/base/sac-device.txt)、[重开续训](evidence/p0p4/ui/P4_SAC-continued.png)，回放从 16 增至 32 |
| 三个损失同名、权重无法试算、无效宽度显示 | `RunResults.tsx` 按来源显示节点名和实例，支持固定样本试算。复用 visible_when 隐藏不适用的参数，沿用原生 OptimizerNode。 | [试算](evidence/p0p4/reward/README.md)、[最终版 SAC 逐线操作](evidence/p0p4/base/release-ui.log) |
| 暂停的模拟器无法通过普通快捷键加速 | `adapters/controls.py` 在已有白名单增加 equal 和 minus。保留焦点、授权和逐帧计数。 | [独立速度、失联和策略复核](evidence/p0p4/bench/README.md) |

运行方案、未验证项、可移植性与回退见[本轮验收表](evidence/p0p4/ACCEPTANCE.md)。历史日志保留如下。

## 2026-12-26　Breakout 实际操作与修复

从[空白项目](evidence/breakout/02-blank.png)开始，经浏览器拖入 Start、FlowRLEnv、FlowRLPPO、FlowRLRun。所有图的编辑、运行、另存、删除连线和导出均操作 CodefyUI。后端脚本只用于开发诊断、回归和核对记录。

| 操作与现象 | 根因与最小修改 | 通过界面重试 |
| --- | --- | --- |
| 输入 `ALE/Breakout-v5`，预览报 [Namespace ALE not found](evidence/breakout/04-ale-preview.png) | 环境未安装注册 ALE，默认观测绑定也假定有向量。`requirements.txt` 锁定 ale-py，`flowrl/config.py`、`rollout.py`、`runner.py` 用现有 GymEnv 与共享视觉分支，提供帧数和动作粘滞概率 | [看到真实 RGB 和四种动作](evidence/breakout/05-ale-rgb-设备与输入.png) |
| 短训 CNN 后评估 768 步，原面板看不出为什么没分 | 缺少动作统计和单局原始得分。扩展 `flowrl/runner.py` 与前端 `FlowRL/RunResults.tsx`。保留跨批次的模拟器状态，输出 CSV | [重跑同一权重](evidence/breakout/09-base-retry.png)确认 768 次 NOOP，策略没发球。仅凭短训无法判断 CNN 上限 |
| 想在图里提取球和挡板位置，[找不到观测函数入口](evidence/breakout/08-no-feature-port.png) | `flowrl/vision.py` 用 Gym Wrapper 封装两帧变换。`codefy/nodes/flowrl_nodes.py` 允许 PythonScript 向运行节点传入 `observation_fn`，检查向量长度和有限性 | [预览四维输入](evidence/breakout/12-confirm-vector.png)，再接入奖励。沿用 TorchRL PPO，48 次更新后第一局 849 分。续训到 72 次更新同种子仅 449 分，保留第 48 次权重 |
| 设置页[误报 CPU 版](evidence/breakout/22-wrong-cuda.png)，训练详情却显示 CUDA | 前端 `Toolbar/SettingsPopover.tsx` 把推荐构建与已安装构建不同误判为 CPU。改为检查已安装 CPU 构建和设备可用性 | 重启后[显示可用的 RTX 4070 Ti](evidence/breakout/27-cuda-fixed.png)，未更换驱动或 PyTorch |
| 清空两墙后继续跑满 45,000 步 | ALE 此时仍未结束。运行节点增加可选单局与原始得分目标，按批次停评估，记录首次达标步数。保留真实终止与截断字段 | 删除训练奖励节点，重新评估。[结果页](evidence/breakout/38-score-864.png)显示达标、末帧和 0 次自然结束 |

后端回归在 `tests/test_arcade.py`，前端回归在 `RunResults.test.tsx` 和 `SettingsPopover.test.tsx`。运行 `bash verify.sh`、`.venv/bin/python -m pip check`，前端运行两项 Vitest 测试文件和 `npm run build`。[测试摘要](evidence/breakout/test-results.txt)记录通过数。更新了随包提供的前端，保留重建后新文件名的跟踪规则。

## 早期外部模拟器记录

本次以实际交互为准。路径从仓库根目录起算，时间用 UTC。已有 `AGENTS.md`、八张样例图和系统驱动保持原样。工作目录没有 Git 元数据，基准用文件摘要核对。

## 2026-12-26 启动和外部程序

- 05:06 首次 `bash start.sh` 提示先安装。使用包内说明的 uv、Python 3.12.11、PyTorch cu128 索引、requirements 和 CodefyUI 安装脚本。为节省磁盘，校验本机已有相同版本的 NVIDIA 二进制依赖后复用其只读库文件。没有向其他 Python 环境安装软件。
- Ubuntu 22.04.5 的 PCI 列表有 10de:2782，内核没有可用的 NVIDIA 接口。CUDA doctor 退出 1，CPU doctor 退出 0。依照本次任务的 CPU 验证授权继续。GPU 型号和显存以驱动实际查询为准，本机无法报告。见 `evidence/environment/`。
- 找不到用户 ROM。单独编译上游开源 Homebrew，未链接到 FlowRL。使用 Xvfb、独立的 FCEUX 用户目录、静音和定向窗口输入。创建 X11 认证文件时曾误向默认显示添加一条临时记录，已移除该新增记录，保留原有两条并验证连通。后续使用独立显示器及认证文件。
- 在模拟器界面先校准外设。按句点、逗号显示帧和手柄，反斜线暂停步进。按住 Enter 并步进后放开，游戏开局按 I 存档。用 P 读档再走一步，屏幕显示 2568。按住 Up + F 推进五帧显示 2573，玩家一的挡板上移且手柄同时亮两处。松开后两帧显示 2575，手柄恢复。重复读档加一步后回到 2568。证据为 `paused.png`、`upcombo.png`、`release.png`、`restore.png`。此处只验证外设本身，FlowRL GUI 另验。

## 变更记录约定

按使用顺序记录目的、最低条件、缺口、现有能力、最小改动、复用范围和简化选择。每项给出复现操作、改动位置、测试和原界面复测结果。采样、训练和评估分开记。

## 01　切换项目后只有布局进入项目（生命周期）

新建并打开 External_Simulator_RL_Demo，点空白图、保存，搜索并拖入 FlowRLEnv，再保存。关闭标签，点“開啟已儲存的圖表”和版本控制。界面显示八张其他图，版本控制只有 layout。参见 `evidence/development/00–11` 对应截图。无前端异常。磁盘确认 index、nodes、edges 留在共享目录。

研究者要把同一个项目交给同事。图、布局和资产必须归属同一项目。启动脚本把四个路径都设成强制覆盖，阻止了内置 derive_project_roots 和最近项目恢复。让脚本只给出未打开项目时的默认根，保留显式用户配置的优先级，用原生机制切换所有项目。无需另写项目存储或自动搬迁旧文件。

测试 `tests/test_project_roots.py` 从 1 失败到 1 通过。改动位于 `tools/start_codefy.sh` 和 `vendor/CodefyUI/backend/app/config.py`。用界面导出刚才的单节点图。重启后自动回到同名项目，列表为空，用界面导入该单节点图并保存，版本控制出现 index、nodes、edges 和 layout。见 12、13。原共享副本保留。

## 02　环境无法选择本机窗口（功能、数据、交互）

在节点搜索框试 Window、Capture、环境和 FlowRL，拖入 FlowRLEnv，只有 gym 和 isaac。设置里只有 CodefyUI 版本和 CPU。用户需要先知道运行栈并看清将要输入模型的张量。关键条件是选择一个可核对身份的窗口、获取其客户区和逐阶段查看数据。现有 Dataset 变换针对静态数据，缺少持续的外部来源。

复用 FlowRLEnv 参数、NodeParamList、原生更新与撤销、apiFetch 认证、hardware.check_device、runner.versions、Pillow 和 NumPy。加 window 入口和其展开式设置。用同一处理函数预览及采样。仅 X11 窗口适配依赖 python-xlib，无需游戏插件、虚拟显示驱动或另一套项目编辑器。动作暂不接入预览。

实现位置为 `adapters/window.py`、`codefy/editor_api.py`（早期名为 window_api.py）、`FlowRLEnv`、`NodeParamList`、`WindowEditor`、受 FlowRL 启动开关保护的 FastAPI 路由。单测从缺少适配器到 3 项通过。原项目从搜索 Capture 找到入口。进 window 后选择 FCEUX，7.8 Hz 为预览实测频率。拖框 (16,30,480,376) 排除菜单和计数器。依次查看各阶段，灰度 Tensor 1×84×84 float32，改为 96×80 后为 1×80×96，关灰度为 3×84×84。见 14–19。

## 03　动作没有入口、预览难以读数（功能、时序、安全、界面）

搜索 Action Mapping 与 keyboard 无结果，窗口设置仅能读画面。84×84 预览实测只有 84 CSS 像素，卡片展示原始设置串。用户要在训练前亲自核对组合键、释放与 K 帧。至少需要可编辑的键表、定向按键、焦点和连接保护、可验证的时间反馈。复用原窗口、X11 的定向 KeyPress / KeyRelease、模拟器普通快捷键和屏幕计数器。增加同一设置面板的动作区、紧急释放和最近邻显示放大，避免全局模拟键盘、硬编码某个游戏或重复搭建预览界面。同步模式需让用户指出可见计数器，用连续十次单帧校准等宽数字模板并校验进位、每步及重置。

改动在 adapters/controls.py、Window.key、FlowRL/Actions、ControlBar、WindowEditor、BaseNode 和本地接口。先让键表、丢帧计数、控制租约测试失败，再实现。6 测试通过。用独立显示器的窗口校准，GUI 逐项配置 NOOP、UP、DOWN、A、B、UP_A、DOWN_A。组合 Up+f 实际帧序 2568→2569→2570→2571→2572→2573，用时 77.2 ms，随后 NOOP 到 2578。读档复位到 2568。对 120 帧动作分别点紧急释放、把焦点移至另一个 X11 测试窗口均中断。释放后需重新启用。见 21–26。预览改为 430 CSS 像素，卡片显示通道、高、宽和动作数。观察到状态栏的上一次按键可能滞后一次心跳，手动完成时须直接刷新状态。

## 04　空白网络、形状和错误定位（交互、数学）

拖入 SequentialModel，编辑架构。默认有 12 个节点，输入只能改端口名。把首层 out_channels 改为 31，后续仍收 32，未提示不匹配，套用仍可用。取消这一修改。见 27–31。用户需要从边界节点逐层组装，并在启动外设之前判断下游尺寸。现有空图、布局、端口和 GraphModelModule 都可复用。添加清空到 Input/Output、选层追加至单输出和可选的样例形状。按照实际 v2 边关系用 PyTorch meta 和 hooks 推导，不另写卷积算式。小模型做独立数值前向，诊断不修改训练模型或随机流。多分支仍可手连。

测试 `tests/test_model_check.py` 从无实现到 3 项通过。修改 LayersEditorModal、graphSerialization、ShapeCheck、codefy/model_check.py 和 editor_api.py。重做 31 通道错误，编辑器报出 c2 需要 31 且禁用套用。清空到 Input / Output 后输入 1x84x84，逐层点击 + 和填参数。显示 32×20×20 → 64×9×9 → 64×7×7 → 3136 → 256，874912 参数。改输出 128，ReLU 和输出同步变 128，改回 256 完成前向。见 32–36。

## 05　运行器尚无窗口环境，价值分支无法复用图像

原图新增空白 Actor、Critic，逐层填 Linear(256,7)、Linear(256,1)，连实线至 actor、critic，连接 encoder、ppo、env。首次提示缺少 Start 属于正确引导，接 Start.trigger 到环境后运行。原生模型节点执行日志报告 874912、1799、257，FlowRLRun 在 Config.validate 拒绝 window。见 38–40 和 40-run.log。

需要在已校准的目标上完成 reset、采样、奖励、PPO 及独立评估。必要条件是兼容环境契约、策略与价值都可读图像，帧数、时序和设备可见。原采样器只给 Actor 图像，Critic 只能读向量。扩展 make_env 加独立 TorchRL EnvBase，复用 TensorDict、现有 policy、GAE、ClipPPOLoss 和优化器，增加共享视觉输入并保留原非对称分支。环境只发出图像与可解释的视觉统计，跟踪信号不作为隐藏策略输入。先用可见像素平均绝对变化作为接口奖励，无进度含义。每次决策记录已确认的帧、采集与推理时间。

`tests/test_external.py` 起始缺少 WindowEnv，接入后真实 TorchRL + 内存像素夹具验证时序、两次截断、更新三个网络、独立评估通过。实现位置为 adapters/external.py、FlowRLEnv/FlowRLRun、Config、rollout、models 和 runner。画布还暴露两个小问题。动作刚结束时旧心跳仍显示按下，长层名把 + 挤出列表。需要即时反馈和能点到的控件。复用心跳状态、现有布局和 title，只在动作完成时清空显示并限制名称列。

GUI 重试，同一张图预览成功。首帧 1×1×84×84，平均 0.052099，动作 DOWN，计数 2568→2571。8 步 CNN 训练首次更新概率比误差 1.19e-7，梯度范数 0.596506。只在 FlowRLPPO 从 mlp 选到 gru 并设 hidden=256，回合上限设 4。再次运行得到两段 0..3，截断两次，梯度范数 0.442947。见 41–46。

## 06　序列和梯度无法从图中核验（可观测性、数值精度）

在检查器展开 FlowRLRun 输出，只有 JSON，微小损失在训练表显示为 0.0000。检查器字符串默认还会截断到 4000 字符。用户需要知道这次运行实际用到哪些权重、梯度及隐状态，能用这次的检查点继续操作。复用 TensorDict 的 memory / memory_out、torch.autograd.grad、已有结果端口、运行存储和参数更新。添加可关的诊断开关，仅最后一个 epoch 分解各损失和参数变化，输出有限行数。复用 get_dist 的批量重算，与实际单步比较，再做置零对照。用独立梯度试验检查跨 reset 及窗口边界。扩展现有输出读取的显式长度选项，默认预览保持原限额。不另存模型或维护第二套结果服务。

实际改动在 models.Learner、FlowRLPPO、codefy/nodes/flowrl_nodes.py 中的 summarize、RunResults、BaseNode、output_queries.serialize_value。复用 RunsPanel 的 formatLoss。新增的检查超长字符串测试先失败，扩展后与循环测试共 17 项通过，原生 7 项，前端 ResultsPanel / RunsPanel / NodeParamList 187 项。原图重载后选 5 步 × 2 批，每 4 步截断。批界输入 0.3086507 等于上批输出，重置为 0，实测重放最大误差 1.49e-8，强行清零改变输出 0.05351。4 组参数均变化。见 49–52。

## 07　画面结束条件与奖励分解（功能、时间语义）

在画布搜索 Reward 与 FlowRLTracking。后者只比较一个标量和目标，不显示各项，也无法按画面终止。删除刚拖入的跟踪节点，改用 PythonScript 的原生代码编辑器编写返回函数，接 reward_fn，预览末值为 -0.05，功能可用，缺少无代码调权和分解。用手动按住 UP 70 帧，NOOP 120 + 120 + 20 帧，观察到对方数字从 0 变为 1，右侧 (432,38,16,18) 相对起始图平均绝对变化为 0.24706。左拍在中段时 (24,264,16,16) 平均亮度 0.56560，上移后为 0。见 53–61。假设目标为维持中段覆盖，右侧记分区域变化表示本轮结束。仅测量像素，未识别任意比分、死亡或通关。

需要在已有画面上选取测量区域、设置相对于 reset 画面的变化阈值，并能在每个转移看到原始量、系数、各项及最终值。复用 WindowEditor 拖框、原始采样、TorchRL 的 terminated / truncated、既有 reward_fn 与 PythonScript，不添加游戏类别。补充一个可选的 FlowRLReward 通用函数节点，把已有奖励、指定观测的基础运算、结束标志与可选函数加权。控制逻辑和任务语义彼此独立。直接使用 PythonScript 的接线保持有效。

改动在 adapters/window.py、adapters/external.py、WindowEditor、editor_api、FlowRLReward、flowrl/rewards.py、rollout.scores、runner.preview 和 RunResults。两个失败用例修复后共 21 项通过。GUI 框选两区并连接 PythonScript → FlowRLReward → FlowRLRun，双精度保存的结果差 0.1131209135，等于 0.2 × 测量值。先发现两次冷启动动作不同，再用同一检查点做受控对照，动作、观测、价值和对数概率一致。长步长实测 2568→2928，末步变化 0.247059，判定 terminated 且非 truncated，下一轮重置到 2568。见 62–69。每次行动期间仅采样起止状态用于奖励，终止检测在动作末端。

## 08　MSE 没有预测来源与目标（架构、梯度）

GUI 拖入新网络 Predict next，空白添加 Linear(263,256)。Loss 选择 MSELoss，接到 FlowRLRun.loss_fn，执行失败提示缺少 target。StopGradient 搜索为空。根因为 loss_fn 给 Python 回调传一个上下文，MSE 需要两个张量，原有辅助项只能预测一个标量，采样后也没有保存下一帧。见 70–74、74-mse-error.log。

用户需要把动作与当前特征联合预测下一特征，指定梯度去向。必要条件是能连接当前编码器、下一时刻编码器、预测头和已有 Loss，保存复位前图像，能控制目标截断并核验。复用原生 SequentialModel、Loss、辅助头、Adam 去重、模型快照、梯度面板。补充一个损失配置节点，明确约束共享同一编码器的场景，独立的 loss_fn 保留给可微 Python 损失。只在启用特征预测时持有下一图像，跟踪辅助头仍照旧。避免引入另一个训练器。运行前拦截 MSE 接错、重复启用辅助头、维数不符和无可训练路径。

修改 models.FeaturePrediction、Learner、Sampler、runner、FlowRLAuxLoss、FlowRLRun 及 RunResults。两个新增测试从导入失败到通过，合计 53 通过、9 跳过，原生 7 通过。原错误线先给出接法提示。用键盘选边删除，然后将共享 CNN 连至 source 与 target，263→256 接 predictor，MSELoss 接 criterion，输出连 auxiliary。实测 8 步，目标 [1,8,256]，辅助项 0.00275697 × 0.2，梯度到达编码器和预测头。切换 stop_gradient 后 target_grad 跟随变化。切断 learn_encoder 后 CNN 只收 PPO，冻结预测头后 67584 个参数均不变。见 75–81。

## 09　副本中的兼容性与生效时点（交互、生命周期）

另存为 Failure recovery。删除已用的预测头，执行被正确拒绝且指出缺失端口，Ctrl+Z 恢复。暂停时画面计数保持 2577，模拟器底部的临时读档文字自然消失。22.73 秒后恢复，按原设置完成 24 步。暂停时将预测头改为 128，旧任务仍为 256，下一次执行才发现 128 不兼容，缺少提示。见 82–90。

删掉一个动作后提示 predictor 需要 262。改样例与 Linear 输入、Actor 输出 6 后再次训练成功。使用同一检查点评估时，将动作 1 改成相反方向仍成功，这是风险。另把图像宽改为 96，运行已经读档才报告 3584 与 3136 不匹配。见 91、94–97。

用户要在操作外设前发现接口错误，确认当前模型的生效时点和恢复的是哪个模型。现有 checkpoint 只检查少数配置，再按张量形状加载。复用 TorchRL observation_spec 的形状、实际 PyTorch 前向、检查点已存配置、当前运行状态。外部环境先按声明规格核对各网络与参数组，后读档。不把零值检查计为样本。检查有序动作映射、图像输入约定及优化器参数名。层编辑与运行入口说明更改何时生效。让编辑器可引用已连接的窗口尺寸，不引入新的项目格式。

改动在 Sampler、Learner、runner.restore、RunResults 和 LayersEditorModal。54 项 Python 测试及 7 项原生测试通过。复测 96 宽，未启用控制时已报 encoder 不兼容，使用窗口尺寸按钮定位 Flatten=3584。相同数量换键位也拒绝加载。两次均 0 次读档，模拟器窗口前后截图 SHA-256 相同。见 98–100、guardbefore 与 guardafter。禁用时的正常预览也不会自动授权。见 102。另试错误 Python 语法与返回 int64，分别提示具体行和必须返回 [1,1] 浮点。恢复原代码并增加独立 Actor L2 项，梯度范数 2.565e-5，仅影响 Actor。运行中打开模型出现下次执行生效的提示。见 103–108。

## 10　旧检查点与中断后的权限（兼容性、生命周期）

恢复正确映射后，第 08 项产生的旧特征检查点被误判为旧标量任务。新加的 aux_kind 在旧文件里不存在，尚需用已有标量权重和辅助状态判别，保留严格的参数校验。见 101。标准停止按钮中断后有 9 个完整转移，未做 Adam 更新。强制关闭整个浏览器时，旧租约到期前仍推进帧，累计 14 个转移后停止。另一次关闭模拟器，进程先保留黑色窗口，无法识别数字导致采样中止，但控制条仍显示启用。进程完全退出后，面板正确拒绝旧窗口。见 109–115。

用户需要在失去连接或视觉反馈时停止，异常关窗后不可自行重连。现有两秒心跳不能及时识别浏览器消失，控制上下文由 ExitStack 跨步持有，正常 close 不会把内部异常传给其异常分支。复用原认证请求、ASGI 连接状态、X11 焦点及现有租约。把心跳改为单个连续短轮询请求，监听断开，保留超时后备，显式对读档和步进失败撤权。无需新增桌面守护进程。

第一次修正后 57 项测试通过。新模拟器 PID 166889，在界面重新选择并校准，恢复六动作旧检查点评估 4 步成功。关闭浏览器的实机复测仍失败。单调时钟 10758147727153 ns 开始关窗，10758159007431 ns 完成，最后动作释放为 10759056591415 ns。HTTP 请求的断开检测在此服务栈未能及时触发，仍靠超时。见 116–118、cut1 和 cut2。需要覆盖整个控制会话的连接。改用已有 FastAPI 与浏览器 WebSocket，复用 CodefyUI 会话校验以及原心跳和按键保护，仅保持控制授权，不传输画面或执行图。令牌经首条消息发送，避免进入地址。继续保留超时以应对连接半开。

改为 WebSocket 后，57 通过、9 跳过。再做强关浏览器，关闭前最后一次完整动作释放早于关窗 124.57 ms，未完成的下一动作没有写入批次，计数停在 2626。两次检查游戏区和计数器一致。在模拟器单独再推进两帧，手柄图标恢复。训练期间终止模拟器进程，连接撤销，界面如实提示目标已消失、无法确认 f 释放。旧目标不能继续使用。见 119–122、wsclose1、wsclose2、wsafter、abrupt-close.log。改动为 ControlBar、editor_api.control_socket、controls.revoke_on_error 及 runner.restore。

## 11　异步实时与优化空档（时间语义）

新启动的模拟器尚未暂停时打开动作面板，只能按计数器校准。不能表达没有单帧键的持续运行目标。见 123。需要真实的捕获与动作时间、重复帧和不可测量项，以及隔离优化期间的无控制区间。复用同一个窗口、许可、定向按键和采样器。仅在明确选择实时模式时，按期望毫秒数释放并记录实测值。若已校准屏幕计数器则记录可见帧差，未校准显示未知。纯像素相同标为相同图像。每个训练批次末按时间截断，优化结束后重新复位并清空记忆。TorchRL 的 GAE 接受逐转移的张量折扣，按实测间隔相对标称动作周期换算。同步路径仍需逐帧反馈。两者都只用外部可见信息。

新增实时测试 2 项通过。全量回归中有 1 项失败。多环境 SerialEnv 在初始化前调用 getattr 探查属性，TorchRL 递归访问尚不存在的子环境。需要保留原有同步向量环境的惰性初始化。复用 runner 读设备元数据时的 vars(env)，只查实例实际设置的值。见 async-test.log 和 async-retest.log。

适配改动在 WindowOptions、Control、WindowEnv、Sampler、runner、Actions、ControlBar 和 RunResults。59 项通过、9 跳过。先同步校准，再用模拟器 Pause 恢复运行。实时手动 UP_A 为 46.6 ms，画面 2592→2595。两批各 6 步的训练在设定 46 ms 下观测间隔 51.7–55.8 ms，每步实测跨 3 或 4 帧。改成 1 ms，12 次读数有 6 次计数相同。重新连接但不校准时，帧号显示缺失。见 124–129。同步切回 mlp，六动作和两个损失照常更新。把该检查点加载至 gru 遭到正确拒绝。见 130–131。

通用性开发试验见 132–138。另存 Camera compatibility，换 Gym / FlowRL-CameraPendulum-v0。用 cart 作奖励输入，camera 为 3×64×64，选择 shared_visual，修改 CNN 首层通道和 Linear(1024,256)、Actor(256,2)、预测头(257,256)。移除两段可选 Python 代码，设置奖励为环境分减 0.5 倍小车位移平方和结束扣 1。实测 TanhNormal、5 组更新、初始比误差 2.38e-7。独立 8 步评估成功。未改训练循环。

## 12　首次准备独立窗口（使用闭环）

原图重选新窗口，未校准时按 NOOP 被正确拒绝。但在独立显示器上看不到桌面，普通用户如何在校准之前按菜单热键、启动、存档和暂停？见 139。需要在受保护的目标上允许显式单次按键。复用同一选择器、组合键白名单、控制连接和释放逻辑。给动作区增加准备选项，按键由用户当次输入，不从项目自动执行，也不把它当作校准过的动作。提供可选的独立显示器启动辅助，只负责隔离启动 FCEUX 和聚焦它自己的进程。模拟器与平台始终分两个终端启动。

改动为 adapters/fceux-x11.sh、Controls.tap、Actions 和 editor_api。60 项通过、9 跳过。使用新独立显示器及全新模拟器主目录，从 PRESS START 起，仅在窗口面板手动发送 period、comma、backslash、Return+backslash 以及 i、p 等快捷键。确认游戏开始、状态已载入和 2169 帧，校准后 UP_A 与 NOOP 分别到 2172、2175。原图再训练 8 步成功。见 140–146。

## 13　便携分享和小屏幕（交互）

导出实测得到完整工作流，但窗口字符串包括旧机器 XID、PID 和进程创建时间。选择空目标后“应用”不可用。1366×768 自动排版后节点太小，运行结果按钮也一起缩小。用户需要能保留配置解绑、打开详情不用缩放。复用现有下拉空选项和提交函数、RunResults 和工具栏，仅在有一个运行节点及结果时加快捷入口，不新增持久化格式。缩小屏幕时使左侧预览在右侧操作滚动时保持可见。见 147–149。

修改为 WindowEditor、BaseNode、RunResults 和 Toolbar。新增解绑回归用例先失败，改后与工具栏、结果区等 24 文件共 763 项通过。1366×768 复测，新导出与旧导出的窗口参数除 target 外逐项相同，已清空 target。重新选择、校准，8 步训练成功，顶部可直达详情。见 150–152。

## 14　交付前检查

需要让普通用户解压后使用随包前端，后续开发者可以直接重建。保持原 AGENTS.md、原始八张图及许可证。使用 Ruff 格式化本次改动的 Python，用 Prettier 仅整理新增前端文件，按原有工作流重建并验证。核查示例、私密文件排除、依赖、启动、GPU 条件和分离的用户工作区。

全量前端首次运行发现 graphSerialization.test.ts 三个回归，位置缺失的旧图也被拉长。用户希望追加的卷积不重叠，旧图布局不漂移。临时将默认层高从 40 调到 112 影响了所有未定位层。还原后摘要与基准完全一致，继续使用原生布局器，只给本次追加、尚未测量的层传入估计高度，返回时保留算出的坐标。保留原有回归断言。

原布局器 105 项通过。全量 Vitest 331 个文件、8441 项通过、2 项跳过，重新构建完成。CodefyUI 后端测试依赖 pytest-asyncio，按其 uv.lock 的 1.3.0 放在临时测试目录。认证、配置、项目目录及结果查询 36 项通过。原生集成 7 项通过。见 evidence/tests/。独立验收从本轮 2339 个程序、原始示例及文档文件复制的空目录启动。源码基线见 evidence/acceptance/source.sha256，不含说明文档和新导出案例。独立设置工作区、项目根、端口、无痕浏览器和模拟器主目录，复用通过检查的 Python 解释器。

## 15　第一次独立复验发现误报和使用障碍

06:28 在新目录、新浏览器和全新 FCEUX 中从空白建立 11 个节点，证据在 evidence/rehearsal。复位 2410。一次预览、CNN、替换 GRU、权重对照、两种 loss、跨回合同步、3 次更新及独立评估均实测。关闭浏览器、重启后端，32 步完全复现。Adam 18 个状态的步数从 6 到 8。此轮仍发现缺陷，不能作为最终一轮。

可视目标的风险。初始区域 (24,264,16,16) 在挡板上，32 步 NOOP 获得平均回报 2.72313。另存 Window_Paddle_Target，移至 (24,72,16,176)，只奖励区域亮度，保留结束扣分。K=8，每 12 步截断。测得静止 0，UP 8 帧后 0.04502。相同检查点评估 24 步为 0，第 9 次更新后全部按 B 也为 0，第 21 次更新后全部按 UP_A，两个回合均值 1.67123。只代表向目标区移动这个小任务，固定按键也可达成。图 66–77。保留中间的失败结果。

检查器误报。评估后点 FlowRLRun → 检视器 → 前向，curves 处提示「執行資料已過期」。见 78 和 browser.log。用户需要区分无曲线和历史记录失效。节点不提供该键导致请求 404。CodefyUI 的 output_value 对显式 None 已有 204 和本地化提示。在 summarize 给可选曲线、相机默认空值，其余照旧。这样所有无训练的模式与非视觉环境均能复用同一约定，无需额外接口。

用户在设备与输入页只看到形状和均值，首帧要另外找检查器（图 54）。要把实际送入模型的第一张图与统计量放在一起。已存在从第一批张量导出的 camera PNG 和 CodefyUI usePortMedia。按当前节点与端口取图显示，图片不存在时提示查看运行目录。避免再次抓取或在结果 JSON 重复传图。

本次重试前，原生预览及评估两项因缺 curves 键报错，设备页的界面测试找不到模型首帧。修改 codefy/nodes/flowrl_nodes.py 中的 summarize 和 RunResults 后原生 7 项通过，前端 332 个文件共 8442 通过、2 跳过，构建通过。启动修改后的服务器，使用原工作区中的 Window_Paddle_Target 和第 21 次更新的检查点。相同的 24 步评估平均回报仍为 1.67123。设备页直接看到第一帧，前向里 curves 返回 204 并显示「這次執行沒有值」。见 79–80 和开发运行 064110-8b838ef5。

## 16　复跑方法

要让后来者能独立核对搭建过程，最基本的证据是每步真实界面动作、可见断言和下载结果。把前面成功重试的 Playwright 操作整理在 tests/gui_external.py。只读可见控件、点选、键入以及拖动连线，保留人工读取帧号、明确窗口 PID 与独立重启的边界。没有增加项目格式、后台接口或调度器。使用同一组界面操作完成独立工作区和环境替换试验。

第一次脚本复跑到 Start。浏览器截图中节点已添加，测试仍查找「Start」。原因是左栏叫 Start，落到画布后 CodefyUI 显示「開始」。此处区分两种可见名称，只修正外部测试断言。保留 evidence/tests/walkthrough/build.log 和截图，再使用新目录。产品逻辑未改。

06:47–06:51 从全新空目录构建、重启恢复、切换相机三段全部跑完，证据保留在 evidence/transfer-check。初始 1328，实测 1170 次单帧，Adam 的 18 份状态从 6 步恢复到 8 步。MuJoCo 独立评估 8 步完成一个回合，平均回报 5.9957466。随后查阅实际帮助时发现下一项问题，需重新验证。

## 17　图像输入帮助与实际张量不一致

MuJoCo 副本中勾选 shared_visual 后悬停 image_key 的「?」，仍称「仅 Actor 使用 CNN」。设备页同一列显示 torch.uint8，未给出真正到达浮点卷积的范围（图 51、54）。研究人员需要知道哪些分支消费图像以及哪里做了归一化。现有预检和 encode 使用相同的 PyTorch 转换，窗口 float32 已在画面面板中除过一次，Gym uint8 在送入 CNN 前除以 255。把这两份逻辑收束为一处，首帧诊断也使用它。保留现有输入统计和消费端，补充编码器类型、范围及均值。复用结果网格与参数提示，让所有图像入口都能核查，无新节点、无每帧额外拷贝。

先复现两个缺编码器字段与转换入口的测试。修改 flowrl/models.py、flowrl/runner.py、FlowRLEnv 的参数帮助和 tests/test_external.py。CPU 61 项通过、2 项跳过、原生 7 项通过、相机示例通过。原用户图悬停帮助可见共享语义，真实相机张量 uint8 最大值 131 → float32 0.513726。同一项目在窗口预览中前后均值均为 0.0520992。见 evidence/transfer-check/55–57。本次变更后再从空白重做三个阶段。

## 18　交付图的名称与离线核验

在独立目录逐个用「檔案 → 匯入」打开六张图。Window_CNN_PPO 和最终图共用了导出时的图表名，导致同时打开时两个分页面同名。正常使用「另存新檔」改名后重新导出，保留改名前后两份图。逐键检查仅 name 改变，所有节点、参数和边一致。见 evidence/portability/10–11。交付图使用可区分的名称。

离线核验需要区分源程序、真实 GUI 导出及历史记录。tools/verify_evidence.py 仅用标准库读取这些文件，重算时间序、奖励和设备等不变量。为两份便携检查点、额外的静止奖励对照和 MLP 补充验证。使用显式的预期帧号追踪步进，避免静态检查器误报未定义的上一次帧号。对重命名的中间图，另核对界面再导出的原件。

## 19　最终独立复验和交付核查

06:54–06:58，端口 8817。使用干净程序副本、全新用户库、浏览器、模拟器主目录和项目。图从空白开始，窗口读档后为 1370。通过 [构建](evidence/acceptance/build.log)、[重启恢复](evidence/acceptance/restore.log)、[环境替换](evidence/acceptance/transfer.log) 共 13 次执行。复验期间未改源码。主训练逐帧确认 1170 次，各批有非零有限梯度。两次独立评估结果一致，恢复训练从 3 到 4。随后在副本中执行 6 次额外对照，另在端口 8818 的新项目运行 7 次导入与重开检查。详见 [验收报告](ACCEPTANCE_REPORT.md)。

`evidence/acceptance/source.sha256` 记录该轮 2182 个非 Markdown 文件。浏览器脚本摘要在同目录的 `driver.sha256`，两份权重在 `evidence/additional/models.sha256`。六个导出图都在窗口解绑后保存。导出检查未改动任一图。使用独立的只读 [证据页](evidence/index.html) 展示各次动作的时间、回报和主训练梯度。[离线测试](evidence/tests/offline-page.log) 覆盖 Chromium 1360、390、320 像素宽度。服务日志去掉 WebSocket 查询参数。原有 `AGENTS.md` 和八张内置图的摘要保持不变。

## 20　CUDA 在当前内核中不可用

用户记得装有 NVIDIA 显卡。要用现有 cu128 环境训练，最低要求是正在运行的内核向 PyTorch 提供可用设备。原先的 [cuInit 100](verification/cuda/before.txt) 只能证明进程拿不到设备。PCI 可见 10de:2782，用户库 580.173.02 已安装，只有 136、138 两套旧内核有模块。149 及下一启动项 163 缺少 nvidia、nvidia-uvm。

复用 Ubuntu DKMS、已装的内核头文件与驱动源。先核验官方包签名链、试编译和预演。用户在系统对话框认证后，仅补装同版 `nvidia-dkms-580-open`。未切换驱动分支、替换 Torch、删除内核或改 Secure Boot。两套内核均显示 installed。重启到 163 后 [显卡与 UVM](verification/cuda/after-reboot/system.txt)、[真实矩阵反传](verification/cuda/after-reboot/doctor.log)、[GPU 训练与随机状态恢复](verification/cuda/after-reboot/hardware-tests.log) 均通过。内核签名警告见 [启动日志](verification/cuda/after-reboot/kernel.log)。

## 21　空白图误选 CPU，运行错误被结果面板遮蔽

硬件修复后用旧包从 [空白图](verification/cuda/before-gui/02-blank.png) 建立 7 个节点、6 条边。设备页显示后端 CUDA，工具栏却跟随 CPU。点击预览被设备检查拦截，结果面板只显示 [数据过期](verification/cuda/before-gui/error-build.png)。对照 [后端异常](verification/cuda/before-gui/server-first.log)，同一执行编号的真实错误是设备不匹配。用户需要获得可用的初始设备，同时能保留自己的显式决定，并在失败时看到可操作的原因。

复用 CodefyUI 的设备列表、浏览器设置及节点执行错误。后端 `vendor/CodefyUI/backend/app/api/routes_system.py` 仅在 FlowRL 模式、所选设备可用时返回可选初始值。单卡的 `cuda:0` 映射到列表中的 `cuda`。前端 `src/api/rest.ts`、`hooks/useDeviceOptions.ts`、`store/uiStore.ts` 在尚未主动选择时应用它，保留用户设置与图级选择。`components/FlowRL/RunResults.tsx` 优先显示执行错误，避免查询失败运行的空输出。未改默认硬件排序及禁止静默回退的规则。

新增回归先得到 [1 项后端失败](verification/cuda/before-device-backend.log) 和 [2 项前端失败](verification/cuda/before-device-gui.log)。修复后原生 8 项、定向前端 14 项通过。前端 [完整测试](verification/cuda/frontend-tests.log) 8445 项通过、2 项跳过，[构建](verification/cuda/frontend-build.log) 含 483 项对比度检查。上游 [设备相关后端测试](verification/cuda/after-reboot/upstream.log) 169 项通过、7 项跳过。

重启后回到原项目。旧窗口已退出，旧 ID 的帧请求被拒绝。重新选窗校准，[同图预览](verification/cuda/retry-gui/06-retry-preview-设备与输入.png) 成功。手动选 CPU 看到 [真实报错](verification/cuda/retry-gui/08-error-shown.png)，改回后 [实际更新](verification/cuda/retry-gui/09-actual-update.png) 成功。反向检查时 `01_preview` 图固定使用 CUDA，在工具栏切回跟随 CPU 后 [预览成功](verification/cuda/retry-gui/14-confirmed-cpu.png)。原图文件未修改。随后在 8822 端口 [从空白完成首轮 GPU 验收](verification/cuda/gui/build.log)。

## 22　延长实验暴露卷积精度差异

从 GPU 第 3 次更新的检查点建立独立副本，用界面把奖励改成左下区域亮度。续训 18 批、432 次动作后，评估回报 0 → 1.696814。初始与末尾 4 步的可见挡板位置不同。同期辅助误差上升，8 个批次触发梯度裁剪。将学习率从 0.0003 改为 0.0001，其他图参数未变，末批 MSE 从 5.5864 降至 0.0150，独立评估回报相同。[两组日志](verification/cuda/target/metrics-check.log)

用户要逐步采样与按时间批量重放保持一致。原高学习率组的最大记忆差为 3.21×10⁻⁵，超过本项目小型回归使用的 10⁻⁵。真实逐步跨帧传递误差为 0。用 [同一首帧和同一检查点隔离比较](verification/cuda/target/precision.py)，等特征时 GRU 逐值一致，差异来自卷积。依据 [PyTorch 2.11 的算子精度接口](https://docs.pytorch.org/docs/2.11/notes/cuda.html)，单独切换卷积到 IEEE FP32，使末次检查点的重复帧记忆差从 3.50×10⁻⁵ 降至 3.58×10⁻⁷。[控制实验](verification/cuda/target/precision.log)

[先复现](verification/cuda/before-precision.log) 后修改 `flowrl/hardware.py` 和 `flowrl/runner.py`。仅在 CUDA 图像实验期间设置 cuDNN 卷积精度，将生效值写入设备结果。该开关在进程内共享，最后一个重叠运行退出时还原原值，异常退出同样还原。未改变 PPO、采样顺序或内存传递。`tests/test_external.py`、`tests/test_hardware.py` [17 项通过](verification/cuda/after-precision.log)。重开原副本，原学习率 0.0003 实跑同样的 432 步，最大记忆差降至 4.77×10⁻⁷，PPO 概率比误差不超过 9.54×10⁻⁷。[界面](verification/cuda/retry-precision/03-ieee-train-GRU%20序列.png) 与 [实测](verification/cuda/retry-precision/metrics-check.log) 均保留。高学习率的辅助损失仍然上升，单独记录为实验限制。

## 23　重新验收与可移植的 CUDA 示例

10:31–10:34 UTC，在全新程序目录、用户数据、项目库、FCEUX 用户目录和浏览器中以默认设备启动。端口 8825，起始帧 4522。没有导入首轮图、修改 JSON 或改变该程序副本。全部 [13 条运行记录](verification/cuda/acceptance/runs/) 都记录了 `cuda:0` 与 IEEE 卷积精度。主图 1,170 次逐帧反馈，3 次更新，独立评估 32 步。重启后端后重新授权并逐条核对。评估完全重现。18 份 Adam 状态从 6 步恢复到 8 步。另存图完成真实 MuJoCo 相机训练与评估。

再开端口 8826，在单独项目导入刚才的主图，另存下方目标区实验。采用低学习率 0.0001，保留 7 个动作。通过 GUI 执行 1 次预览、2 次 24 步评估、2 次 4 步定点截图、432 次训练决策和 1 次相对路径重放。第 4 步的亮度与训练前后画面一致。两张 `Window_CUDA_*` 示例图均在解绑后导出。`.pt` 文件逐字节复制自 GUI 训练输出。[原始截图与数据](verification/cuda/example/) 和 [摘要](verification/cuda/example/models.sha256) 已保存。

`tools/verify_evidence.py` 原先只核对 CPU 验收时的代码，修复设备选择后 [摘要失配](verification/cuda/before-evidence-check.log)。保留原摘要，改用最新独立验收源码核对交付文件，同时核对三轮实际结果、精度修复前后差异、GPU 续训和重放。离线证据页增加 GPU 步进、传输、两轮主训练梯度及目标区画面对照。运行测试结果见 [GPU 报告](verification/cuda/README.md)。

## 后续开发者接手

- 先按根目录 `AGENTS.md` 确认操作范围。先在独立项目或另存副本重现，记录界面截图及运行编号。不要在用户项目尝试破坏性操作。保持原始证据可读并为新一轮实验使用另一目录。
- `adapters/` 负责窗口、时钟和按键。`codefy/editor_api.py` 负责编辑器的本机操作。`codefy/nodes/flowrl_nodes.py` 负责可视接口与汇总。`flowrl/` 负责奖励、采样、模型和优化。把游戏语义留在图的参数或脚本中。前端扩展位于 `vendor/CodefyUI/frontend/src/components/FlowRL/`。
- Python 沿用四空格和 snake_case，测试写入 `tests/test_*.py`。前端使用现有 TypeScript、PascalCase 组件名、Prettier 和同目录 `*.test.tsx`。先写能失败的最小回归，运行 `bash verify.sh`。更改界面时按 [构建说明](README.md) 重建前端并通过 GUI 重做原操作。没有为本次变更另设覆盖率门槛。
- 此工作副本没有 Git 历史可供归纳。建议用简短动词说明受影响的操作，提交说明写清复现方式、关联问题、修复位置、设备和测试结果。界面变动附修复前后截图。提交前检查密钥、ROM 和会话信息。
