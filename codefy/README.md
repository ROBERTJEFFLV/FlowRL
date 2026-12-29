# 在 CodefyUI 搭建实验

本目录是 CodefyUI 的本地扩展。已有的节点编辑器负责连线、子图、模型层、脚本、任务和图表。FlowRL 的基础节点在本地使用同一个 TorchRL 训练入口。外部窗口模式下请保持浏览器打开，控制连接中断会停止发送动作。详见[从空白画布开始](../examples/README.md)。

## 先审阅

导入 [ActorLab](../docs/ActorLab.json) 查看网络总览，点击模块检查来源、去向和真实端口。浏览层级不改执行图。空图可直接添加节点。完整接线用 JSON 导出，当前层示意图用 SVG 或 PNG。检查 [共享与撤销](../docs/mcp.md#分享当前画布与审阅提案) 时，只有本人点击「确认应用」才提交。离线图看不到未保存的修改。外部演示节点的独立入口是 [ILRecipe → InstinctRun](../docs/instinct-plans.md)。

## 第一次运行

在解压后的项目根目录完成 `bash install.sh` 后，执行 `bash start.sh`。浏览器打开 <http://127.0.0.1:8000/>。端口被占用时可改用 `PORT=8112 bash start.sh`，浏览器地址也要改成 8112。仅在受信任的本机使用，只运行已审阅的节点、图和 Python 代码。

1. 左侧点文件夹图标 **Graphs**，打开 **01_preview**，点击上方 **Run**。下方 **Execution Log** 会显示实际样本和实验目录。此时只推进一个控制步，参数不更新。
2. 点开 **FlowRLTarget**，把 `source` 设为 `csv`。留空使用随包文件，也能上传自己的 CSV。选择 **FlowRLTracking**，设 `reward_mode=add`、`weight=0.25`、`scale=0.25`、`index=0`。确认这个下标在自己的任务里确实对应目标量。
3. 点击 **FlowRLRun**，改 `mode=train`，点击 **Run**。在结果里找 `loss`、`grad_norm`、`ratio_error` 和 `checkpoint`。首批更新前的 `ratio_error` 应接近零。短实验用于检查链路，不能证明策略已经学会任务。
4. 复制上一步的 `checkpoint` 路径至同一图的 **FlowRLRun**。用 `mode=eval` 评估，或用 `train` 从新回合继续。也可以将上游训练节点的 `checkpoint` 输出连至另一运行节点的 `load_from`。两者需使用一致的网络和输入约定。要重新训练，请清空路径并关闭原生的跨运行保留权重选项。
5. 用编辑器的保存按钮另存实验。首次启动会把样例写入 `.codefyui/graphs/`，再次启动保留同名工作副本。模板原件在 `codefy/graphs/`。不要把两份文件混为一份。用其他目录做独立工作区时设置 `FLOWRL_CODEFY_DATA` 为绝对路径。

| 图 | 可以直接操作的部分 |
| --- | --- |
| 01_preview | MuJoCo 倒立摆单步。先核对动作、下一观测、奖励和控制周期 |
| 02_mujoco | 双击 Actor · Critic，再点内部 SequentialModel 的 `Edit architecture` 修改层和连线。使用 CSV 目标与跟踪惩罚 |
| 03_custom | 双击 Reward · Loss，选 PythonScript 编辑上方的奖励函数或下方的额外损失 |
| 04_gru | 64 步连续窗口中的 GRU 反传。环境奖励保持原值，独立的预测损失会更新参数 |
| 05_isaac | 单独启动已配置的 Isaac Lab 解释器，先预览 Cartpole 的 4 个并行环境 |
| 06_discrete | 两个并行 CartPole-v1 环境和分类分布，Actor 只读原观测 |
| 07_isaac_custom | 4 个 Isaac Lab 环境共享可编辑模型。两个脚本分别调整单步奖励和附加 Loss |
| 08_camera_gru | 真实 MuJoCo 相机送入可编辑 CNN。GRU 读取图像特征、小车位置、速度和目标。Critic 单独读取完整状态和目标 |

## 每条线如何生效

- **FlowRLReward → reward_fn** 把环境基础奖励、选定观测列的运算、终止标记和可选 formula 的输出按权重相加。公式函数使用下方的奖励上下文，返回同设备的浮点列。结束项只看 terminated。各项在样本页和外部窗口的逐步记录中展开。
- **FlowRLAuxLoss → auxiliary** 用同一 CNN 计算当前与复位前的下一特征，预测头读取当前特征加动作，criterion 接回归 Loss。目标可截断梯度。learn_encoder 只控制辅助损失影响编码器的路径。使用此节点时请保持 FlowRLTracking 的 aux_weight 为 0。
- **FlowRLEnv → env** 传递环境配置。向量字段用 `obs_key`，Critic 可独立选 `critic_key`。图像用 `image_key`，要求环境确实返回该字段。嵌套键用斜线分隔。自动读取不到控制周期时按秒填写 `dt`。配置不会产生新传感器。
- **FlowRLTarget → reference** 在决策点固定标量目标。启用 `include_target` 会在 Actor 和 Critic 的向量输入末尾各加一列。实时目标选 `udp`，只支持单环境，启动发送器的方法见 [外部输入](../SIGNALS.md)。
- **FlowRLTracking → tracking** 令 `e=(next_observation[index]-target)/scale`。选择 `add` 时最终奖励为 `env_reward - weight*e²`，选择 `replace` 时仅用负惩罚，选择 `metric` 时保留原奖励。`aux_weight` 控制独立的辅助预测损失。它通过当前策略的预测路径反传，不对仿真器求导。
- **FlowRLPPO → ppo** 指定每批每环境的步数 `steps`、收集轮数 `updates` 和每批优化遍数 `epochs`。高级选项里可设折扣、GAE、熵项、价值项、梯度裁剪和网络冻结。GRU 跨步反传在采样窗口内进行，结束的回合重置记忆。
- **FlowRLRun** 构建一次实际对象并执行本地循环。CUDA 包的图设备需与启动时的 FLOWRL_DEVICE 一致。无头运行时以该变量选设备，缺省为 cuda:0。图设置决定种子。Stop 请求在循环检查点生效，等待实时输入时可能需要等到超时。预览和失败的首轮不会生成可恢复的新权重。成功完成一轮更新后才有 `latest.pt`。

### 模型和脚本端口

窗口适配器使用一条外部输入流，强制共享视觉编码器。Gym 图像任务可勾选 shared_visual。此时 Actor 和 Critic 共享 CNN 和可选 GRU，仅在接入显式目标且启用 include_target 时拼入该目标。环境向量留给奖励与指标。没有共享时，图像进入 Actor，Critic 可读取独立向量。模型输入页区分原始图像与 CNN 浮点输入。窗口图像已在面板中归一化，进入 CNN 时保持原范围。

`actor`、`critic` 可以留空，此时自动建立网络。外接网络时，两者都接收展平后的二维张量。连续动作有 A 个分量时，Actor 输出前 A 列均值和后 A 列未变换尺度，TorchRL 路径处理尺度与动作边界。离散任务直接返回每个动作的 logits。Critic 输出一列价值。

02 与 03 为倒立摆固定了 5 维输入，即四个观测分量加目标。其他环境先断开模型做预览，查看 `actor_inputs`、`critic_inputs`、`raw_actor_outputs`。额外启用图像时，内置 CNN 在 Actor 侧拼入 32 个特征。接入外部 encoder 时，输入是 [N,C,H,W]，uint8 自动除以 255，输出必须是 [N,F]，使用第一帧推断 F。启用 GRU 后，外接 Actor 头的输入宽度改为 `hidden`。更换任务或输入后如遇矩阵维度不符，修改第一层和最后一层，再重新训练。

03 中的两个 PythonScript 均在搭图时返回一个函数。函数体在不同时间调用。

| 端口 | 输入 | 函数返回值 |
| --- | --- | --- |
| reward_fn | `ctx` 有 observation、action、next_observation、target、env_reward、tracking、reward | 同设备的 `[B,1]`，替换本步最终奖励。需要保留原奖励时从 `ctx['reward']` 开始计算 |
| loss_fn | `ctx` 有 batch、terms、actor、critic、policy、loss | 与当前可训练参数相连的可微标量，加入总损失。直接返回采集时的数值会报错 |

03 的损失示例直接重算向量 MLP 的均值。切换到图像或 GRU 时，应使用完整策略分支及批次内的记忆和重置标记。PythonScript 受 CodefyUI 导入规则限制，可用 torch、numpy 等。需加载其他库时，在受信任的本机自定义节点中实现。脚本和节点拥有宿主进程权限。

## 无浏览器复现

在项目根目录运行以下命令。

```bash
bash start.sh --validate codefy/graphs/*.json
bash start.sh --run codefy/graphs/03_custom.json
bash start.sh --test
bash start.sh --run vendor/CodefyUI/examples/RNN/Conv1d-Sequence-Classifier/graph.json
```

校验只检查图结构、端口和脚本规则。运行才会读取输入、创建环境和验证张量形状。要跑自己保存的版本，将路径换成 `.codefyui/graphs/文件名.json`。成功的无界面实验在运行目录旁存原生 `graph.json`，使用上游机制清除 SECRET 参数。图中脚本、自填字符串和本地路径仍会保存，请勿在其中写密钥。浏览器运行由原生 RunStore 保存图快照。复现时仍需要相应版本和可读的外部文件。

### 独立的 Isaac Lab 环境

按 [Isaac Lab 说明](../ISAAC.md) 配好解释器。下例使用 Newton 安装包内的本地 Cartpole 资产，无地面，适于检查 Newton 设备和部分重置。将第一行改成实际路径。

```bash
export FLOWRL_ISAAC_PYTHON="$PWD/.isaac-cuda-venv/bin/python"
export FLOWRL_ISAAC_DEVICE=cuda:0
export FLOWRL_ISAAC_LOCAL_CARTPOLE=1
bash start.sh --run codefy/graphs/05_isaac.json
bash start.sh
```

如需使用原任务资产，先 `unset FLOWRL_ISAAC_LOCAL_CARTPOLE` 并确保资产可访问。初次编译物理内核可能较慢。07 只接收原生 SequentialModel 的网络定义、权重及无输入 PythonScript 的函数工厂参数。参见 [进程边界](../ISAAC.md)。单步测试通过后再将 05 的 `mode` 改为 `train`。编辑器和模拟器使用不同 Python 进程。配置、进度和结果通过运行时临时文件交换，真实仿真句柄和梯度留在训练进程。

## 上游复用与边界

| 已核查的 CodefyUI 3.5.0 入口 | 复用方法 |
| --- | --- |
| `backend/app/core/node_registry.py`、`graph_engine.py` | 自定义节点目录和原生 DAG。配置端口使用 ANY 并在接收端校验类别，误接可能在执行时才报错 |
| `backend/app/nodes/utility/sequential_node.py`、`graph_model.py` | 复用可编辑的层图和持久模块。FlowRL 接口目前把多源特征合并后交给单入单出的头部网络 |
| `backend/app/nodes/utility/python_script_node.py` | 复用脚本编辑器、导入限制、代码校验与回调。没有额外脚本执行器 |
| `backend/app/nodes/rl/rl_training_loop_node.py` | 保留只接受离散动作且把观测展平移到 CPU 的旧节点。FlowRLRun 使用 TorchRL 的策略分布与 PPO |
| `backend/run_graph.py`、`app/core/graph_storage.py` | 此版原 CLI 未转交子图定义。`codefy/runner.py` 调用同一加载器、校验器与执行器，并传入 subgraphs |
| `app/core/run_service.py`、`loop_control.py` | 沿用 CodefyUI 任务状态、停止信号和指标接口。训练结果用摘要及路径回传，图表至多显示 250 个更新点 |
| `app/core/skills/registry.py` | 注册本地 [flowrl 指引](skills/flowrl/SKILL.md)。如需自动改顶层标量或单次引用子图中 Linear 层宽度、预览和撤销，见 [Agent 说明](../AGENTS.md) |

手工运行不需要模型服务或 API 密钥。对话式 Copilot 取决于个人配置，本包没有内置在线服务。无界面测试覆盖注册、子图、单步、脚本梯度、检查点评估、序列与离散动作、共享参数去重、误接拒绝、取消及跨解释器传输。Isaac 真实仿真需另行运行 05 和 07，普通测试不会自动启动它。
