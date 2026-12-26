# 用画布把模拟器接到损失

先导入 [ActorLab.json](ActorLab.json)，或按下表从空白图连接。这三个例子均由编辑器导出，默认只训练一批。首次运行先把 FlowRLRun 的 mode 改为 preview，确认观测、动作和设备，再选 train。运行前请确认图和本地脚本可信。

## 用摆杆的代价直接训练采样策略

外层用 Actor 采样，提供初态。内层在每一步用同一组 Actor 参数生成动作，经过可求导的 TorchRL 摆杆方程，计算三步平均代价。反向传播从代价经过物理方程和动作回到 Actor。下一批采样将使用更新后的参数。

```mermaid
flowchart TD
    A["采样 Actor 权重"] --> B["采样动作"]
    B --> C["环境批中的初始状态"]
    C --> D["循环当前状态"]
    A --> E["RLCall 共享参数"]
    D --> E
    E --> F["RLAction 确定性动作"]
    F --> G["RLPendulum"]
    D --> G
    G -->|下一步| D
    G --> H["三步平均代价"]
    H --> I["更新采样 Actor"]
```

图中的回边表示下一步，由 RLLoop 管理。画布内把 next_state 接入 RLLoop，再从 RLLoopFields 读 state。无需连接即时回边。

**复测参考**　CPU 上从空白画布搭建、保存、重开后核对了 13 个节点、18 条边、48 次调用、60 次输入读取和 110 个输出。首个小批使用同一初始权重和固定采样，完整反传、截断到一步、恢复完整反传时，损失均为 1.636431，裁剪前梯度范数分别为 0.169910、0.002679、0.169910。对照时没有修改权重。不同设备和种子可能改变绝对值。

| 节点 | 设置与接线 |
|---|---|
| FlowRLEnv | Start 触发，backend 选 gym，env_id 为 TorchRL-Pendulum-v0，num_envs=8，workers=serial，obs_key=observation，图像键留空。env 接 FlowRLRun.env |
| Collector | RLLayer 选 actor，接 RLInput.vector，输出接 RLSample.actor |
| RLSample | steps=4，updates=1。batch 接 FlowRLRun.rollout |
| Controller | 新增 RLCall，改名为 Controller。model 接 Collector.model，x 接 RLLoopFields.state。out 接 RLAction.x |
| RLAction | deterministic 开启。action 分别接 RLPendulum.action 与 RLLoop.action |
| RLPendulum | state 接 RLLoopFields.state。next_state 接 RLLoop.next_state，reward 接 RLMath.a，运算选 negative，结果接 RLLoop.cost |
| RLLoop | initial 接 RLInput.vector，horizon=3，bptt=0。loss 接 RLOptimize.loss |
| RLOptimize | parameters 只接 Collector.model，minibatch_envs=4，repeats=1。step 接 FlowRLRun.optimize |
| FlowRLRun | audit=full，trace_graph 开启，eval_steps=0 |

外层一次拿到 8 个环境各 4 个时刻的状态，按环境拆成两批。每次更新以 4×4 个状态并行推演，每个初态各走 3 步。状态末维为角度（弧度）和角速度，动作为单列力矩，物理限幅 ±2，步长 0.05 秒。饱和可能使力矩梯度为零。内层推演不增加真实环境步数。

**验收**　两次更新均应看到非零动作梯度和 Collector 参数增量。Controller 调用已有模型，不拥有第二份权重。保留 initial.pt 与 batch.pt，在原图选择固定批和仅反向，改 bptt=1，再恢复 0。比较首个小批的损失和裁剪前梯度范数。损失应相同，跨步路径切断后梯度通常改变，恢复后应与原值一致。仅反向时参数不会更新，后续小批不可直接与在线更新后的权重比较。详见[固定批复查](visual-audit.md)。

一次 CPU 实测中，首个小批的损失保持 1.636431。bptt 从 0 改成 1 再恢复 0 时，参数梯度范数依次为 0.169910、0.002679、0.169910。对比训练前后的检查点，唯一的 Actor 模型参数改变量范数为 0.003416。不同设备和随机种子可能改变这些数值。

外层采样带有随机性，内层用有界的确定性动作。损失直接训练决定动作的均值分支，不为探索尺度提供训练信号。此处验证参数和梯度路径。判断策略效果时请另行评估多个回合。

**对照实验**　[PendulumLab.json](PendulumLab.json) 让采样策略和控制器各自拥有权重。它用独立的 RLLayer（linear，width=1）取代 RLCall 和 RLAction，把输出直接接到两个 action 输入，优化器只接 Controller.model。此时应看到 Controller 参数更新，Collector 增量为零。

## 替换方程与输入

[LoopLab.json](LoopLab.json) 用 CartPole-v1 提供四维初态。Controller 输出四维增量，RLMath.add 做状态相加，RLMath.square 对新状态逐元素求平方。此例专门测试数据流和求导，未建模真实 CartPole 动力学。窗口、MuJoCo 或外部设备可提供观测，梯度仅沿画布上可微的张量运算传播，不穿过截图、网络或外部进程。

设外层批形状为 B×T，内层步数为 H。RLLoopFields 只在循环体内读取。连接规则如下。

- **状态和记忆**　initial 必接。next_state 成为下一步的 state，保持浮点类型、设备和形状。需要记忆时成对接 initial_memory 与 next_memory，用 memory 取当前值。一个步内的分支共用一次计算结果。请勿从输出直接拉线回输入造成瞬时环。
- **输入**　常量条件接 context。逐步输入接 controls，形状为 B×T×H×特征，control 只取当前步切片。index 从 0 开始，形状 B×T×1。循环体不直接读取外部批。可用 RLFunction 先加工目标、传感器或轨迹。用于决策的条件不能包含未来观测。
- **计算**　循环体支持 RLLayer、RLCall、RLAction、RLPendulum、RLMath、RLJoin、RLCrop、RLFunction、RLDetach。自定义 Torch 方程保持纯函数，避免原地改动、转 NumPy 或提取 Python 数值。要固定预测模型并保留对动作的导数，可冻结模型权重。RLDetach 会切断该输入的梯度。
- **掩码**　valid、reset 接循环体生成的同设备布尔列 B×T×1。valid 为假时保留原状态和记忆，动作及代价记零，不计入均值，也不复位。张量仍会执行计算，请确保无效行上的方程也安全。有效步先记下结果，再按 reset 为下一步恢复初态和初始记忆。全部代价无效时拒绝求均值。
- **输出**　states 为每步更新后、复位前的状态，形状 B×T×H×特征。final 和可选 memory 取最后一步的值。接 action 可得到 actions。接 cost 时先对特征求均值，得到 B×T×H×1 的 costs，再对有效步求均值得 loss。也可从 final 或 states 自行设计标量损失。
- **反传**　bptt=0 保留全部跨步依赖，正数 K 表示每 K 步切断传递的状态和记忆。context 和 controls 的直接分支仍可求导。计算量及保留的输出随 H 增长。请先用短序列验证，再增加并行数和步数。

## 复现验收

在仓库根目录，使用已安装项目依赖的 Python。按[独立测试服务](visual-audit.md#复测)启动空白工作区并安装 Playwright 和 Chromium 后运行浏览器测试。它从新项目搭图、保存、重开，核对实际调用与每个输入来源，再执行上述固定批对照。

```bash
python -m pytest -q tests/test_loops.py
python tests/gui_dynamics.py --port 8150 --pendulum --shared
python tests/gui_dynamics.py --port 8150
python tests/gui_dynamics.py --port 8150 --pendulum
```

解析对照使用零初态和两次增量 1、2。末态平方为 9，完整反传得到 [6, 6]，应与中心差分一致。bptt=1 时前向不变，截断后得到 [0, 6]。浏览器逐端口核验要求完整记录的单批在线训练。旧档、记录截断、回放后再打乱分批等情形无法用该脚本完整核验。
