# FlowRL P0–P4 验收表

2026-12-26，Ubuntu 22.04.5 x86_64，Chromium，新数据目录和空项目。先通过界面探索，在阻塞处诊断并改源码，再用 Playwright 的实际鼠标、键盘操作复跑。项目来自界面导出。计算对照与性能工具只读取已有产物或另开隔离实验。[空白起点](base/02-blank.png) · [搭建教程](../../examples/p0p4/README.md) · [修复记录](../../DEVELOPMENT_LOG.md) · [项目](../../examples/p0p4/)

**结论**　P0–P4 的代表性搭建、训练、重开与数值反例均有实跑结果。发布版使用 `index-B69o34JR.js`，采用 `_Release` 后缀的外部窗口和相机项目。性能、通用性和策略质量分别验收。历史 Breakout、旧 CUDA 发布和 Isaac CPU 记录不计入本轮。

| 范围 | 状态 | 本次实测与证据 |
|---|---|---|
| P0 目标与分支 | 通过 | [空图](ui/P0-blank.png)上搭建 11 节点。CartPole 同批损失 1.70923758。截断 Shared → Critic 后，value 到 Shared 由 0.483629 变为无路径，Critic 仍为 1.304459，policy 到 Shared 仍为 0.058989。[逐参数复核](numeric.json)含 0、0.5、1 倍与冻结。 |
| P0 移除目标 | 通过 | [权重为零](ui/P0-zero.txt)与[断开价值项](ui/P0-omitted.txt)均为 −0.00692138，Critic 原始梯度分别为零与 None。另一个[新项目](final/P0-blank.png)移除 PPO，仅用特征平方均值，损失 0.0475293。[截断最后路径报错](final/loss-blocked.png)，[接回恢复](final/custom-reconnected.txt)。 |
| P1 视觉与分支 | 通过所测结构 | [双路相机](vision/README.md)在两张编辑器 CNN 上分别计算左右裁剪，融合向量和辅助损失。交换、扰动、共享、独立复制与两层嵌套已测。独立梯度最大误差 1.34×10⁻⁷。新副本只更新 A，B 权重不变。该网络无 BatchNorm 运行缓冲。 |
| P2 显式记忆 | 通过所测结构 | [七张图](memory/README.md)包含 GRU、LSTM、并联、双层门子图及两步求导。等价公式权重与梯度差 ≤2.98×10⁻⁸，单改 iz → ir 后动作最大差 0.0341554。两步损失 9，截断使梯度从 [6,6] 到 [0,6]。[重启与跨项目导入](memory/restart/)。错时重置和填充由数值测试覆盖。 |
| P3 调度与恢复 | 通过 | [世界模型](runs/P3-train/metrics.jsonl)实采 8 步，模型 5 次后 Actor 1 次，动作梯度 0.0672653。另组权重改变量为零。改 [2 比 1](runs/P3-two/metrics.jsonl) 使用同批、零新环境步。[恢复](runs/P3-resume/)与前次终点对齐，6 次更新与独立计算一致。 |
| P4 展开 PPO | 通过短链路 | [空图](ui/P4_PPO-blank.png)搭建 21 节点。在同批 MuJoCo 上改 clip 0.2 → 0.0001，第二步总损失 1.61012053 → 1.61100399。连续动作含缩放 tanh 的概率修正，离散版见外部 FC。 |
| P4 SAC | 通过短链路 | [最终 UI 操作](base/release-ui.log)从空图搭建 36 节点 59 边。回放 16 抽 8，双 Q、重参数动作、α=0.2。软更新 τ 从 0.005 改为 0.1，首目标参数改变量范数约 0.0000123 → 0.000245。无 GAE 或 PPO。重开续训回放达 32 条。 |
| P4 世界模型 | 通过短链路 | [另起空图](ui/P4_World-blank.png)。同一批真实轨迹单步 MSE 0.876339，三步 MSE 1.103055，有效样本各 8、3，不跨回合。独立真实环境[评估 16 步](runs/P4_World-eval/report.json)，完成 2 局，平均回报 6。该预测误差来自训练批。 |
| 外部 FC 与相机替换 | 通过短链路 | [发布版独立回访](fc/release/README.md)，29 节点 42 边。独立 FCEUX 2.5.0 + 本机 MIT Pong，以画面和授权按键交互。校准后每决策连续验证 30 帧。采样 8 步，两次 Adam 的损失为 0.04836364、0.04356201。解绑、重开、再授权、评估。另存为 MuJoCo 相机，改观测、分布和奖励，共用执行器。 |
| UI 与故障 | 分项通过 | [小地图 36 组](viewport/README.md)、[发布版右栏展开](fc/release/01-lower-right.png)、[同样本试算](reward/README.md)、[停止、浏览器断线、改 GRU 宽度与恢复](fc/README.md)。停止和断线实测位于发布前回访。无需请求即可试算权重，训练修改需回填。自动化可达性不等于人类可用性。 |
| 独立策略质量 | 未见改善 | [两个留出开局](bench/README.md)的视觉代理回报在训练前后均为 −0.989846、−0.815351，动作从固定 UP 变为固定 UP_A。此对照针对 FC_Seeded。发布版短评估未完成回合，平均回报、胜率均缺失。 |
| 并行、加速 | 隔离实测通过，产品多窗口未启用 | [三轮中位数](bench/README.md)中单窗手动加速约提升 21%，四个独立显示实例约 7.735 决策/秒。GUI 原有单目标控制租约保留。 |
| CUDA 与 MuJoCo | 通过 | [版本](base/doctor.log)为 Python 3.12.11、torch 2.11.0+cu128、torchvision 0.26.0+cu128、TorchRL 0.14.1、TensorDict 0.14.3、NumPy 2.3.1。RTX 4070 Ti 上观测、参数、损失、梯度实测 cuda:0。[物理](base/cuda.log)在 CPU，另测 [EGL 相机](base/camera.log)。 |
| 系统与 Isaac | 22.04.5 实测，其他未实测 | Ubuntu 20.04、24.04 仅检查安装依赖和本地 wheel 标签。两者未启动实测。[Isaac Lab / Newton](base/isaac.log)缺独立解释器，物理设备未验证，显式图不支持该跨进程接口。20.04 的 Isaac 二进制限制见 [ISAAC.md](../../ISAAC.md)。 |

## 后端核对

- [14 组结构检查](consistency.json)逐一对照导出文件、执行计划和实际算子记录，覆盖 388 条 RL 内部端口连线、环境步数、优化顺序与版本。嵌套门公式另由[状态对齐](memory/comparison.json)核查。执行计划保留展开实例，轨迹保存每阶段首个张量摘要及调用计数。原生网络和脚本的内部操作不逐条展开。
- [独立 FP32 对照](base/numeric.log)使用实采批次、初始权重、Adam 状态和 RNG，绝对容差 10⁻⁵。展开 PPO、SAC、世界模型的损失、参数原始梯度、裁剪后梯度和参数变化最大绝对误差依次为 1.94×10⁻⁷、2.38×10⁻⁷、7.45×10⁻⁹。[FC 单线测试](fc/release/comparison.json)只切 Memory → ValueHead。价值项到视觉与记忆从 0.0201734、0.0915643 变为无路径，价值头仍为 0.2273134。连回后相同批次最大张量差 1.49×10⁻⁸。
- [基础验证](base/cpu.log)共 91 项通过，Isaac 集成 1 项跳过，另有 22 个子测试和 9 个 CodefyUI 集成测试通过。含原有 PPO 对照、诊断开关逐位一致与 Adam 动量反例。前端[最终相关套件](reward/reward-green.log)160 项通过，[构建](reward/rbuild.log)通过。不同轮次测试有重合，未累计计数。[36 张导出图结构检查](base/graphs.log)和[无头运行抽查](base/headless.log)独立于 UI 验收。
- 吞吐分母分别计算。FC_Seeded 含启动按钮到恢复可用为 1.818 决策/秒，纯同步步平均 500.311 ms。历史值 498.172 ms，未见默认单窗提速。单窗手动加速和多实例只计采样。固定总量 128 步时四进程 MuJoCo 为 3027，四环境串行为 2084 决策/秒。下一瓶颈是模拟器同步等待及实例启动。详见[原始口径与配对数据](bench/README.md)。

## 复现与边界

从项目根执行如下命令。UI 另按[空图步骤](../../examples/p0p4/README.md)或使用全新项目目录运行 `python tests/gui_algorithms.py P4_SAC --port 8146 --out runs/recheck-sac`。该命令需要支持 Playwright 的独立 Python、已安装 Chromium 和另行在 8146 启动的服务。

```bash
bash flowrl.sh doctor
MUJOCO_GL=egl bash verify.sh
bash verify.sh --cuda
MUJOCO_GL=egl bash verify.sh --camera
bash start.sh --validate examples/p0p4/*.json
.venv/bin/python tests/check_execution.py
.venv/bin/python tests/check_canvas.py
.venv/bin/python tests/check_vision.py
.venv/bin/python tests/check_memory_runs.py evidence/p0p4/memory/final
.venv/bin/python tests/bench_gradient.py
```

保持原有图格式和旧的 FlowRLPPO。新增计算引用沿用 CodefyUI 展开图、模型编辑器、优化器和运行结果，复用 Sampler、TorchRL 损失、分布、回放与 PyTorch 求导。旧项目建议另存后逐段迁移。回退时停新服务，打开原工作副本和旧项目。旧版本不识别新节点。包内不含 ROM、私人存档、授权、运行环境和早期的大体积验收附件。实测路径和时间仅用于关联记录。

仍需手工校准窗口、确认视觉测量语义和检查脚本。基础记忆卡片通过属性设置，双击门公式需显式子图。未实现所有任意内部节点逐时间步追踪、通用跳转或生产多窗口调度。没有真人用户研究、任意自定义 backward 副作用保证或长期收敛结论。限制详见[已知问题](../../KNOWN_ISSUES.md)。
