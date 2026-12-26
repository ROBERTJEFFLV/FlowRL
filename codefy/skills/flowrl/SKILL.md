---
name: flowrl
description: 在 CodefyUI 上调整 FlowRL 图，绑定 MuJoCo 或 Isaac 观测，制作 PPO 实验，检查自定义奖励与损失的局部改动。
---

# 改动最小的 FlowRL 实验

1. 先取当前图、目标节点的定义和最近一次运行错误。只读相关节点、两端端口和直接相连的子图。不要发送原始轨迹、检查点或凭据。
2. 区分任务与观测键（FlowRLEnv）、参考输入（FlowRLTarget）、奖励与辅助预测（FlowRLTracking）、模型与更新（FlowRLPPO）、运行模式和恢复（FlowRLRun）。图设置控制 device、seed。单纯添加目标不会改变奖励。
3. 展示本次拟改的节点 ID、旧值、新值和生效时间。优先修改节点参数。模型结构交给 SequentialModel，单步奖励和学习期附加标量交给两个独立 PythonScript。以 03_custom 的原生接口为准。PythonScript 在宿主权限下运行，应当先审阅代码。Isaac 用 07_isaac_custom 示范跨进程重建，只支持原生 SequentialModel 和无输入、无副作用的 PythonScript 函数工厂。图像看 08_camera_gru。
4. 在已有图副本上修改，保留布局、其他参数和未连接的分支。命令行可在包根用 `.venv/bin/python tools/graph_patch.py 图路径 --set ppo steps 64 --validate` 查看顶层参数差异。确认修改符合委托范围后用同一条命令加 `--expect 当前摘要 --apply`。摘要变化时重新读取。撤销使用脚本输出的参数，去掉 --set。单次引用子图中 Linear 宽度可按 AGENTS.md 原子修改。代码及其他子图操作请使用编辑器的变更预览、另存副本与撤销。
5. 在 CodefyUI 验证图，或运行 `bash tools/start_codefy.sh --validate 图路径`。验证不创建模拟器。先在副本上选 preview，核对控制周期、输入字段、实际动作、奖励和终止值。再用少量步数和一次更新验证 loss、grad_norm、ratio_error 与检查点；恢复原运行预算。优先报告第一条失败及关联端口，不扩大修复范围。
6. 不把未来观测交给 Actor。外部实时输入按控制步读取一次，学习阶段只从 batch 读。记录奖励不要求梯度；附加损失必须经过当前模型到可训练参数的路径。不要在外层 DAG 画时间回边。不要把仿真接口改成实体设备控制。
