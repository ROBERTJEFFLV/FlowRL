# 从空画布搭建 FlowRL 算法

## 第一次运行

解压到新目录，在 `FlowRL-cu128/` 中执行。已有本仓库 CUDA 虚拟环境可以跳过安装。新安装的系统依赖见[根目录说明](../../README.md)。

```bash
bash install.sh
bash flowrl.sh doctor
MUJOCO_GL=egl PORT=8112 bash start.sh
```

打开 [本机画布](http://127.0.0.1:8112/)，在工具栏选 NVIDIA CUDA。建议用「新增專案… → 空白圖」，在「設定」填随机种子 7。以下名称都能在「節點」中搜索。每次连接请从输出圆点拖到输入圆点。右侧栏占用空间时，点「自動排版」再点 Fit View。

## 十一张卡片完成第一次更新

1. 拖入 Start、FlowRLEnv、FlowRLRun、RLInput。选环境 `CartPole-v1`。开始的 trigger 接环境入口，环境的 env 接运行节点 env。RLInput 读取当前环境数据。
2. 添加三次 RLLayer，右键重命名为 Shared、Actor、Critic。kind 依次选 dense、actor、critic，Shared 宽度 16。将 vector 接 Shared.x，再将 Shared.out 同时接两个头的 x。两个头的输出数由动作空间和价值标量确定。
3. 拖入 RLSample，将两个头分别接 actor 和 critic。设 steps 为 8，updates 为 1。batch 同时接 FlowRLRun.rollout 和 RLClip.batch。
4. 添加 RLSum。将 RLClip 的 policy、value、entropy 分别接 a、b、c，权重为 1、0.5、0.01。三项已经按最小化目标定义。RLSum.out 接 RLOptimize.loss，再把 step 接 FlowRLRun.optimize。此时无需再放旧的 FlowRLPPO。
5. FlowRLRun 选择 preview 并执行，在「运行结果与梯度」查看实际样本。切换 train，设 eval_steps 为 0，执行后检查「执行图」和各损失到各模块的梯度。保存。要单独评估，选 eval，填本次结果目录下的 `latest.pt`，设 eval_steps 为 16。

**只改一条梯度路径**　基线训练时打开 trace_graph。右键 Shared 到 Critic 的线，选「截斷梯度 · RLDetach」。在运行节点高级选项把 fixed_batch 设为刚才结果的 `batch.pt`，同目录保留 `initial.pt`。清空 checkpoint，设 updates 为 1。启用 backward_only 可只检查梯度。此时不产生新环境步。查看 value 对 Shared 的梯度是否消失、对 Critic 是否保持。要重新收集样本，清空 fixed_batch 并关闭 backward_only。

## 直接打开已搭建的项目

从「檔案 → 匯入...」选择本目录中的 JSON。只打开可信图、Python 代码和权重。同名变体建议分别导入空项目，保留导出时的节点 ID。工作目录为仓库根目录。

| 文件名开头 | 操作和观察点 |
|---|---|
| P0、P0_Detach、P0_NoValue、P0_Custom | 对比完整目标、分支截断、断开价值项和只用局部 Python 标量。自带 replay 属于 P0。自己重建的图请录制自己的批次。 |
| P1_Camera、P1_Copy、P1_Shared、P1_Nested | 同一相机左右裁剪，双 CNN 与向量融合。进入 SequentialModel 的层编辑器，修改后点 Apply。RLNetwork.model 可连到多个 RLCall。 |
| P2_GRU、P2_LSTM、P2_Fusion、P2_Cell、P2_GateEdit | 在记忆节点改 hidden、layers、sequence、bptt。Cell 的门公式可双击进入子图。ActionPaths 与 ActionCut 是两步求导练习。 |
| P3、P3_Two | 追踪 Fit.step 到 Improve.previous。将重复次数从 5 改到 2，查看参数增量和真实步数。 |
| P4_PPO、P4_SAC、P4_World | 展开的连续策略、双 Q 回放与预测模型。先试同名 _Eval 图，直接读取配套权重。训练时清空 checkpoint 可从头开始。 |
| FC_Expanded_Release、MuJoCo_Expanded_Release | 外部屏幕与内置相机两套可运行图。没有模拟器时先开后者。各轮同名图的节点身份独立，权重只配同后缀图。 |

**外部窗口**　另行准备合法游戏和独立模拟器。导出图不携带窗口授权。进入 FlowRLEnv「窗口与画面」，按进程和预览确认目标，按本地布局校正裁剪区、计数器、复位键和单帧键。先在私有测试局面验证单键、组合与释放，再校准、明确启用并执行。计数器无法连续核验时停止，检查暂停状态、焦点和尺寸。失联后重新选取、校准并授权。见[实际 FCEUX 配置](../../evidence/p0p4/fc/README.md)。

**读结果**　有奖励分项时，在样本页对同一帧试算权重。确认后要回到 FlowRLReward 修改参数才能影响下一次采样。固定批保留录制时的奖励。执行图显示首个实际张量和调用次数。大图的完整数据见运行目录的 `plan.json`、`execution.json`、`report.json` 和 `grad-*.pt`。不要用不同开局的总损失判断改线是否生效。
