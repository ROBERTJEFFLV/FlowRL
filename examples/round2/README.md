# 从空白图到固定批复查

从仓库根目录启动 `MUJOCO_GL=egl bash start.sh`。左栏「圖表 → 匯入...」可以打开本目录的 JSON。只导入可信项目，脚本会在本机执行。若只是看一次完整过程，选择 `Release.json`。以下步骤可独立重建。

## 第一个共享模型

1. 新增專案 → 建立並開啟 → 空白圖。按名称搜索并拖入 Start、FlowRLEnv、FlowRLRun、RLInput。选择 CartPole-v1。从 Start 的触发圆点拖至环境触发入口，再将环境的 env 接到运行节点的 env。
2. 拖入三个 RLLayer，分别设 kind 为 dense、actor、critic。为便于识别，右键改名为 Shared、Actor、Critic。将 vector 接 Shared.x，Shared.out 分两路接两个头的 x，两个头的 out 接 RLSample 对应输入。采集设 8 步、1 批。
3. 把 batch 分接至 FlowRLRun.rollout 和 RLClip.batch。将 policy、value、entropy 接 RLSum 的 a、b、c，系数为 1、0.5、0.01。RLClip 已将熵转成损失。将和接 RLOptimize.loss，repeats 设 2，把 step 连到 optimize。Release 还接了 FlowRLReward 到 reward_fn。
4. 设置 FlowRLRun 的 audit 为 full。先 preview 看动作与观测，再 train。打开「运行结果与梯度」，查看分项、参数和执行图。记录结果目录。保存图，导出 JSON，关页重开。

## 证明改线生效

选 train，清空 checkpoint，将 fixed_batch 指向结果目录的 batch.pt。旁边必须保留同一次采集的 initial.pt。已导入 Release 可用 `examples/round2/Release_Batch/batch.pt`。重新绘制的图有新 ID，须先自行采集。

先复跑原图。右键 Shared → Critic，选「截斷梯度 · RLDetach」。复跑后总损失第一步应相同，价值项到 Shared 的梯度消失，Critic 仍有梯度。删掉 RLDetach，接回原线，再次复跑。需要只看前向或反向时分别开启 forward_only 或 backward_only，二者互斥。不同策略只能在 compare_policy 下离线对照，不能将其结果当作正式续训。

在线评估先清空固定批和离线开关，mode 选 eval，checkpoint 填同名 .pt，或 `examples/round2/Release_Batch/latest.pt`。将 eval_steps 设为正数。严格续训选 train，保留原模型、输入输出及训练调度。迁移新模型先选 transfer_preview 核对差异，再选 transfer。迁移仅取兼容权重，优化器、记忆、回放、随机流及版本重新开始。

## 本轮 UI 导出图

| 文件前缀 | 来源与复查重点 |
|---|---|
| P0 | 空图，最小共享模型。配套批位于 `evidence/round2/algorithms/runs/P0-train` |
| Recheck、Guard、Release | 分别从空图搭建的奖励、特权输入和发布复查。对应目录以 _Batch 结尾 |
| R2_GRU、R2_LSTM、R2_Fusion、R2_Cell、R2_Rates | 从 GRU 空图另存的记忆、门和参数组实验。双击子图查看内部连线 |
| R2_Maps、R2_Shared、R2_Goal、R2_MLP | 双图像分支、共享、外部目标和模型替换。后两张先将 `goal_probe.csv` 上传到当前项目文件区 |
| Regular1366、Regular1920 | 两种屏幕分别从空图搭建，相机、记忆子图、预测头与可调奖励 |
| P4_PPO、P4_SAC、P4_World | 三张独立空图，分别改 Clip.k、Polyak.tau 和 Fit.repeats。用同名 -train 目录的 batch.pt 对比 |
| Round2_Parallel、Parallel_MuJoCo_4 | Gymnasium 与 MuJoCo 的并行采集，按本机资源选 serial 或 process |
| Round2_Blind、Round2_Offline、Round2_Camera | 独立窗口空图、同图离线版、另存的 MuJoCo 相机迁移。离线使用 Window_Batch，无需窗口 |

同图变体可能保留原名称，尤其是 Rates 与 Fusion、Offline 与 Blind、两张并行图。请分开项目导入或立即另存。外部窗口图不含授权和 ROM。首次在线使用须自行打开合法游戏、选择窗口、校准区域和动作、确认帧计数器，授权后先试复位和停止。未验证真实得分时，奖励仅表示画面代理值。详见[验收表](../../evidence/round2/ACCEPTANCE.md)。

## 最终构建复查

- 打开 `Round2_Final_FC_Offline.json`，保持 train 和预设 fixed_batch，直接执行可复算已保存的 8 步。它引用 `evidence/round2/external/runs/20261226T142114Z-9f0b6090/` 下的 batch.pt 与 initial.pt，移动项目时保留相对路径。原始在线图为 `Round2_Final_FC.json`，需要重新选窗与授权。较早的 Blind 和 Release 图对应不同批次。
- `sac/P4_SAC.json` 是另一个空白工作区建立的连续动作图，配同目录的 .pt。Actor 更新时检查 action_grad，Q1 和 Q2 此时应无参数增量。
- `R2_Instances`、`R2_Rerouted` 和 `R2_Script` 分别用于复查子图共享、实例改线和脚本报错定位。`P2_ActionPaths` 与 `P2_ActionCut` 是隔离的小型求导实验，无需启动环境。
