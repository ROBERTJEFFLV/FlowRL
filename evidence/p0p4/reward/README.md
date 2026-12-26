# 奖励试算与轨迹字段

用两个独立空工作区分别从画布拖入 11 个节点，连接 InvertedPendulum-v5、FlowRLReward 和一个小型 Actor/Critic。奖励的原始项为环境值、首个观测分量的增量和终止标志。在执行后打开“运行结果与梯度 → 样本与奖励”。[旧版](before/sample.png)只有表格，[实测权重输入框为 0](reward-before.log)。[修改前测试](reward-red.log)两项失败。

改动位于 `RunResults.tsx` 和 `RunResults.module.css`。直接使用首个真实样本已有的 `terms`，以 float32 乘法与累加重算，不调用公式脚本、不重采样。保留原权重和原加权值，空权重显示不可计算，无分项时不展示试算。离开这一页会丢弃试算，真正训练仍须编辑节点。执行图保留实际的 `key`、`batch_axes` 和 `position`，解释 environment、time、t 与 before_reset 的含义。

[修改后测试](reward-green.log)4 个文件共 160 项通过，[构建](rbuild.log)通过对比度检查、TypeScript 和 Vite。入口 [index-B69o34JR.js](entry.sha256)。在独立服务运行 `python tests/gui_reward_preview.py --output /tmp/reward-check --port 8141` 复核。

最终版在重新初始化的独立工作区[从空白开始](after/RewardCheck-blank.png)，[实测入口](served.log)与构建结果一致。首次训练 8 步，首样本原始项为 1、−0.0174978 和 0。[原始](after/sample.png)与[试算](after/trial.png)对比，将 base 从 1 改为 2，奖励由 1.00875 变为 2.00875。清空时显示不可计算，恢复后回到 1.00875。[测试记录](after/trial.json)显示编辑期间无 HTTP 请求或 WebSocket 发包，前后导出图结构和运行记录均无变化。[执行图](after/axes.png)的学习阶段显示 `next.observation`、`environment · time`、`before_reset`。可核对 [UI 图](after/RewardCheck.json)、[执行计划](after/plan.json)及[运行采样](after/execution.json)。
