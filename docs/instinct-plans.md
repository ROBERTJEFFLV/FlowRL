# 用演示配方检查一次消融

这一页使用仓库内独立设计的示例字段。没有采用未公开配置。缺少经核实的 InstinctLab 任务注册表、原生配置校验器、采样和优化分支、进程启动与中断协议，以及真实奖励接口。演示计划通过不代表和外部任务等价。

## 画布与 YAML

从 Start 的触发端口接入 ILRecipe，再从其 recipe 输出按需要串联 ILTask、ILEnv、ILModel、ILLinear、ILController、ILAlgorithm、ILReward、ILLoss、ILRobot、ILRuntime，最后接 InstinctRun.recipe。用「源码」核对字段和编译入口。仅在自己的可信配方链上选择 `plan`，输出的 yaml 可粘回 ILRecipe 的 yaml_text。该流程不会创建外部作业。

使用 [带 defaults 的示例](../examples/instinct/plan.yaml) 或 [V0](../examples/instinct/V0.yaml)、[V4](../examples/instinct/V4.yaml)、[V7](../examples/instinct/V7.yaml)。节点显式值优先，其次是 YAML 正文、已登记的 defaults 组和预设。用 inherit 或移除覆盖并接回原链即可恢复。逐个 ILLinear 对应导入层的先后位置，新增层要同时填写 width 和 activation。奖励和损失按名称匹配，同名节点不能重复。YAML 只保留已登记字段的语义，注释和排版不参与导出。禁止外部文件、动态解析、显式标签、锚点、别名和重复键。

```bash
python -m flowrl_instinct --stdin --yaml < examples/instinct/plan.yaml
python -m flowrl_instinct --preset V7
```

| 演示任务 | 算法与控制量 | 会拒绝的示例 |
|---|---|---|
| V0 | PPO，世界系速度 m/s | 删除平滑项、添加未接入的额外奖励 |
| V4 | BPTT，世界系速度 m/s | 关闭物理梯度 |
| V7 | BPTT，机体系角速度 rad/s | 单独换成速度控制，或策略一起换了却保留角速度代价 |

深度图搭配 CNN，状态向量搭配 MLP。三个计划的控制形状都是 [B,3]。V0 可将 smooth.weight 设为 0，仅表示该项的系数为零。原生采样和优化步骤都未核验，无法据此认定为纯 PPO。BPTT 只接受演示数据里登记的项，没有开放脚本扩展。

## 配对试验

在 MCP 启动参数加 `--allow-instinct`。先看 `discover_nodes(query="ILAlgorithm")` 的 instinct_nodes，再分别调用两次 `propose_instinct_graph`。两行是独立的参数对象。

```json
{"preset":"V0"}
```

```json
{"preset":"V0","overrides":[{"kind":"ILAlgorithm","params":{"lr":"0.001"}}]}
```

用两次返回的 candidate_id 替换下方的标记，调用 `plan_instinct_study`。

```json
{"baseline_id":"基线ID","candidate_id":"候选ID","axis":"algorithm.lr","seeds":[3,11],"metric":"eval_reward","direction":"max","budget":36}
```

默认每次计划 1 个环境、8 步。两组各跑两个种子，按每次加一个预览步计算，预算至少为 36。计划仅保留在本次会话中，候选与计划分别最多 32 个。operations 是供核对的节点和接线草案，不能交给普通 Studies、实时画布或旧的离线插件自动执行。

`--allow-instinct-train` 还要求[可信宿主](instinct-runtime.md)单独配置模拟权限、训练权限和预算。仓库自带命令行没有这样的适配器，因此不会提供 run_instinct_study。受信宿主开启时，调用参数仅为 plan_id。每个方案只消费一次，来源或权限变化须重新预览，缺少对应 eval_ 指标、evaluation_protocol 不一致或差值非有限时不给排名。
