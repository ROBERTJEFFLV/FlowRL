# 让 Agent 设计和复查一轮实验

用一个问题走完流程。假设 Critic 的更新干扰共享层，切断它的梯度能提高策略回报吗？这包含两个独立判断。先验证连线是否按预期改变梯度，再用多种子训练验证回报。梯度断开本身不能证明策略变好。

## 连接

先按 [MCP 安装说明](mcp.md) 建立独立环境并复制 P0.json 和 ActorLab.json。已有 MCP 环境也需要重新安装 requirements-mcp.txt。重启 FlowRL 后端，使 FlowRLRun 上报独立评估指标。在仓库根目录执行

```bash
.venv-mcp/bin/python -m pip install -r requirements-mcp.txt
PORT=8112 FLOWRL_DEVICE=cuda:0 bash start.sh
```

以下为支持 stdio 的客户端配置片段，仓库绝对路径、设备、令牌文件路径和端口需与本机一致。保留启动实验、改文件和取消任务的审批。只需分析和建图时可用[默认只读配置](mcp.md)。只做实验可省略 --allow-write 和 --allow-smoke。

```json
{
  "mcpServers": {
    "flowrl": {
      "command": "bash",
      "args": [
        "/absolute/path/FlowRL/mcp.sh", "--graphs", ".flowrl-mcp/graphs",
        "--runs", "runs", "--allow-studies", "--allow-smoke", "--allow-write"
      ],
      "env": {
        "FLOWRL_STUDIES_PORT": "8112",
        "FLOWRL_STUDIES_TOKEN_FILE": "/absolute/path/FlowRL/.codefyui/session.token",
        "FLOWRL_DEVICE": "cuda:0"
      }
    }
  }
}
```

重连后用 list_assets 确认开关。工具最多 22 个。服务支持两个内置小任务的受限实验，完整训练仍交给 FlowRL。所有实验均使用临时图或副本。实验队列保留计划和状态，报告保存在 runs 下。MCP 退出不会自动取消训练。

## 可直接交给客户端的任务

> 在 P0.json 工作副本上做一次单因素消融。检查图、预算和设备。只在共享层到 Critic 的边插入 RLDetach，保持 Actor、采样步数、优化器和损失权重不变。预检基线和候选图。先展示变更和预计运行次数。获准后用种子 11、12、13 配对训练，按 eval_mean_return 比较。逐对列出差值和失败次数，核对共享层的价值项和策略项梯度。缺少固定批证据时说明原因。不要写入原图或替换权重。

1. [设计候选](mcp-graphs.md)。inspect_graph 读取版本，discover_nodes 查询端口。propose_graph 在内存执行操作，validate_candidate 调用原生校验。有效候选可直接交给队列，只有在画布上查看时才需要安装可选插件。
2. [配对运行](mcp-studies.md)。create_study 以基线作为首项，第二项传 candidate_id。manage_study 查询进度，analyze_study 按同一训练种子配对。每个变体独立训练，评估随机种子为训练种子加 10000。检查各变体的训练步数、并行数和优化次数，分开解释算力投入与策略表现。
3. [核对梯度](mcp-diagnostics.md)。用 diagnose_gradients、analyze_conflicts 比较损失项到模块的路径和方向。训练轨迹会随策略变化。verify_hypothesis 只对已有固定批完整审计做首步验证，常规在线训练报告会得到证据不足。工具不会从任意路径加载检查点。
4. 需要改超参数时，先固定图结构，再按下节设计搜索。用未参与选优的种子重训基线与候选。算力不足、目标缺失、试验失败或差异不确定时保留基线。

## 用 Optuna 选择下一组参数

用 inspect_graph 获取 P0.json 的版本和 RLOptimize 的 ID。下例作为 suggest_parameters 的输入，数值只为演示离散搜索。

```json
{
  "graph": "P0.json",
  "revision": "<文件 SHA-256>",
  "space": [{"node": "<优化器 ID>", "key": "lr", "values": [0.0001, 0.0003, 0.0005, 0.001, 0.002, 0.003]}],
  "metric": "auto",
  "direction": "maximize",
  "sampler_seed": 7,
  "count": 3
}
```

- 建议阶段不会运行训练。最多 6 个已有参数，每个 2–32 个不同的值，每次最多 3 个新组合。返回的 variants 包含基线。至少有两个变体时，向 create_study 传入 graph、revision、variants、metric、direction、seed 和 repetitions。sampler_seed 只控制采样器。
- 再次建议时带上 `"history": ["<首轮 study_id>"]`，最多 12 组。仅采纳同一基线版本、同一目标和方向、相同种子组的成功任务。剔除结构改动、未完成结果和额外参数变化。搜索只读队列实测值，重复参数点取均值。会话重启可按[队列说明](mcp-studies.md)重新连接原计划。
- 少于 4 个不同实测点时随机探索，之后用 TPE。搜索将取值作为离散类别。16 次抽样内未凑齐时从未尝试的组合中随机补足。suggestion_sources 标出各项来源。exhausted 表示扣除本批建议后没有剩余组合。相同历史和采样器种子会重现同一建议。请提交结果后更新 history。
- 对入选变体调用 evaluate_candidate，传 study_id、label、新的起始 seed 和 repetitions（2–8，默认 5）。它会从头重训两组，拒绝与来源实验的训练或评估种子重叠。跨其他实验的重用需另行核对。
- 同一会话内用新的复验 study_id 调用 promote_candidate。只对参数变更、评估质量指标、原始均差与复验均支持改善且复验配对区间排除 0 的结果生成修改预览。原生预检通过且版本未变才会提供 plan_id。审阅后另行调用 apply_patch 才会改参数。结构变更须在编辑器复查，训练权重始终不替换。少量种子的区间仅供筛选，不能据此宣称泛化。

## 开源实现取舍

| 来源与许可 | 复用位置 | 集成边界与原因 |
|---|---|---|
| [CodefyUI 3.5.0](../vendor/CodefyUI/backend/pyproject.toml) · AGPL-3.0-only，[Graph Copilot](https://github.com/CodefyUI/CodefyUI-Plugin-Graph-Copilot) · MIT | [设计器](../flowrl_mcp/designer.py) 与[画布适配器](../integrations/flowrl-designer/frontend/index.js) | 借鉴以操作描述图变更的做法，直接使用工作区 openGraphs 和 applyOperations。独立校验源图摘要、使用新标签和原子应用，无需在编辑器内再接一个模型 |
| [本仓库原生 Studies](../vendor/CodefyUI/backend/app/api/routes_studies.py) · AGPL-3.0-only | [本地客户端](../flowrl_mcp/studies.py) | 复用已有 SQLite 持久化、预算、幂等键、取消与恢复。保留一个队列，避免同一作业同时被两个调度器重试 |
| [Optuna 5.1.0](https://github.com/optuna/optuna/blob/v5.1.0/optuna/study/study.py) 与 [Optuna MCP](https://github.com/optuna/optuna-mcp/blob/main/optuna_mcp/server.py) · MIT | [优化器](../flowrl_mcp/optimization.py) | 直接调用 Optuna 的 ask、tell 和 TPESampler，参考官方 MCP 的接口拆分。根据原生队列结果重建内存 study，避免模型回填未经核对的得分 |
| [TorchJD 0.18.2](https://github.com/SimplexLab/TorchJD) · MIT | [离线 PCGrad](../tools/offline_pcgrad.py) | 只在可信完整审计上调用真实聚合器。先重建裁剪前梯度，再比较投影前后的方向。保留训练时原有 backward，避免诊断改变训练 |
| [rliable 1.2.0](https://github.com/google-research/rliable) · Apache-2.0 | [多任务复核](mcp-statistics.md) | 独立统计环境直接调用分层重采样。在线单任务按种子差值用标准库重采样，避免把统计依赖引入训练环境 |

第三方实现按各自公开 API 调用，未复制代理或优化算法源码。Optuna 装在 MCP 环境中。TorchJD 与 rliable 是独立的可选命令行工具，分别见对应文档的版本和数据要求。没有更改原 CUDA 依赖或训练默认值。

## 复现与已测范围

在独立测试项目启用[队列环境变量](mcp-studies.md)后执行。最后一条会向正在运行的本机 CodefyUI 提交 10 次短训练，包括两种配置各两个种子、独立复验各两个种子，以及一次基线和断路图配对。成功后删除本次临时副本，队列记录保留。若中途断开，先检查队列和报错给出的临时目录。

```bash
bash verify.sh --mcp
node tests/test_mcp_designer_js.mjs
FLOWRL_TEST_MCP_STUDIES=1 .venv-mcp/bin/python -m unittest discover -s tests -p test_mcp_study_live.py -v
```

本轮使用 Python 3.12、PyTorch 2.11.0 CPU 和仓库自带后端。实际 stdio 客户端通过原生 app.main 服务完成上述 10 次训练，未修改基线文件。另用 CodefyUI 编译版操作执行器核对 24 类节点、11 节点 14 条线的 P0 和 12 节点 15 条线的断路图。未验收浏览器界面、CUDA 或外部模拟器。

另做两项小规模检查，均用于检验流程，不用于选择产品默认值。

| 检查 | 观测 | 结论 |
|---|---|---|
| P0 基线 lr=0.001 对比 0.02，搜索种子 45、46，复验种子 103、104 | 搜索均差 −5.425，复验均差 +0.926，复验区间 [0, 1.852] | 两次方向相反，复验区间也包含 0，未生成替换计划 |
| P0 与 ActorLab 各把 lr 从 0.001 降至 0.0003，其他训练参数保持各图原值，各配对 11、12、13 三个种子，eval_steps=512 | CartPole 三对打平，摆杆一胜两负。rliable 任务等权、平局半分的配对得分 0.417，区间 [0.25, 0.75] | 两个任务、三个种子不足以证明降低学习率有效 |

复现第二项时，用每张图各建一组[示例实验](mcp-studies.md)，设置 seed=11、repetitions=3，使用各自优化器 ID。将两份 analyze_study 结构化结果组成数组，按[多任务配对统计](mcp-statistics.md)运行。固定批断路和 TorchJD 的独立结果见[梯度复核](mcp-diagnostics.md)。
