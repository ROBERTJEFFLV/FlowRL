# 用 MCP 复查 FlowRL 实验

服务在本机通过 stdio 工作。它读取已保存的单文件 JSON 导出副本和原生运行报告。默认开放 13 个只读工具，所有选项开启后共 22 个。首次使用可先看[一轮研究实验](mcp-research.md)。编辑器里的未保存连线不会出现在结果中。写入前请关闭对应的画布，写完重新导入副本。

## 安装与连接

在 Linux 仓库根目录执行。MCP SDK 和 Optuna 使用单独的虚拟环境，原生检查和试跑仍由已有的 FlowRL 环境负责。

```bash
python3.12 -m venv .venv-mcp
.venv-mcp/bin/python -m pip install -r requirements-mcp.txt
mkdir -p .flowrl-mcp/graphs runs
cp -n examples/round2/P0.json docs/ActorLab.json .flowrl-mcp/graphs/
bash verify.sh --mcp
```

需要已有的完整 FlowRL 与 CodefyUI 安装才能运行最后一条命令。仅阅读图和报告时可以跳过它。默认用 `.venv/bin/python` 启动 FlowRL，使用其他解释器时给客户端设置 `FLOWRL_PYTHON` 的绝对路径。MCP 解释器可用 `FLOWRL_MCP_PYTHON` 指定。

在仓库根目录用 Codex CLI 注册只读服务。

```bash
codex mcp add flowrl -- bash "$PWD/mcp.sh" --graphs .flowrl-mcp/graphs --runs runs
```

也可以在支持 stdio 的客户端使用以下配置，将示例里的仓库路径换成本机绝对路径。相对目录由 mcp.sh 从仓库根目录解析。建议将客户端单次工具超时设为 210 秒以上，以便完成首次加载、静态检查和试跑。

```json
{
  "mcpServers": {
    "flowrl": {
      "command": "bash",
      "args": ["/absolute/path/FlowRL/mcp.sh", "--graphs", ".flowrl-mcp/graphs", "--runs", "runs"]
    }
  }
}
```

重启客户端后可以直接问「检查 P0.json 里的 Actor 能否读到未来观测，列出采样步数和优化器学习率，只预览把采样步数改成 6 的差异」。如果已有训练报告，再问「比较这两次实验的初始权重、批数据和随机数状态摘要，定位哪些连线在反传时没有路径」。

## 工具与权限

| 工具 | 主要输入 | 返回内容 |
|---|---|---|
| list_assets | kind 选 graphs 或 runs | 可用文件名或运行 ID、权限和下一页起点 |
| inspect_graph | graph，可选 node | SHA-256 版本、可编辑字段、相邻连线和风险提示 |
| check_graph | graph | 原生接线检查，含节点、端口、问题和可用的修复建议 |
| preview_patch | graph、edits | 旧值、新值、修改前后摘要及候选图预检结果 |
| summarize_run | run_id | 任务、设备、首步损失、末次更新和评估 |
| trace_gradients | run_id，可选 node 或 node.port 作为 node 值 | 按优化步骤记录的连线梯度、截断提示和状态计数 |
| compare_runs | baseline、candidate | 两次报告、连线状态计数、已有摘要是否相同、候选值减基线值 |
| [discover_nodes](mcp-graphs.md) | query | 可设计节点、端口和参数 |
| propose_graph | operations，可选 graph 和 revision | 内存候选 ID 和结构摘要 |
| validate_candidate | candidate_id | 原生预检，通过后返回画布方案 |
| [diagnose_gradients](mcp-diagnostics.md) | run_id，可选 module | 分项梯度路径、裁剪、参数变化 |
| analyze_conflicts | run_id，可选 module | 同一模块的梯度余弦和加权内积 |
| verify_hypothesis | baseline、candidate、module、term、hypothesis | 固定批首步的断开、恢复或复现证据 |
| apply_patch | plan_id | 写入已预览版本，返回可撤销的 undo_id 和两个版本摘要 |
| undo_patch | undo_id | 校验备份和当前版本，恢复原文件字节 |
| smoke_test | graph、revision、mode | 在新目录预览一步或做一次更新，返回 run_id 和实测摘要 |
| [create_study](mcp-studies.md) | graph、revision、variants | 新建或重连配对实验，返回 study_id |
| manage_study | study_id、action | 进度、事件、取消或恢复 |
| analyze_study | study_id | 各种子结果、合格排名、配对差值和区间 |
| [suggest_parameters](mcp-research.md) | graph、revision、space，可选 history | Optuna 参数组合和建议来源 |
| evaluate_candidate | study_id、label、seed | 用新种子复验基线和候选的任务 ID |
| promote_candidate | 复验的 study_id | 参数修改预览或拒绝理由 |

默认仅公布前 13 项。其余开关相互独立，均要求指定 `--graphs`。试跑和实验还要求 `--runs`。无参数启动只读浏览 codefy/graphs。未指定报告目录时报告查询不可用。

- `--allow-write` 开放 apply_patch 和 undo_patch。保留人工审批。
- `--allow-smoke` 开放 smoke_test，允许临时副本在本机运行。
- `--allow-studies` 开放实验队列和调参的前五项，另需指定[本机服务端口和令牌文件路径](mcp-studies.md)。create_study 和 evaluate_candidate 可直接开始训练，无需 smoke 开关。建议对提交、取消和恢复保留审批。批量预检每个变体限时 60 秒，八个变体建议客户端超时设为 540 秒以上。
- 同时开启 studies 和 write 才注册 promote_candidate。它只产生预览，应用修改仍需单独授权。

### 修改参数

先通过 inspect_graph 查找节点的 id 和 editable。对仓库示例 01_preview.json 调用 preview_patch 的参数如下。

```json
{"graph":"01_preview.json","edits":[{"node":"ppo","key":"steps","value":256}]}
```

一次可改 1–16 个已有的数字或布尔字段。支持显式采样器、优化器、损失权重和单次引用子图里的 Linear 宽度等。涉及多层时一起修改上下游。代码、路径、模式和连线请用画布编辑。静态校验通过仍需检查实际形状、数值和资源预算。

只有启用写入、修改有效且原生预检通过时才返回 plan_id。授权后把它交给 apply_patch。写入前重新检查版本和预检结果，复用 graph_patch 的目录锁、隐藏备份和原子替换。每种操作在本进程最多保留 32 个未使用的 ID。发生版本冲突时重新读取并预览。进程重启后 ID 失效，保留应用结果中的 previous 和 current，可按 [AGENTS.md](../AGENTS.md) 用命令行恢复备份。

### 试跑和分析

只支持可信的扁平 P0 和 ActorLab 类图，环境限串行 Gym 的 CartPole-v1 或 TorchRL-Pendulum-v0。每次试跑使用临时副本，拒绝脚本、预设、子图、外部设备、固定批和检查点。使用 FlowRL 原有设备选择，默认 cuda:0，不自动切换设备。

1. 取 inspect_graph 的 revision，调用 smoke_test，设 mode 为 preview。每个环境预览一步。
2. 确认 ok 后，在同一会话用同一文件和版本调用 train。每次 train 都要有新的成功预览。试跑最多 8 个环境，每个最多 8 步、一次优化，开启 full 梯度记录，关闭额外评估，输出写入独立的 mcp- 目录。成功只表示本次执行和报告检查通过。
3. 用返回的 run_id 调用 trace_gradients。区分「无路径」「零梯度」「无需梯度」「已求导」。未记录的连线没有测量值。compare_runs 中摘要匹配为 null 表示证据不足，差值只作描述，不能证明收敛或因果关系。

## 范围与复验

- 仅指定受信任的专用目录。图上限 4 MiB，报告上限 32 MiB，支持 `运行ID/report.json` 和 `分组/运行ID/report.json`。不读取权重文件，不回传已有的整图、脚本、轨迹或原始异常。文件名、节点 ID、任务名和端口仍可能含私人信息。工具输出会被客户端看到。
- 预检调用原生 `bash start.sh --agent-check`，加载本地节点注册表。试跑通过同一启动器的 `--run` 执行。两者都具有当前用户权限，只使用可信安装。原生检查限时 60 秒，试跑另限 120 秒。缺少后端时仍可看参数差异，无法应用。失败时先在本地检查原生预检与设备配置。
- `.venv-mcp/bin/python -m unittest discover -s tests -p 'test_mcp*.py'` 运行独立测试，跳过原生集成。安装完整环境后，`bash verify.sh --mcp` 通过真实 MCP 客户端检测未来信息泄漏、修改和撤销临时副本。显式加 `FLOWRL_TEST_MCP_SMOKE=1` 还会执行 CartPole 单步预览、一次更新和梯度复查。以上验收使用临时副本。可选的[真实队列测试](mcp-research.md)会留下实验记录，须另行开启。
