# 用 MCP 设计 FlowRL 候选图

先按 [MCP 接入](mcp.md) 连接客户端。以下三个工具默认可用，只在 MCP 进程中保留最近 16 个方案。它们不改画布或工作副本，不运行训练。

| 工具 | 输入与结果 |
|---|---|
| `discover_nodes` | 用 `query` 按类型搜索可设计的节点，`?` 表示可选输入。参数列表中第一项为设计器默认值。 |
| `propose_graph` | 提交 1–96 条操作。空白方案只需 `operations`。基于已有导出时再传 `graph` 和 `inspect_graph` 返回的 `revision`。返回临时 `candidate_id` 和图摘要。 |
| `validate_candidate` | 传入 `candidate_id`，由 FlowRL 原生后端做静态检查。通过后才返回 `editor_plan` 并允许实验工具读取内存副本。 |

## 示例

可以直接让助手执行这段任务。

> 读取 P0.json 并核对版本。找到共享层到 Critic 的连线，只在这条支路插入 RLDetach。保留 Actor 路径和原始参数。预检后给我 editor_plan，先不运行。

设计器采用 CodefyUI 的 GraphOp 字段。下面的操作示意适用于节点 ID 为 shared 和 critic 的图，实际调用要使用导出中的真实 ID。

```json
[
  {"op":"remove_edge","source":"shared","source_handle":"out","target":"critic","target_handle":"x"},
  {"op":"add_node","node_type":"RLDetach","ref":"cut","params":{"mode":"detach"}},
  {"op":"connect","source":"shared","source_handle":"out","target":"cut","target_handle":"x"},
  {"op":"connect","source":"cut","source_handle":"out","target":"critic","target_handle":"x"}
]
```

另支持 `set_params` 和 `remove_node`。新节点使用唯一的 `ref`，后续操作可直接引用。已占用的输入端必须先明确移除旧线。空白方案需要整套接线，从 Start.trigger 接到 FlowRLEnv.__trigger，再把 env、rollout、optimize 接到 FlowRLRun。完整示例见 [blank()](../tests/test_mcp_designer.py)。

## 在编辑器中查看

1. 在运行 CodefyUI 的机器上执行 `realpath integrations/flowrl-designer`。在插件中心输入该本地目录的绝对路径，核对来源并安装，必要时刷新页面。
2. 点击工具栏的 **RL**，粘贴已审阅的 `editor_plan` JSON 对象。若基于已有图，另选取生成方案时使用的原始导出文件。插件先核对 SHA-256。
3. 点击「打开临时候选图」。插件通过公开的工作区 API 打开新标签，用版本号和原子操作一次提交并自动布局。编辑器为新节点生成真实 ID。操作中任一项被拒绝，整批不会写入。不会保存或自动运行。
4. 在新标签复查端口、默认值、环境和预算，重新预检。需要保留时另存副本。临时标签刷新后会丢失。实际训练前先选 preview。

插件不启动网络服务。文件摘要只用于核对原图版本，无法证明粘贴的操作可信。只使用可信图和本人审阅过的操作。

## 实验与限制

- 设计器支持扁平导出和一组受限的强化学习节点。已有图不超过 256 KiB，候选最多 64 个节点、128 条线。环境限 CartPole-v1 和 TorchRL-Pendulum-v0。预检不证明训练正确。
- 需要自动消融时，可把已通过预检的 `candidate_id` 用作同一会话里的实验变体。试跑与实验另有权限、预算和节点白名单。GRU、LSTM、回放等可做结构设计，当前 P0、ActorLab 试跑范围不包含这些节点。
- 原生验收可运行 `bash verify.sh --mcp`。用 Node.js 22 或更新版本运行 `node tests/test_mcp_designer_js.mjs` 检查插件接口与冲突分支。此测试使用模拟宿主，真实编辑器仍需单独验收。

接口依据本仓库的 [插件契约](../vendor/CodefyUI/frontend/src/plugins/contract.ts) 和 [GraphOp 定义](../vendor/CodefyUI/frontend/src/plugins/ops.ts)。本地插件直接调用 CodefyUI 的工作区能力，未引入第二个模型或复制第三方代理实现。参考 [Graph Copilot](https://github.com/CodefyUI/CodefyUI-Plugin-Graph-Copilot)（[MIT](https://github.com/CodefyUI/CodefyUI-Plugin-Graph-Copilot/blob/main/LICENSE)）及 [CodefyUI](https://github.com/CodefyUI/CodefyUI)（[AGPL-3.0](https://github.com/CodefyUI/CodefyUI/blob/main/LICENSE)）。
