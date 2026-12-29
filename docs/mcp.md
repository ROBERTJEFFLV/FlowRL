# 用 MCP 复查 FlowRL 实验

服务在本机通过 stdio 工作。它读取已保存的单文件 JSON 导出副本和原生运行报告。默认开放 19 个只读工具。仅加画布端口后共 21 个。再指定离线图目录并开启写入后共 24 个。工具数量还会随额外权限变化。首次使用可先看[一轮研究实验](mcp-research.md)。离线工具看不到编辑器里的未保存连线。写入前请关闭对应的画布，写完重新导入副本。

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
| inspect_current_canvas | 无参数 | 已主动分享的顶层画布、修订号和待审状态，含未保存编辑 |
| read_canvas_script | canvas_id、revision、node_id | 单独授权后读取一个 PythonScript 的现有代码 |
| preview_canvas_edit | canvas_id、revision、operations，可选 run_id | 静态预检、差异、警告与 plan_id |
| send_canvas_edit | canvas_id、revision、plan_id | 请求用户审阅，需 --allow-write |
| list_environment_snapshots | offset、limit | 候选快照的运行 ID |
| list_environment_variables | run_id、name、offset、limit | 已核验的字段目录、单位和可用性 |
| read_environment_variable | run_id、name、offset、limit | 指定字段的数值与有效位 |
| preview_reward_edit | graph、revision、node_id、edits，可选 run_id | 离线奖励变更预览与检查结果 |
| [list_eval_templates](eval-layout.md) | 无参数 | 独立场景模板与导出权限 |
| preview_eval_layout | template_id、layout | 保留评分、围栏和碰撞规则的独立案例 |
| export_eval_layout | plan_id、output_name | 在新目录逐案导出，不能覆盖 |
| [propose_instinct_graph](instinct-plans.md) | preset、overrides | 演示配方和候选版本 |
| plan_instinct_study | baseline_id、candidate_id、axis、seeds、metric、direction、budget | 单轴配对计划和总采样数 |
| run_instinct_study | plan_id | 仅受信宿主授权后可用，默认不注册 |

默认保留原有 13 项，另有 4 项环境与奖励工具和 2 项 EVAL 只读工具。图文件写入、试跑和普通实验要求指定 `--graphs`，试跑和普通实验还要求 `--runs`。无参数启动浏览 codefy/graphs 和随附场景。未指定报告目录时报告查询不可用。

- `--eval-cases` 选择模板根目录，另加 `--allow-write` 才能导出到新目录。
- `--allow-instinct` 增加两个静态工具。执行权限与不足之处见[演示计划](instinct-plans.md)。
- `--canvas-port` 允许检查和预览。另加 `--allow-write` 可发送待审方案。只开这两个选项共 22 项。另加 `--allow-script-read` 才有单脚本读取工具，还需当前分享人单独勾选。

- `--environment-data` 默认启用，读取快照需指定 `--runs`。可用 `--no-environment-data` 隐藏这四个工具。
- `--allow-write` 配合 `--graphs` 开放 apply_patch 和 undo_patch。保留人工审批。
- `--allow-smoke` 开放 smoke_test，允许临时副本在本机运行。
- `--allow-studies` 开放实验队列和调参的前五项，另需指定[本机服务端口和令牌文件路径](mcp-studies.md)。create_study 和 evaluate_candidate 可直接开始训练，无需 smoke 开关。建议对提交、取消和恢复保留审批。批量预检每个变体限时 60 秒，八个变体建议客户端超时设为 540 秒以上。
- 同时开启 studies 和 write 才注册 promote_candidate。它只产生预览，应用修改仍需单独授权。

### 分享当前画布与审阅提案

1. 在编辑器中选中顶层标签页。点击「AI 编辑」→「分享当前画布」，确认已显示修订号。关闭面板会继续分享。
2. 在同一台机器上给 MCP 启动命令加编辑器端口，例如 `bash mcp.sh --canvas-port 8000`。若编辑器自定义了 `FLOWRL_CODEFY_DATA`，两个进程应使用同一绝对目录。客户端只连接 127.0.0.1，使用编辑器现有会话。
3. 调用 `inspect_current_canvas`，无需传入任何参数。用 `canvas_id` 区分分享会话，用 `revision` 区分同一次分享的修改。另有 `saved_revision` 和 `unsaved` 表示保存状态。每个节点的 `module` 是当前归属，`module_override` 仅含手工指定值。模块的 `incoming` 与 `outgoing` 是 `edges` 数组的零基下标。
4. 点击「停止分享」撤销。切换标签、换图、进入原生子图、失去工作区写锁或关闭页面也会发出撤销请求。服务只保留一份内存快照。未同步达 24 小时回收，浏览器后台节流或短时断网不会重建会话，服务重启后需重新分享。读取不续期。

分享会公开节点与连线 ID、类型、模块名及可见端口。不要在这些名称中填写敏感信息。快照包含受控的数值 fields 和可公开的奖励声明，排除脚本正文、文件位置和界面引用卡。内置脚本可见真实端口。未知类型隐藏端口，相应端点的 handle 为 null。快照上限 1 MiB、2048 个节点、8192 条边。实时读取不授予修改、执行或训练权限。

仅启用 `--canvas-port` 可读取与预览。需要请求人工审阅时使用 `bash mcp.sh --canvas-port 8000 --allow-write`，此命令未指定离线目录，不开启文件写入。提案流程如下。

1. 从 `inspect_current_canvas` 取当前会话和版本。将这两项与 operations 一同交给 `preview_canvas_edit`。批内新增节点必须有唯一 ref。基础操作为 add_node、set_module、set_params、move_node、remove_node、connect 和 remove_edge。连线和断线均指定 source、source_handle、target、target_handle。改接已占用输入先显式断开原边。
2. 复查 diff、warnings 后，将同一会话和版本连同 plan_id 传给 `send_canvas_edit`。pending 表示仍在等候用户。用户在「AI 编辑」查看操作和参数，点击「确认应用」才提交整批。可以一次撤销，拒绝、冲突或失败均不提交。不自动执行或保存图文件。
3. 再读取 `inspect_current_canvas`。只有 last.plan_id 与提案一致且 last.status 为 applied 才可报告成功。rejected、failed、conflict 分别表示拒绝、失败和冲突。画布已变更导致提案失效时为 invalidated。

未发送的候选有效期为 10 分钟。发出后以 `pending_plan_id` 识别待审提案，相同计划重发不会排两次。其他计划不能覆盖待审。`pending_displayed` 仅表示用户面板展示过该提案，不能据此推断同意。`last_sync_age_s` 表示距浏览器上一次同步的秒数。超过 15 秒，`sync_delayed` 会提示数据可能过时。恢复联网后应重新检查状态，确认前必须同步核对当前文档。若断网中关闭页面，服务可能保留最后一份快照直至到期。可重启本地服务清除。

### 局部改线

`discover_nodes` 分开列出离线 nodes 和本机共享画布 canvas_nodes，后者有独立分页、参数限制和修复建议。用当前快照里的实际 ID 替换下面的示例值。以下两项可以放在同一轮预览的 operations 数组中。

```json
[
  {"op":"insert_between","source":"shared","source_handle":"out","target":"critic","target_handle":"x","node_type":"RLDetach","ref":"cut","input_handle":"x","output_handle":"out"},
  {"op":"set_module","node_id":"cut","module":"critic"}
]
```

这次插入只改选定分支。用 `bypass_node` 指定 node_id、input_handle 和 output_handle 时要求上游唯一。`replace_node` 指定 node_id、ref 和 node_type，新旧端口异名时提供从旧名到新名的 input_map 和 output_map。原手工分组保留。对已公开的数值可用 `{"op":"multiply_field","node_id":"sum","field":"b","factor":2}` 倍乘。以上操作均先展开成同一批基础操作，展开前后各最多 96 项。核对待审里具体的改线和参数后再确认。

### 审阅脚本变更

只有共享画布支持 PythonScript 和 RLFunction 提案。新增时提供完整 `def run(inputs, params)`，返回字典的键对应真实输出。可用 `set_params` 提供完整新 code，无需读取旧代码。输入输出数各 1 至 8，端口名从 in1、out1 开始。类型按顺序用逗号分隔或数组传入。缩减端口前，先显式移除受影响的连线。

```json
[
  {"op":"add_node","node_type":"PythonScript","ref":"pair","params":{"code":"def run(inputs, params):\n    return {'out1': 2}","output_types":"SCALAR"}},
  {"op":"add_node","node_type":"PythonScript","ref":"transform","params":{"code":"def run(inputs, params):\n    def fn(a):\n        return a * inputs['in1']\n    return {'out1': fn}","input_types":"SCALAR","output_types":"ANY"}},
  {"op":"add_node","node_type":"RLFunction","ref":"use"},
  {"op":"connect","source":"pair","source_handle":"out1","target":"transform","target_handle":"in1"},
  {"op":"connect","source":"transform","source_handle":"out1","target":"use","target_handle":"fn"}
]
```

这是局部改图示例，使用时另接 `use.a` 的实际输入。静态检查复用编辑器策略，不执行代码，也不保证运行安全。仅在启动时加 `--allow-script-read`，用户另行勾选「允许读取已有脚本源码」，且 `script_read_enabled` 为真，才可用 `read_canvas_script` 读取当前共享图单个脚本。同步延迟会暂停读取。重新分享默认关闭。普通快照、预览摘要和回执都不附源码。待审区可看到完整提议代码与接线。请在确认前逐项检查。离线脚本限制保持不变。

### 接口声明与兼容性

`RLContract` 把 x 接到 out，运行时返回同一个对象。可声明 `shape`、`quantity`、`unit`、`frame`、`gradient`、`provides`、`requires`。例如在相同 [B,3] 的连线上游声明 angular_velocity、rad/s、body，下游要求 velocity、m/s、body，静态预检会指出物理量不兼容。应核对控制器、策略头和奖励，必要时加入真实物理变换。更改标签不能改变物理量或恢复梯度。

可由受信的已注册节点类设置 `FLOWRL_CONTRACT = ModuleContract(inputs=..., outputs=...)`，每个映射的键为端口名，值为 `flowrl.contracts.Signal`。预检只沿执行分支和上游使用已知事实。未声明或动态形状保持未知。错误中包含 source、source_port、target、target_port、detail 和 suggestion。可从界面预检、`bash start.sh --agent-check 图文件` 或 `check_graph` 检查同一份图。

### 离线指定模块

`inspect_graph` 仍只读导出的 JSON。给 `propose_graph` 的 `operations` 添加如下操作，`node_id` 可用已存在的 ID 或前面新增节点的 ref。

```json
{"op":"set_module","node_id":"actor","module":"user:控制器"}
```

`module` 也可用内置角色或 `auto`。后者清除手工归属，由画布按真实连接重新推断。分组不会复制权重。未知类型只支持展示分组，原有离线脚本限制仍生效。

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

### 环境目录与公开字段

把 FlowRLEnv.env 接到 FlowRLEnvData.env，再接 FlowRLRun.env。打开
`capture_env_data` 后，第一次真实 step 生成本次运行的 environment.json 与
environment.bin。目录只提供有限预览，完整数据通过校验后分页读取。未声明的单位与坐标系均为未知。
`state/`、`info/` 和 `provider/` 取自动作前，`next/` 和 `next_info/` 取自复位前的下一帧。
`reset/`、`reset_info/` 只显示自动复位的行，不能用作奖励。读取时结合有效位区分缺项和零。
Gym 数值 info 封包每环境上限 16 KiB，单个字段最多 2048 个数值。

受信任的适配器可调用 `flowrl.providers.register_provider(环境类型, reader)`。
reader(env, prefix, selected) 返回公开数值树和按相对路径标记的元数据
（unit、frame、reward_allowed、mask）。selected 为完整路径集合，None 表示全部。
使用返回的注销函数释放注册。Isaac 可选映射见 `flowrl/isaac_fields.py`。
变量面板可搜索、分页、复制字段路径，不改变策略的观测。过长的事件目录可能被截短，完整目录以运行文件为准。

### 奖励项

在 FlowRLReward 节点填写 `reward_terms` JSON 数组，或从 FlowRLEnvData.signal 接入一个奖励项。
两种输入互斥，均可与原基础项和 formula 共用。CLI 的 `--reward-terms` 接收同样的 JSON 数组。
在界面中，标量字段用 index 为 -1 表示，数组内省略 index 或使用 null。用以下条目可以按米制净空计算奖励，使用前需确认传感器字段与单位。

```json
[{"name":"净空","source":"provider/clearance","weight":0.4,"offset":0.5,"scale":2,"op":"tanh"}]
```

每个环境按列取值，扣除可选 subtract 字段或常量，再减 offset、除以正数 scale。
运算可选 identity、tanh、abs、square、relu，最后乘 weight。至多 32 项。
每项保留变换值、权重和贡献。负权重加倍会保留原符号。字段缺失、非有限或禁止作奖励时停止计算。

### 同批复查奖励

非空奖励项会启用首步快照。在后续步骤中，采样器按声明订阅 source 和 subtract 所需扩展字段。
如果需要让已有奖励函数读取扩展字段，须在奖励节点手动开启 `reward_context`。
启用后将首步中完整、有限且允许用于奖励的公开扩展字段提供给函数。脚本拿到的是副本。
运行界面中的脚本上下文开关与 AI 读取脚本源码的授权各自独立。

使用 `audit=full` 保存固定批时，`reward_sources` 记录所需字段的时间序列，
`reward_context_fields` 记录已启用的脚本上下文字段。离线逐时步按原始环境划分重算。
新声明使用的字段不在原批时需要重新采集，首步快照只可用于核对变量。
旧图缺少 reward_terms 视为空数组，缺少 reward_context 视为关闭。
训练指标与带 `eval_` 前缀的评估指标分别记录。

### 使用 MCP 核对变量和改奖励

以下四个只读工具默认注册。用 `--runs` 选择可供浏览的本地数据。
以下示例中的目录和端口需按当前工作副本设置。去掉 `--allow-write` 仍可预览。
只想让画布接受待审提案，可去掉 `--graphs`，这时没有离线写入权限。

```bash
bash mcp.sh --graphs "$EXPORTS" --runs "$RUNS" --environment-data --canvas-port 8000 --allow-write
```

1. 用 `list_environment_snapshots(offset=0, limit=20)` 找到运行 ID。只列出候选文件对。
2. 用 `list_environment_variables(run_id, name="clearance", offset=0, limit=20)`
   校验两份文件，按名称子串筛选，核对形状、单位、参考系和 reward_allowed。目录页上限 50 条。
3. 用 `read_environment_variable(run_id, name="provider/clearance", offset=0, limit=100)`
   读取行优先展开的数值，按 next_offset 继续，单页上限 1024 个数。valid 为 false 表示缺测。
4. 导出副本通过 `inspect_graph` 取版本。调用
   `preview_reward_edit(graph, revision, node_id, edits, run_id)`。
   仅修改已存在的顶层 FlowRLReward.reward_terms 文本参数。
   旧图缺此参数时，先在原生编辑器中明确设置 `[]` 并重新导出。
   检查 changes、warnings 和 check。只有显式启用写入且通过原生校验时才返回可用的
   plan_id。获准后将它交给 `apply_patch`，可用 `undo_patch` 恢复对应备份。

下面是示例 edits。每批 1 至 32 项，名称互不重复。multiply 保留原权重符号，示例中使用正倍数。
add 要求明确给出来源和权重，set 只改指定字段。移除可用
`{"action":"remove","name":"新净空"}`。先核对目标项是否存在。

```json
[
  {"action":"multiply","name":"避障","factor":2},
  {"action":"set","name":"净空","op":"tanh","scale":2,"unit":"m"},
  {"action":"add","name":"新净空","source":"provider/clearance","weight":0.3,"unit":"m"}
]
```

共享画布用 `inspect_current_canvas` 返回的 canvas_id 与 revision，调用
`preview_canvas_edit(canvas_id, revision, operations, run_id)`。例如以下 operations。
也可以用 `{"op":"multiply_field","node_id":"reward","field":"reward_terms.避障.weight","factor":2}`。
选择实际节点 ID，待审区中由用户确认或拒绝，确认后可一次撤销。

```json
[{"op":"reward_edit","node_id":"reward","edits":[{"action":"set","name":"净空","op":"tanh","scale":2,"unit":"m"}]}]
```

run_id 可选。仅向共享服务传递相关字段的形状、单位、有效性和奖励权限。
无快照时会提醒动态字段未经核实。单位不明时先询问用户，unit 仅用于核对，无法替代单位转换。
