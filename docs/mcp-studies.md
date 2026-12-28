# 多种子实验与成对消融

这三个工具把实验提交给本机 CodefyUI 的原生 Studies 队列。队列在服务端保存计划、每次运行和状态变更。MCP 不改动源图。提交后，即使 MCP 客户端断开，CodefyUI 仍可能继续训练并向指定的 runs 目录写入文件。

## 开启

按 [MCP 安装说明](mcp.md) 准备好两个 Python 环境、已审阅的工作副本和独立 runs 目录。先保存并关闭编辑中的图。首轮宜先在可信副本做单步预览。只有启动 MCP 时显式加入 `--allow-studies` 才会注册实验工具，和单次试跑、写入开关分别控制。请保留客户端的执行审批。

在仓库根目录用一个终端启动本机编辑器。已有实例可直接复用，端口、设备和数据目录须与该实例一致。

```bash
PORT=8112 FLOWRL_DEVICE=cuda:0 bash start.sh
```

给客户端配置启动环境。以下展示从仓库根目录启动服务进程的方法，实际使用时由客户端调用同样的命令并连接 stdio。

```bash
export FLOWRL_STUDIES_PORT=8112
export FLOWRL_STUDIES_TOKEN_FILE="$PWD/.codefyui/session.token"
export FLOWRL_DEVICE=cuda:0
bash mcp.sh --graphs .flowrl-mcp/graphs --runs runs --allow-studies
```

使用自定义 FLOWRL_CODEFY_DATA 时，令 FLOWRL_STUDIES_TOKEN_FILE 指向该目录内的 session.token。只设置绝对文件路径，勿将令牌内容写入聊天、配置或版本库。令牌文件须属当前用户、权限 0600，禁止符号链接和硬链接。客户端仅直连 127.0.0.1，不走代理或跟随重定向。仅使用自己控制的服务、节点、项目和输出目录。

## 提交对照实验

先用 inspect_graph 取得 P0.json 的 revision 和 RLOptimize 节点 ID。将下例中的占位符换成实际值，调用 create_study。这会启动两种配置，每种使用相同的三个种子 7、8、9。

```json
{
  "graph": "P0.json",
  "revision": "<当前文件的 SHA-256>",
  "variants": [
    {"label": "baseline"},
    {"label": "lower_lr", "edits": [{"node": "<优化器 ID>", "key": "lr", "value": 0.0003}]}
  ],
  "seed": 7,
  "repetitions": 3,
  "metric": "auto",
  "direction": "maximize"
}
```

首项仅给 label，作为不改参数的基线。其他变体各选一种来源。每个标签唯一，最多 48 个字符，可用中文、字母、数字、下划线、点和短横线。

| 来源 | 输入 |
|---|---|
| 在基线副本调整参数 | edits，1–16 项，字段与 preview_patch 一致 |
| 试验结构变化 | candidate_id，当前会话已通过 validate_candidate 的候选 |
| 配对已有导出图 | graph 和对应的 revision |

所有变体都要通过独立的执行限制和原生校验。仅支持与 smoke_test 相同的内置扁平图范围，上限为 32 个节点和 64 条连线，一个优化器，至多一个展开循环。同组环境须一致，只能用串行 CartPole-v1 或 TorchRL-Pendulum-v0。设计器能表达的部分节点尚不能在此执行。若运行节点 ID 不同，提交副本会统一指标来源节点 ID。实际提交会指定 train、full 诊断、512 步额外评估和独立输出目录，忽略原始运行模式与输出路径。显式给出的并行环境数限 1–8，采样步数 2–128，更新批数 1–32，重复优化 1–8。未指定预算字段使用试跑默认值。

每组 2–8 个变体，各 1–8 次重复，共至多 32 次计划运行。seed 默认 7，最后一个训练种子加 10000 后须在 uint32 范围内。每组同时执行一个子任务，单次执行上限 180 秒，累计 1800 秒。最多预留 4 次重试，含重试总提交不超过 32 次。限制按实验组计算，跨组资源由本机队列管理。

- metric 默认 auto，CartPole 选 eval_mean_return，摆杆选 eval_env_reward。还可选 eval_reward、eval_mae、eval_tracking、eval_episodes、eval_terminated、eval_truncated、eval_frames，或训练末次上报的 reward、grad_norm、ratio_error。缺失的目标不会改用其他值。报告帧数、梯度范数等诊断量通常不适合单独作为性能目标。
- direction 默认 maximize，越小越好的误差请指定 minimize。每组只按一个目标排序。比较时应固定任务、评估设置和样本预算。研究吞吐时应另行记录耗时。

## 跟踪与解释

- create_study 返回 study_id 和数值型 revision。此处的 revision 属于队列状态，与源图摘要分别保存。
- manage_study 传 study_id 和 action。status 为默认值。events 传入 cursor，默认从 0 开始，每次至多 32 条，下一页用返回的 cursor。cancel 与 resume 还要传最近的 expected_revision。遇到冲突先刷新状态，恢复不提高预算。
- 客户端仅管理当前会话已提交的组。连接中断后可在原项目、同一目录和设备用完全相同的计划再次提交，幂等请求会取回原组。内存候选失效后须先重建并验证相同候选，或从 CodefyUI 查看原有实验。变更配置可能开始新的实验。
- analyze_study 传 study_id，查看 variants 的有效性、均值、排名、各个种子观测和 paired 差异。按相同种子计算「候选减基线」。只有全部重复成功且目标完整才报告均差。最小化任务的负差表示改善。至少两对种子时对成对差值做 4000 次可复现的有放回抽样，给出描述性 95% 百分位区间。样本极少、反复选优、单次评估内样本相关都会限制解释。相同种子也不保证策略采到完全相同的数据。建议保留独立种子再验证入选配置。
- observations.run_id 是 CodefyUI 队列 ID。要查本地连线梯度，用 list_assets 的 runs 列表按变体 report_group 前缀筛选，再以 summarize_run 的 task.seed 和 status 核对。重试可能留下同种子的多份记录，无法确认对应关系时保留歧义。

实现复用本仓库的 [Studies 接口](../vendor/CodefyUI/backend/app/api/routes_studies.py) 和 [原生调度器](../vendor/CodefyUI/backend/app/core/study_coordinator.py)，许可见 [CodefyUI 包声明](../vendor/CodefyUI/backend/pyproject.toml)。区间计算参考 [rliable 的百分位重采样方法](https://github.com/google-research/rliable/blob/master/rliable/library.py)（[Apache-2.0](https://github.com/google-research/rliable/blob/master/LICENSE)）及 [SciPy 配对抽样说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)。本实现直接用 Python 标准库对单任务种子配对差值抽样，未引入这两个库的运行依赖。
