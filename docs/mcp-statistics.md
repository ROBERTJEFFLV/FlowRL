# 多任务配对统计

先看[单任务配对差值](mcp-studies.md)，确认每个任务改善或退步的实际幅度。若还想知道「在这一组任务和种子中，候选有多常优于基线」，可以另用 [offline_rliable.py](../tools/offline_rliable.py)。此脚本直接调用 rliable，在独立进程读取 JSON，不改训练、实验队列或 MCP 依赖。

## 运行

将 2–64 份 `analyze_study` 的结构化输出放进一个 JSON 数组，每个独立任务一份完整对象。先选定同一基线、同一候选、同一评估预算，每个任务配 2–8 个种子。以下示例将 `lower_lr` 与每组的首个变体比较。在独立的 Python 3.12 环境运行。

```bash
python -m pip install rliable==1.2.0 arch==7.2.0 numpy==2.3.5
python tools/offline_rliable.py studies.json --candidate lower_lr
```

脚本核对每组已成功结束、变体标签集合和首项一致、种子集合与优化方向一致。基线和所选候选需合格、种子完整、分数有限，不能重复使用运行 ID。检查依据为原始 `observations` 和计划字段。不同任务可以使用不同量纲，例如 CartPole 的回合回报和摆杆的逐步奖励，前提是两者都以增大为目标。

## 如何理解分数

在同一任务、同一种子下，候选优于基线记 1，精确相等记 0.5，落后记 0。最小化任务反向比较。先对种子取均值，再对任务等权平均。这样单个高分任务不会凭借量纲主导结果，但微小优势和大幅改善的得分相同。

脚本先配成单个分数，再把「种子 × 任务」矩阵交给 rliable，固定任务集，在每个任务内独立有放回重采样 4000 次，给出探索性 95% 百分位区间。它保留同一种子的两次观测之间的联系。使用 rliable 1.2.0 时，分层抽样直接调用 NumPy 的全局随机数生成器，脚本临时设置种子 0，结束后恢复原状态。

- 不同实验 ID 无法证明任务独立，也无法证明同名变体配置一致。请核对原实验设计。存在共用训练轨迹、跨任务关联或重复试验选优时，区间可能偏窄。
- 小样本时区间可能很宽，全部同向时还可能退化为单点。结果只描述当前任务集，不能据此保证在新任务上获胜。

## 复核与来源

用[测试夹具](../tests/test_mcp_rliable.py)的两个合成任务核对，第一组一胜一平一负，第二组两胜一负。实测配对得分为 0.5833，区间 [0.2500, 0.9167]。这是统计代码测试，未产生新训练数据。在已安装 MCP 依赖和上述统计包的测试环境中执行

```bash
python -m unittest discover -s tests -p test_mcp_rliable.py
```

实测版本为 rliable 1.2.0、arch 7.2.0、NumPy 2.3.5。使用 [Google Research 的 rliable](https://github.com/google-research/rliable) 公开接口 [get_interval_estimates 和 StratifiedBootstrap](https://github.com/google-research/rliable/blob/3ccd9f4dea577a04d3d2b557f259aac08badbd81/rliable/library.py)，上游已归档，按 [Apache-2.0](https://github.com/google-research/rliable/blob/3ccd9f4dea577a04d3d2b557f259aac08badbd81/LICENSE) 授权。脚本使用自行定义的配对得分，未复制上游代码。
