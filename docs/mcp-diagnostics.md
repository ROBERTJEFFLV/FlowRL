# 用固定批核对梯度

三个只读工具使用已保存的 `report.json`。先用 `list_assets(kind="runs")` 获取运行 ID。若缺少记录，参考[画布梯度说明](visual-audit.md)在可信项目采集 `audit=full`。

| 工具 | 能回答的问题 | 如何读结果 |
| --- | --- | --- |
| `diagnose_gradients` | 哪个损失项能传到哪个模块，参数实际改了多少？ | `paths` 是未加权分项，`norm`、`clipped` 对应总梯度裁剪前后，`delta` 是模块参数变化量。冻结、未选择、缺记录归入分项 `unknown`，与 `zero`、`no_path` 区分。 |
| `analyze_conflicts` | 同一模块上哪些损失项方向相反？ | 对每对已记录的原始梯度，用最终求和节点的直接权重计算加权余弦与内积。权重异号会翻转方向。权重为零或缺失时保留空值。 |
| `verify_hypothesis` | 改图后，指定项到指定模块的梯度是否被切断或恢复？ | 严格配对首步观测。支持 `path_removed`、`path_restored` 及同图同路径状态与范数复现 `reproduced`。 |

前两个工具默认取第一个更新的第一个优化步骤，`history_index`、`step_index` 从 0 开始。每类明细最多 16 行，可指定 `module`。冲突只按单个模块计算，余弦为负不能单独证明训练退化。若两项系数为 $w_i,w_j$，原始分项梯度为 $g_i,g_j$，则 `weighted_dot` 约为 $w_i w_j \|g_i\|\|g_j\|\cos\theta$。量级和方向都要看。

## 复查一次断路

将 `--runs` 指向 `evidence/20261228/algorithms/runs`。用 `diagnose_gradients(run_id="P0-base")` 取得共享模块和价值项的 ID，再调用

```json
{
  "baseline": "P0-base",
  "candidate": "P0-cut",
  "module": "4d0d866f-18e0-4cad-8cc1-5fc9130140f4",
  "term": "b56ca929-74b2-48ad-8a48-8b680790b275.value",
  "hypothesis": "path_removed"
}
```

两份仓库报告的首损失均为 1.709238，价值项到共享层的原始梯度范数从 0.483629 变为无路径。工具返回 `supported`。反向交换两次运行并改用 `path_restored` 可验证相反的观测。

配对要求两次已完成的固定批完整审计，初始状态、批和随机状态摘要一致，优化器 ID、调用、版本、操作顺序、末层损失权重和首步损失匹配。断开与恢复要求图语义摘要不同，复现要求相同。损失与复现范数使用相对容差 1e-6、绝对容差 1e-8。缺证据或控制条件不满足时返回 `inconclusive`，证据满足控制条件但与预期相反时返回 `contradicted`。摘要来自报告，工具无法认证来源或排除其他改动、设备差异。两个方向的测试均限于这次首步。

## 可选的离线 TorchJD 实验

[TorchJD 聚合接口](https://torchjd.org/stable/docs/aggregation/)将每个损失对同一组参数的梯度排成矩阵 $J$，每行为一项。[Gram 矩阵实现](https://github.com/SimplexLab/TorchJD/blob/e687cca755dc9d4e45740773138ba25fcd52f279/src/torchjd/_linalg/_gramian.py)计算 $JJ^T$，其非对角元素给出项间内积。[PCGrad 的权重实现](https://github.com/SimplexLab/TorchJD/blob/e687cca755dc9d4e45740773138ba25fcd52f279/src/torchjd/aggregation/_pcgrad.py)按随机顺序处理负内积，投影掉互相冲突的分量。不同顺序可能改变结果。该独立脚本调用 TorchJD 0.18.2 的公开接口，不复制其实现。上游采用 [MIT 许可](https://github.com/SimplexLab/TorchJD/blob/e687cca755dc9d4e45740773138ba25fcd52f279/LICENSE)，另见[第三方声明](https://github.com/SimplexLab/TorchJD/blob/e687cca755dc9d4e45740773138ba25fcd52f279/NOTICES)。

仅在隔离且已安装 PyTorch 的环境中，对自己信任的完整审计运行。MCP 不加载权重，不调用此脚本。脚本使用 CPU 和 `weights_only=True`，仍应避免未知来源的张量文件。仅支持首个反向步骤、2 至 16 个不同的最终损失输入、单个 64 MiB 以内的梯度文件。

```bash
python -m pip install --no-deps torchjd==0.18.2
R=evidence/20261228/algorithms/runs/P0-base
python tools/offline_pcgrad.py "$R" --seed 0
FLOWRL_PCGRAD_AUDIT="$R" python -m unittest discover -s tests -p test_mcp_diagnostics.py
```

脚本按所选参数的统一顺序拼接实际梯度，对未使用的参数坐标补零，乘以最终分项权重。若求和不能还原记录的裁剪前梯度，则停止。P0-base 的 131 个参数坐标上，最大绝对重建误差为 1.62e-8。固定种子 0 时，普通加权和与 PCGrad 的范数分别为 0.707291、0.695739，方向余弦为 0.983662。熵项与聚合方向的内积从 −5.30e-5 变为约 1.29e-9，同时策略项的内积从 0.01606 降至 0.000148。这个取舍只描述同一步的梯度几何，未执行优化器、更新参数或评估收益。
