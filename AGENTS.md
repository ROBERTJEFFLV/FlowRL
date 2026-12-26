# 给外部编程 Agent

先保存并关闭正在编辑的图。在项目根目录操作用户指定的**工作副本**。从 JSON 读节点 ID、连线和已有参数，从 `codefy/nodes/flowrl_nodes.py` 查取值范围，保留布局和无关字段。只加载可信节点与验证器。

以首次启动后生成的预览图为例，先预览最小改动并调用 CodefyUI 校验。

```bash
G=.codefyui/graphs/01_preview.json
.venv/bin/python tools/graph_patch.py "$G" --set ppo steps 256 --validate

# 另一个例子。用子图 ID / 模型 ID / 层 ID 同时调整上下游宽度
G=.codefyui/graphs/02_mujoco.json
.venv/bin/python tools/graph_patch.py "$G" --set networks/actor/h1 out_features 32 --set networks/actor/h2 in_features 32 --validate
```

按授权写入时，原命令追加 `--expect 当前摘要 --apply`，当前摘要取自预览的 `current`。冲突时重读图并重新预览。撤销用 `.venv/bin/python tools/graph_patch.py "$G" --undo 旧摘要 --expect 新摘要 --validate --apply`，保留图同目录的隐藏备份。写完请重新打开画布。

- 可重复 `--set 节点ID 参数名 JSON值`，如 `--set ppo model '"gru"'`。仅改顶层节点已有标量，或直接引用一次的子图内 SequentialModel v2 的 Linear 正整数输入输出宽度。禁止传密钥或代码。新增连线、子图和 Python 逻辑请用原生编辑器。
- 图校验不保证参数范围、张量形状和数值正确。获准运行后先在 preview 模式验证一步，报告实际结果和未验证项。不要自行启动长训练或连接硬件。

CUDA 版锁定 torch 2.11.0+cu128。只做结构检查可用 bash start.sh --validate。训练时请核对 hardware 和 physics 的实际设备，未经请求不要切换到 CPU 或改系统驱动。
