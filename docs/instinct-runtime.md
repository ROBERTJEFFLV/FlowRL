# 外部作业的本机接口

仓库只带演示配方和合成作业测试。没有登记原生 InstinctLab 入口，未验证 Isaac Lab、设备、采样器、优化器、原生检查点或训练效果。普通 `FlowRLRun` 继续走自身的执行流程。

用下面的命令检查单独的配方。第一条输出静态计划。第二条在没有宿主适配器时会输出失败记录并返回非零状态。

```bash
python -m flowrl_instinct --stdin < examples/instinct/V7.yaml
python -m flowrl_instinct --mode validate --stdin < examples/instinct/V7.yaml
```

| 模式 | 必要条件 | 行为 |
| --- | --- | --- |
| `plan` | 完整演示配方 | 默认。校验和编译配置，不创建作业 |
| `validate` | 宿主配置的可信校验入口 | 调用静态原生校验，不允许推进环境 |
| `preview` | 另有模拟授权和本机预算 | 校验完整配置，再把实际请求限制为一步，检查设备和首次复位前变量 |
| `train` | 模拟和训练均获授权、预算足够、同版本单步预览成功 | 消耗一次性预览记录，重新校验并向同一作业句柄请求训练 |

## 宿主需要实现的接口

仅可信宿主可在当前 Python 进程调用 `flowrl_instinct.runtime.configure_local(factory, allow_simulation=False, allow_train=False, budget=None)`。图、YAML 和 MCP 均不能提交入口、命令、模拟授权或资源上限。调用 `configure_local()` 会清除授权和预览记录。

- `factory(job_id)` 返回一个受控作业句柄。工厂和静态校验禁止启动模拟或训练。作业句柄负责进程隔离、超时、资源上限和异常退出清理。
- `validate(config, cancelled=...)` 只在校验通过时返回 `True`。`preview` 和 `train` 使用相同调用签名。单次原生执行的环境、模型、优化器和反向传播全部留在对应作业进程，FlowRL 只交换声明和摘要。
- `Budget(max_envs, max_steps, max_transitions)` 的三个上限均为正整数。先核对单次作业的并行环境数、步数和两者乘积。预览按一步检查，训练按原配方总步数检查。
- `run_plan(plan, mode="plan", cancelled=...)` 接受 `compile_recipe` 的完整输出。执行前重新编译并核对内容，拒绝固定批、检查点和外部命令。无参取消回调返回真时，作业应及时停止。异常或取消后调用句柄的 `cancel()`，最后调用 `close()`。本机一次只接收一个原生作业。
- 预览与训练返回实际 `steps`、`policy_device`、`physics_device` 和首次转换的 `pre_reset`。后者按公开字段名索引，每个字段含 1 至 8 个有限数值的 `values`，可提供 `unit`、`frame`。缺失单位保留为空。复位后值不得替代复位前值。训练还须提供有限数值的 `metrics`。设备和变量摘要只是适配器自报数据。
- 成功记录含 `job_id`、`stage`、`stages` 和 `revision`。失败时读取 `RunError.report` 的阶段和 `reason`，不传递原生日志和路径。重新配置宿主或重启进程会使预览失效。一次性记录无法由两次各自独立的命令行调用共享。

运行 `python -m pytest -q tests/test_instinct_runtime.py` 可核对权限、预算、合成返回值、异常与中断清理。该测试没有连接模拟器，也不运行真实训练。
