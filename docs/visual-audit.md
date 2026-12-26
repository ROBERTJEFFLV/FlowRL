# 画布上的梯度怎么读

## 用同一批样本验证一条支路

1. 在新项目的「空白圖」上，按[搭建步骤](../AGENTS.md)连接共享层、Actor、Critic、采样、损失和优化器。也可以导入已有的 [P0](../examples/round2/P0.json)。保留节点 ID。
2. 将 RLSample 设为 8 步、1 批，RLOptimize 的 repeats 设为 2。FlowRLRun 先 preview，再用 train 运行。采集前保持 trace_graph 开启，选择 audit=full。检查「设备与输入」和首个样本。
3. 保留同一目录中的 initial.pt 和 batch.pt。清空 checkpoint，断开 load_from，保持 strict，将 fixed_batch 指向本批。只读对比允许改变策略，用旧数据算损失和概率。仅前向保留策略一致性检查。这两项均不反传。仅反向计算梯度但不更新。沙盒训练会把更新后的权重保存到新目录。固定批仅约束该运行节点，单独连接的其他任务可能仍会执行。
4. 在共享层到 Critic 的连线上右键插入 RLDetach。跑一次固定批沙盒，点「运行结果与梯度」，在相应优化步骤点「在画布显示梯度」。删去 RLDetach 并重新连线后，再跑同一批。观察首损失和 Actor 分支是否保持，Critic 到共享层的梯度是否恢复。
5. 退出离线实验时，先选沙盒训练以清空只读开关，再清空 fixed_batch，确认设备、环境和训练参数后再运行。只使用可信的图、脚本和本地产物。这里的沙盒指独立的训练副本，Python 仍拥有当前用户的权限。

![CartPole 固定批第一个优化步骤，Critic 支路被切断](gradient-map.png)

箭头沿数据流方向。连线显示**总损失反传到该输入的梯度范数**，在参数裁剪前测量。一个输出分叉时，每个消费者分别测量。实线越粗表示同次反传的 L₂ 越大，长虚线表示无反传路径，点线表示已测得零梯度，灰线表示该张量不要求梯度。参数是否改变还要看实际增量和优化器状态。未匹配、重复调用无法唯一对应的连线保留原样，不能按零值解释。修改结构、切换图或重新运行会清除旧覆盖层。

详细模式有成本。每个执行详细诊断的优化步骤最多保留 512 条连线和 64 MiB 的逻辑张量与梯度预算，这不是进程总内存上限。查看「追踪与对比」中的缺失提示，按需载入本次 report.json。文件只能补齐界面省略的记录，无法恢复采集阶段丢弃的数据。追踪格式 2 区分源调用、目标调用和读写版本。旧报告只能按已保存字段核对。回放槽位、真实环境、回合、时间和行为版本各自独立。

## 常用组合

- **自定义输入与奖励**　用 RLInput.goal 明确连接应当看到目标的分支。共享权重本身不会传递 Critic 的特权观测。预处理签名随检查点保存，显式图与旧版恢复都会核对。依赖外部配置的观测函数请维护 flowrl_version。离线奖励按采集时的环境批逐步复算。UDP 超时会在策略调用或动作发出前中止本步，详见[外部输入](../SIGNALS.md)。
- **自定义模型**　在线 RLFunction 每次只收一个时间步，学习专用分支可收完整序列。RLNetwork 默认 eval，仍可求导。仅辅助分支可选 train_on_update 启用训练态。参与 PPO 的在线网络须保持采样和学习模式一致。BatchNorm 需要足够的独立样本，Dropout 可能改变行为概率。自定义脚本应保持纯函数，详细诊断拒绝已检测到的反向钩子和不支持的反向算子。
- **记忆**　RLLSTMFields 暴露四组输入和隐藏投影，以及上一时刻 h、c。把门公式算出的新 h、c 分别接到 RLLSTM.cell、cell_c。RLDelay.y 读取旧状态，h_out 写入下步状态，默认直接写入同宽 x。可用无参数函数定义更新。不要回接即时环。
- **连续回放**　带在线记忆时将 RLReplay.sequence 设为至少 2。连续片段必须来自同一环境、回合、行为版本且时间连续，按记录的片段初态重放。旧缓存缺少来源时需重采。采样时记录的初态可能落后于当前策略。
- **变长批**　标准固定批 PPO 可选 RLSample.padding=right。把布尔有效位放在 valid、mask 或 collector.mask，形状为 [B,T] 或 [B,T,1]。每行至少一个有效步，只能补在末尾。默认 reject。自定义奖励、任意归约、训练态网络和回放等未验证的组合会拒绝。

## 独立外部窗口

在线运行仍限单目标。新建窗口配置可设置终止区域变化上限，超限时停止采集并释放按键，请重新校准。旧配置默认上限 1.0，需重新配置才会启用更严格的阈值。区域变化仅是视觉信号，不能当作游戏得分。窗口实验可通过 FLOWRL_TEST_ROM 与 FLOWRL_TEST_PROFILE 指定本地素材和一次性配置，也可设置 FLOWRL_TEST_LAUNCHER。见 [测试入口](../tests/gui_window_trials.py)。

多个独立同步窗口可离线合成一批。用同一张显式图、相同初始权重和优化器分别采集，选 full，保留原始目录。用已安装 FlowRL 的 Python 运行以下命令，输出目录必须不存在。

```bash
python tools/join_window_batches.py --output runs/joined runs/window_a runs/window_b
```

从原图选择 runs/joined/batch.pt，保持相同步数并设 updates=1。系统核对配对文件和 manifest.json 后读取环境数。输入只支持常量或相同 CSV，首个来源提供随机数状态。合并时按新环境批重新计算奖励，跨环境归约可能改变结果。此功能不提供实时多窗口调度。

## 复测

在新工作目录或已有仓库根目录为测试启动独立服务。下列示例显式选择 CPU，日常默认 CUDA 12.8 配置不变。

```bash
D=$(mktemp -d)
FLOWRL_CODEFY_DATA="$D/data" CODEFYUI_PROJECTS_ROOT="$D/projects" \
  FLOWRL_DEVICE=cpu PORT=8150 bash start.sh
```

在同一台机器的仓库根目录用已安装 Playwright 和 Chromium 的 Python 运行下列命令。脚本用真实控件搭图和改线，测试产物在 runs/ui 下。重新发布前端时，用最后一行打印新记录，复核后更新 tests/editor_release.json。

```bash
python tests/gui_gradients.py --port 8150
python tests/gui_viewport.py --port 8150 --output "$(mktemp -d)"
python tests/test_editor_release.py runs/ui/gradient-对应目录/result.json
```

本次 CPU 空画布复测中，CartPole 首损失为 1.708927，Actor 输入梯度范数保持 0.176424，Critic 支路切断前和接回后均为 0.088787。两次只读对比和一次仅前向都保持版本 0。接回后两次更新得到的模块权重与 Adam 状态逐位一致。该短实验验证接线，不用于判断策略胜率。

执行 `MUJOCO_GL=egl bash verify.sh` 做基础回归。历史发布记录按各自的入口清单验证。执行 `bash verify.sh --round2` 全量复算历史实验还需要完整的 evidence 和 CUDA。真实 FC、Isaac Lab、Newton 和 Ubuntu 三版本硬件组合本次均未验收。
