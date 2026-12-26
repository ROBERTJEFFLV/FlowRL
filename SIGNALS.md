# 外部目标输入

每个控制步只采一次标量目标。以下命令先在项目根目录运行 `source .venv/bin/activate`。策略和奖励使用这份快照，学习时读已保存的数据。输入会影响什么由训练配置决定。这里不发送硬件指令，也不会自动把目标值写入物理引擎。

## 文件回放

把来源设为 `csv`，路径指向 `examples/targets.csv` 或自己的 UTF-8 文件。通用列名为 `time_s,target`。若明确使用米，可用 `time_s,target_x_m`。程序不做单位或坐标转换，请先核对跟踪状态字段。示例目标随时间在 0、0.15、−0.10、0.05 和 0 米之间变化。

- 时间从零严格递增，单位为秒。拒绝重复时间、非有限值，以及在目标精度下无法区分的时间。
- 每个并行环境按自己的回合时间查询最近一个已到达的样本。跨采样点保持原值，最后一行之后继续保持并将 `source.last["past_end"]` 置为真。只重置结束环境的时钟。
- 比较不同实验时使用相同的 CSV 和仿真时钟。一条参考曲线用于多个环境时，初始状态可不同，但它仍是同一条目标记录。

## 本机实时输入

先在已安装依赖的环境中打开一个终端，从项目根目录运行以下命令。另一个终端使用来源 `udp`、端口 `9876`、并行数 1 运行训练。两端端口需一致。建议超时设为 1 秒或更长。按 Ctrl+C 停止发送。

```bash
python tools/send_target.py --port 9876 --csv examples/targets.csv --hz 50
```

发送器循环播放参考文件，使用本机单调时钟。接收端只监听 IPv4 `127.0.0.1`。外部 Python 进程也可以在每次获得观测时发送如下消息。

```python
import json, socket, time

with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    now = time.monotonic_ns()
    sample = {"seq": now, "sent_ns": now, "target": 0.15}
    sock.sendto(json.dumps(sample).encode("utf-8"), ("127.0.0.1", 9876))
```

每个 UDP 数据报最多 1024 字节。`seq` 为严格递增的非负整数，`sent_ns` 取采样时刻的本机单调纳秒时间。单个发送进程使用同一时钟可在发送器重启后继续递增。回环地址不提供身份验证，限可信本机使用。

每次查询会等新消息，合并已排队的一小批数据并取最新有效目标。超时参数限制等待时间和消息年龄。策略读取前、向环境发动作前都会按原始发送时间复查。暂停或推理期间若目标过期，本步会停止，不把新目标替换进已经计算的动作。未来、过期、重复、乱序和无效消息会被丢弃并分别计数。没有可用新值时抛出 `TimeoutError`，不会无期限沿用旧值。掉线后可在超时前继续发送时间和序号有效的消息，超时结束的作业需重新运行。实时流不会随环境 reset 倒带，也不会锁定到仿真时钟。50 Hz 发送频率不代表模型每秒必定推进 50 步。

## 记录与复查

正常运行已自动开启记录。独立使用 TargetSource 时，在首次读取前调用 `source.record_to(path)`，接收端会记录被采用的样本、序号、发送与接收时刻及对应的仿真时间。文件必须是新路径。每个控制步调用一次 `get`，仿真时钟回退或重新从零开始时将开启下一段。要求每个新回合首个样本的时间为零。可按回合提取回放数据。

```bash
python tools/send_target.py --extract udp_samples.csv --episode 0 --out replay.csv
```

随后选择文件来源并指向 `replay.csv`。此次回放使用记录中的仿真时间，重现该回合采用的目标，无法重现原有网络调度延迟。采集器为下一步估值预先取得目标，连续 N 步后通常有 N+1 条样本，最后一条可以只用于估值。UDP 遇到超时截断，旧回合末帧使用最后一个已知目标，CSV 则查询旧回合下一时刻。若需要精确复现实验，还需固定初始状态、随机数和模型版本。

运行以下测试可核对查表时序、独立重置、无效输入、实时丢包处理及记录回放。

```bash
python -m unittest discover -s tests -p 'test_signals.py' -v
```

## 离线轨迹与行为克隆

如果文件已有决策时的观测和同一行的连续专家动作，可用下面的入口直接训练回归模型。该流程在 CPU 上读取 CSV，调用 PyTorch 的 TensorDataset、DataLoader 和项目的 MLP。无需启动模拟器或连接在线数据源。

```bash
python -m examples.behavior_clone
python -m examples.behavior_clone --csv examples/offline.csv \
  --features position velocity target --actions action \
  --epochs 40 --output runs/offline-demo.pt
```

第一条命令只做冒烟测试。第二条还会保存权重、输入输出顺序、训练集均值和标准差、隐藏层宽度、种子与 MSE。输出文件已有时请选择新路径。加载方法见 `tests/test_offline.py`。

`examples/offline.csv` 的 80 行是合成演示数据，动作由 `0.75 * (target - position) - 0.3 * velocity` 产生。默认按 `episode` 首次出现顺序保留最后 20% 的轨迹作为独立评估集，其余 4 条用于训练。训练分区独立计算输入归一化统计。报告中的 `heldout_mse` 仅反映动作回归误差，不能说明闭环控制性能。

使用自己的数据时，通过 `--features` 和 `--actions` 选择数值列，支持空格或逗号分隔。请勿将未来状态、标签别名或部署时不可用的字段用作输入。用 `--group trajectory_id` 更换轨迹分组列。只有一条轨迹时可用 `--group ''` 按文件行顺序留出末尾样本，此时邻近数据可能高度相关，不能当作独立轨迹评估。此例的输出是确定性连续动作，不能直接作为在线 PPO 的完整检查点。
