# 让画布决定训练过程

先导入 [ActorLab.json](ActorLab.json)。这个例子只用一组 Actor 权重。采样时从真实环境取得起点，训练时再用相同的 Actor 调用可微摆杆，三步代价共同决定一次参数更新。完整端口表、循环状态和截断方法见[可微仿真](differentiable.md)。例子用于核对接线和更新，短跑结果不能证明策略已经学会控制。

## 从数字追到连线

1. 在 FlowRLRun 中打开 trace_graph，选择 audit=full，先用少量环境跑一批。打开「运行结果与梯度 → 数据示波器」。选择输出、阶段、版本、环境与回合，切换分量、波形和分布。点击「定位来源」回到画布。
2. 在「追踪与对比」查看实际读写来源。采样阶段会记录单步调用，学习阶段通常一次处理一段序列。循环体内部的 time 是展开步，外层样本还有自己的采样时间。曲线来自已保存的样本，分布也只统计这些点。若摘要被裁剪，载入本次 report.json 查看更多记录。
3. 在梯度视图选择优化步骤和调用。检查连线反传、所选模块梯度、裁剪与实际参数增量。两项损失在同一模块的梯度余弦为负表示原始方向相反。零向量没有方向，会被略过。余弦按未加权分项计算，负权重会反转实际方向。嵌套 RLSum 先算内部小计，再按外层权重相加，不要再次累加小计内的条目。

![真实采样的八个时间点](scope.png)

## 自己改算法

| 想改变什么 | 在画布上改哪里 | 运行后看什么 |
|---|---|---|
| 自己写 PPO 目标 | 从 RLSample.batch 接 RLGAE 和 RLProbability，用 RLMath 或 RLFunction 算概率比、裁剪和归约，再接 RLSum | 第一次更新前概率比接近 1。训练前向和旧策略的概率比最大偏差超过 0.002 会停止。已更新后的比值可变化 |
| 让多个损失训练同一编码器 | 用 RLCall 共享 model，给每个调用单独接 x。RLSum 加权，RLDetach 只截断指定输入 | 查看每项损失对共享层的方向，再看总损失的实际更新 |
| Critic 每批更新，Actor 隔批更新 | 两个 RLOptimize 的 parameters 分别选择模型或 RLParameters，Critic.step 接 Actor.previous。Actor 设 start_at=2、every=2 | 第 1 批只有 Critic，第 2 批先 Critic 再 Actor。每步按当时的参数重算前向。未选中的参数被冻结，仍可向输入传播梯度 |
| 控制目标网络 | RLTarget.model 接 RLSoftUpdate.target，previous 接前序 step，自行选择 start_at、every 和 tau | 对浮点参数做插值。tau 大于零时复制归一化缓冲区。跳过上游步骤不会自动跳过同步，需分别设置频率 |
| 自定义随时间变化的物理方程 | RLLoopFields 读取当前状态、记忆、控制和上下文，RLFunction 或张量节点计算下一步和代价 | 断开梯度前后对照相同初态、损失、动作梯度和参数差值。自定义函数需可微，且不能在前向中修改外部状态 |

调度按采样批号计数，从 start_at 起每 every 批执行。断点续训继承批号。repeats 控制每次调度内的训练轮数。只触发同步或跳过全部优化时 loss 为空。报告顶层 loss 和 grad_norm 取最后一个有损失的步骤，各小批和优化器的结果在 history[].steps 内。使用逐项诊断时，每项损失会多做一次求导，不适合有状态的自定义反向算子。

## 在一张 GPU 上放大

先用 CPU 验证逻辑，再在安装 CUDA 12.8 环境的机器上跑相同的测试。命令使用临时目录，不覆盖现有项目。

```bash
FLOWRL_DEVICE=cpu bash verify.sh --tensor
FLOWRL_DEVICE=cuda:0 bash verify.sh --tensor
```

测试用显式 PPO 图，1,024 个摆杆环境，每批 32 步，采两批。每 128 个环境分为一小批，每批做两轮。共采 65,536 条转移，训练使用 131,072 条次，执行 32 次更新。检查物理、观测、模型、梯度和损失所在设备。CUDA 先测 FP32，原生支持 BF16 时再跑 BF16。吞吐量只覆盖这段短跑，受初始化、硬件和负载影响。

- **环境**　在 FlowRLEnv 的 gym 后端填 TorchRL-Pendulum-v0，workers 选 serial，在 num_envs 设置并行数。一个进程在选定设备上同时推进所有摆杆。普通 Gym、MuJoCo 或外部窗口沿用各自的采样方式。选择 CUDA 不能把 CPU 模拟器自动移到显卡。
- **显存**　先把 audit 改成 off。RLOptimize.minibatch_envs=0 使用整批，正数只打乱环境或回放窗口，保留完整时间轴、初态和尾批。小批各自归约、归一化和更新，不能视为等价的大批梯度累积。先缩小小批再减少 num_envs 或 steps。原始采样批仍驻留在设备上。
- **精度**　RLSample.precision 默认为 fp32。bf16 仅对内置 dense、linear、cnn 的计算开启 CUDA 自动混合精度，输出回到 FP32。循环记忆、概率分布、物理和损失沿用原精度。CPU 或不支持的 GPU 会明确拒绝。用户自定义网络自行控制精度。
- **瓶颈**　sample_fps 是采样速度，update_fps 按所有真正参与优化的有效行计数，包含重复轮次。pipeline_fps 按新采样步数除以采样加学习时间计算，不计保存文件和独立评估，纯离线时留空。cuda_peak_mib 为 PyTorch 的显存分配峰值，不能代表整张显卡。先区分采样受限和学习受限，再判断扩容是否合算。
