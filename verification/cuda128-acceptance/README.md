# Ubuntu 22.04 与 CUDA 12.8 验收记录

2026 年 12 月 27 日在 RTX 4070 Ti 上完成。软件版本为 PyTorch 2.11.0+cu128、TorchRL 0.14.1 和 TensorDict 0.14.3。[121 项必验和 7 项探索检查](checks.csv)全部通过。独立留出评估中，初始策略和短训后策略各有 **0/140** 次达到预设成功条件。结果支持训练链路正确，尚未证明策略收敛。

## 复查入口

- [11 个画布项目及导入说明](../../examples/cuda128-acceptance/README.md)涵盖张量环境、MuJoCo、相机、Isaac Lab 和可微循环。
- [源码修复](https://github.com/ROBERTJEFFLV/FlowRL/commit/71128fe71f075d96b22c53f9498ca9ed539f0d15)对应验收文件树 `214df1eb276b2d6d102d568bf60b7f2924534fa0`。修复包括小批来源、执行模式展示、PPO 梯度、续训预算及物理设备核查。独立 FP32 对照共 12,511 项，最大绝对差为 `9.536743e-7`。
- [完整验收包与 SHA-256](https://github.com/ROBERTJEFFLV/FlowRL/releases/tag/ubuntu2204-cu128-20261227)保留验收时的源码、复跑脚本、原始检查记录和截图。解压后从 `FlowRL-cu128/START_HERE.md` 打开离线报告。用检查编号在包内 `acceptance.json` 中定位原始证据。
- [逐回合评估](episodes.csv)记录了 140 对相同初态的独立运行，包括回报、步数、结束原因和成功标记。

## 性能数据

[三轮标准测试](performance.csv)每轮包含 23 种配置、65 次运行和 32,435,488 条新转移。B、C 使用 MuJoCo 的 CPU 物理，C 用 NVIDIA EGL 渲染。D 通过 Isaac Lab、Newton 和 MJWarp 在 GPU 上求解。

![三轮性能复测](performance.png)

[并行规模探索](capacity.csv)单独计量。在 65,536 个实例下，FP32 采样与更新的稳态中位数为 A 每秒 27,427,458 条、D 每秒 9,790,709 条。每档运行三次，每次剔除前三批预热，保留十批。该口径不含启动时间，65,536 是本次最高测试档位。
