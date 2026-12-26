# cu128 包的检查结果

## Ubuntu 22.04.5 实机复验

2026-12-26 在 RTX 4070 Ti 上完成 [CUDA 12.8 验证](cuda/README.md)。系统重启后，FCEUX 窗口训练、独立评估、检查点恢复和 MuJoCo 相机训练均通过。数据和修复前的历史测试分开保存。

## 原包的 Debian CPU 对照

- 核对 PyTorch cu128 官方索引中 Linux x86_64、CPython 3.12 的 torch 2.11.0+cu128 与 torchvision 0.26.0+cu128 的文件名及元数据。另核对 NVIDIA Warp 1.20.1+cu12 的官方文件名和 SHA256。下载和使用这些文件仍需要能访问官方源。
- 在 Debian 13、Python 3.12 上新建环境，用同版本 PyTorch 和 torchvision 的 CPU 发行包验证代码。TorchRL 0.14.1、TensorDict 0.14.3、NumPy 2.3.1。具体版本见 [cpu-parity.txt](cpu-parity.txt)。CPU 实测 35 项通过。两项跳过分别是硬件 CUDA 测试、需独立环境执行的 Isaac Lab 测试。另有 7 项 CodefyUI 集成测试通过，8 张图均通过结构校验。见 [测试摘录](tests.txt)。
- 显式指定 CPU 后，真实 MuJoCo 08 相机图通过，独立 Isaac Lab 环境的 6 项检查及 07 自定义训练图也通过。该变体使用本地 Newton Cartpole 资产，不含远端地面。报告中 simulation_device、wrapper_device 与 newton_device 均为 cpu。
- 在 CPU 版 PyTorch 上，显式 GPU 自检、默认 GPU 模式的无头图、doctor 和编辑器启动均返回非零退出码。检查点增加 CUDA 随机状态字段。已测试 CPU 恢复，未实测显卡恢复。
- [原 CPU 版运行记录](original-cpu/README.md) 是此前版本的记录，主环境使用 PyTorch 2.9.1+cpu，仅作为历史对照。两个版本的依赖不同，请勿将历史清单装入本包。

## 历史测试的边界

原包仅在 CPU 上运行。当前 Ubuntu 复验已覆盖单卡 GPU 的计算、显存、训练计时和同卡恢复。跨 GPU 恢复、GPU 物理求解及 Ubuntu 24.04 仍待验证。

在有 GPU 的主机上用 bash verify.sh --cuda 检查模型训练。另用 bash verify.sh --camera 测试图像，用 bash verify.sh --isaac 测试独立物理进程。最后一项需提前按 ISAAC.md 安装 Isaac Lab 及 Warp。标准 Gymnasium MuJoCo 的物理执行仍在 CPU。

如需故障定位，先看 bash flowrl.sh doctor 的版本、设备和矩阵反向结果。再看 report.json 中 hardware 的 parameter_devices、gradient_devices、loss_device 以及 physics 中的实际物理设备。非空的 process_peak_cuda_mib 只覆盖 PyTorch 分配器记录的进程峰值，不含整个驱动、图形和独立求解器全部内存。
