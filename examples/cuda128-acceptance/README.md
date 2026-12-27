# 从画布复跑 CUDA 12.8 验收项目

这 11 个 JSON 文件来自浏览器导出。每个文件都能单独导入。第一次运行建议从 [A 张量摆杆](A_TensorPendulum.json) 开始，它只需要主环境。

1. 按[安装说明](../../README.md)准备环境。在仓库根目录运行 `bash flowrl.sh doctor`，核对 PyTorch 和 CUDA 设备。
2. 用 `MUJOCO_GL=egl PORT=8112 bash start.sh` 启动服务，打开 <http://127.0.0.1:8112/>。
3. 在「圖表 → 匯入...」中选择一个文件，另存为新图。确认设备和输出目录，先以 `preview` 运行并检查输入。
4. 在 FlowRLRun 选择 `train`，将审计设为 `full`，再运行并打开「运行结果与梯度」。对照采样数、调用记录和参数变化。

| 主图 | 可比较的变体 |
| --- | --- |
| [A 张量摆杆](A_TensorPendulum.json) | [显式 PPO](A2_Explicit_PPO.json)、[双 Adam](A3_Two_Adam.json)、[双层子图](A4_Nested32.json) |
| [B MuJoCo 倒立摆](B_InvertedPendulum.json) | 使用向量观测，可和 C 对照 |
| [C 相机与 GRU](C_Camera_GRU.json) | [共享视觉编码器](C2_Shared_Vision.json) |
| [D Isaac Lab Cartpole](D_Isaac_Cartpole.json) | [原始资产](D2_Original_Asset.json)、[GRU 与 RLCall](D3_GRU_Call.json) |
| [E 可微循环](E_Loop.json) | 检查跨步梯度和截断位置 |

D 系列需单独准备 [Isaac Lab 环境](../../ISAAC.md)。使用 D2 前先执行 `unset FLOWRL_ISAAC_LOCAL_CARTPOLE` 并重新启动服务，以便加载原始场景。

仅检查图结构时运行 `bash start.sh --validate examples/cuda128-acceptance/*.json`。实测数据、适用条件和完整下载见[验收记录](../../verification/cuda128-acceptance/README.md)。
