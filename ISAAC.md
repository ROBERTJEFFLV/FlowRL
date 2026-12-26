# Isaac Lab 环境检查与训练

先在解压后的项目根目录打开终端。此处用两个独立的 Python 环境。主环境运行 CodefyUI 和 Gymnasium。另一个只运行 Isaac Lab，避免两个项目争用不同版本的 PyTorch。

## 1. 准备独立的仿真环境

**已装 Isaac Lab 3.1 的用户**可以激活它，执行下列命令。请确保这个环境包含 Isaac Lab 的 TorchRL 扩展。

```bash
export FLOWRL_ISAAC_PYTHON="$(python -c 'import sys; print(sys.executable)')"
bash tools/isaac.sh doctor
```

**从零安装 CPU 版**可先按主说明运行 `bash install.sh`，再运行下列命令。脚本使用项目的 Python 3.12 新建 `.isaac-venv`，也可通过 `PYTHON` 指定 Python 3.12。需要联网下载依赖，预留几 GB 空间。

```bash
bash tools/isaac_install_cpu.sh
export FLOWRL_ISAAC_PYTHON="$PWD/.isaac-venv/bin/python"
```

| Ubuntu x86_64 | 这一组二进制依赖 |
|---|---|
| 24.04、22.04 | 满足 glibc 最低条件。脚本会检查 Python 和 glibc，实际结果以本机 probe 为准 |
| 20.04 | 默认 glibc 2.31 低于本次所用 ovstorage、usd-exchange wheel 要求的 2.34。可在较新 Ubuntu 主机或容器里运行整个项目，20.04 本机仍可先走轻量主链路 |

CPU 版使用 PyTorch 2.11.0+cpu、torchvision 0.26.0+cpu、Isaac Lab 3.1.0、TorchRL 0.14.1、TensorDict 0.14.3、Gymnasium 1.4.0。TorchRL 0.13.2 可以运行这里的自定义采样器，但缺少官方 PPO 示例导入的 `KLAdaptiveLR`。看到这个错误请用上面的独立环境。2.x 的任务 ID 和自动重置接口不同，本版本不会猜测旧版包装器能否提供超时末帧。

## 可选 GPU 版 · PyTorch cu128 + Warp cu12

优先使用 Ubuntu 22.04 或 24.04 x86_64、Python 3.12 和兼容的 NVIDIA 驱动。需要联网下载数 GB 依赖。先确认 `nvidia-smi` 能看到目标 GPU，并完成主环境安装。下面的脚本只安装到 `.isaac-cuda-venv`，不改驱动、系统 CUDA Toolkit、编辑器或 CPU 仿真环境。

```bash
nvidia-smi
bash tools/isaac_install_cuda.sh
export FLOWRL_ISAAC_PYTHON="$PWD/.isaac-cuda-venv/bin/python"
export FLOWRL_ISAAC_DEVICE=cuda:0
export FLOWRL_ISAAC_LOCAL_CARTPOLE=1
bash tools/isaac.sh doctor
bash tools/isaac.sh probe --num-envs 4
bash start.sh --run codefy/graphs/07_isaac_custom.json
```

- [PyTorch 2.11.0 官方安装版本](https://pytorch.org/get-started/previous-versions/)中选择 `torch==2.11.0+cu128` 与 `torchvision==0.26.0+cu128`。`torch.version.cuda` 显示 PyTorch 构建使用的 CUDA 版本。`nvidia-smi` 的 CUDA 版本表示驱动支持上限，`nvcc --version` 对应本机编译工具链。三者可以不同。此安装路径使用预编译 wheel，脚本不依赖系统 nvcc。
- [Warp 1.20.1 的默认 PyPI 包](https://pypi.org/project/warp-lang/1.20.1/)使用 CUDA 13.4。此脚本固定 [NVIDIA v1.20.1 发布页](https://github.com/NVIDIA/warp/releases/tag/v1.20.1) 的 CUDA 12 Linux x86_64 构建，并校验 SHA256。`+cu12` 只指 CUDA 12 系列，不能据此推断 Warp 的小版本恰好为 12.8。若下载受限，设置 `FLOWRL_WARP_WHEEL` 为同版官方 `warp_lang-1.20.1+cu12-py3-none-manylinux_2_28_x86_64.whl` 的本地绝对路径后重试。
- `doctor` 在选定的仿真解释器中实际运行 PyTorch GPU 运算和 Warp 显存分配。`probe` 启动真实仿真，检查设备与重置。检查 `simulation_device`、`wrapper_device` 和 `newton_device` 应对应同一张显卡，MJWarp 的 `use_mujoco_cpu` 应为 false。随后再执行 07 的真实参数更新。只有设备自检不足以确认物理求解和训练均成功。
- 指定 `CUDA_VISIBLE_DEVICES` 时，`cuda:0` 指进程可见的第一张卡。CLI 显式 `--device` 优先于 `FLOWRL_ISAAC_DEVICE`，设备变量优先于已保存配置。显式设置 `FLOWRL_ISAAC_PYTHON` 可防止 CLI 或编辑器使用其他解释器。既有 CPU 环境改回 CPU 时还需切换解释器。
- 本包已核查公开 wheel 及声明的依赖。GPU 安装和实际 GPU 物理计算尚未实测，请按上述顺序验证。若指定 CUDA 失败，程序终止并报错。

## 2. 先检查两个环境的重置，再做一次训练

下面开启**本地资产变体**。它仍运行注册的 `Isaac-Cartpole`、原任务的动作、奖励和重置逻辑，使用 Newton 1.9.0 包里已有的单摆 USD，不加载远端地面。首轮 Warp 编译可能要几分钟，缓存后通常更快。CPU 版出现 CUDA 驱动缺失警告时，请确认日志中的环境设备是 cpu。

```bash
export FLOWRL_ISAAC_LOCAL_CARTPOLE=1
export FLOWRL_ISAAC_DEVICE=cpu
bash tools/isaac.sh probe --device cpu
bash tools/isaac.sh baseline --device cpu --num-envs 4
bash tools/isaac.sh train --backend isaac --env-id Isaac-Cartpole \
  --obs-key policy --device cpu --num-envs 4 --steps 16 --updates 1 --eval-steps 8
```

- `doctor` 只检查解释器、版本与接口导入。它不能证明物理引擎可以运行。
- `probe` 在专用测试实例里把一个环境、再把整批环境的计数器移至时间上限前一步。实际执行零动作，检查 `truncated`、末帧和下一回合首帧。期望 `partial_and_full_reset` 为 `passed`。训练流程不改计数器。
- `baseline` 调用 Isaac Lab 的官方 `train_ppo`，使用相同的环境、动作边界和注册任务的代理配置，训练一轮。输出位于 `runs/isaac-native-*/`。这里的 `model_1.pt` 仅含官方 Actor 的参数，不能传给 FlowRL 的 `--checkpoint`。
- `train` 使用与编辑器相同的 FlowRL 采样和更新代码。检查 `runs/` 中新目录的 `report.json`、`metrics.jsonl`、`latest.pt`。64 个训练帧和 32 个评估帧只验证整条链路，短回合没有结束时 `mean_return` 可能为空。

使用在线或已有缓存的 Isaac Lab 原始场景时，执行 `unset FLOWRL_ISAAC_LOCAL_CARTPOLE` 后重新 probe。下载失败会保留错误。两套场景的资产和碰撞设置存在差异，训练和复现要保持一致。Newton 1.9.0 自带文件声明的默认根节点大小写与实际节点不同，适配器用一个临时 USD 层显式引用 `/cartpole`，退出时删除，无需改动安装目录。

## 3. 在画布里操作

在同一终端、设置好上面的环境变量后运行 `bash start.sh`。打开 **05_isaac**。第一次使用 `preview`，点 Run，核实观测、动作和奖励，再将运行节点的 `mode` 设为 `train`。每次运行用单独的仿真子进程。主进程通过配置、进度和报告与它交互。05 只传配置。**07_isaac_custom** 还会重建画布内的 Actor、Critic 和奖励、Loss 回调。可直接运行 `bash start.sh --run codefy/graphs/07_isaac_custom.json`。

**进程边界**。随包的 CodefyUI 在两个原生节点上记录来源，差异见 `codefy/isaac-origin.patch`。子进程用原建模器、层参数和 `weights_only=True` 加载的张量重建网络。回调限无输入连线的 PythonScript。其 `run(inputs, params)` 在两个解释器中分别校验、运行一次，须只生成函数，避免副作用、外部状态和随机初始化。模型成功返回时同步权重。跨模型的共享参数、任意 Python 闭包或外部模块对象无法直接传输。需完全自定义时，在仿真解释器内直接调用 `flowrl.run`。使用外部未加补丁的 CodefyUI 仍可跑 05。

设备变量 `FLOWRL_ISAAC_DEVICE` 同时用于画布子进程和 tools/isaac.sh。换到 GPU 前，请使用已有的 CUDA 版 Isaac Lab 解释器设置 `FLOWRL_ISAAC_PYTHON`，运行 `bash tools/isaac.sh doctor` 核实 CUDA，再用 `--device cuda:0` 跑 probe。CPU 安装脚本不包含 CUDA。

## 4. 接外部目标和 Loss

```bash
bash tools/isaac.sh train --backend isaac --env-id Isaac-Cartpole \
  --obs-key policy --device cpu --num-envs 4 --steps 16 --updates 1 --eval-steps 8 \
  --model gru --source csv --csv-path examples/targets.csv \
  --index 0 --weight 0.1 --aux-weight 0.02
```

在本地 Cartpole 场景，观测组 `policy` 有四个值，前两维为相对关节位置，后两维为相对关节速度。实测第一个关节是小车滑轨。示例每个控制步读取目标位置，给策略附加输入，并用该步结束的小车位置计算跟踪误差。跟踪奖励和辅助损失的权重独立配置。其他任务应重新核对关节顺序和单位。

- 一个原生批量环境处理所有实例。物理步长 1/120 秒，动作每两步更新，控制周期直接取 `step_dt`，本例为 1/60 秒。请保持 `dt=0` 自动读取。默认策略动作区间为 [-1, 1]，任务的关节力控制会再乘 100。
- 其他连续动作任务优先沿用自身的有限 Box 边界。无界任务必须通过 `FLOWRL_ISAAC_CLIP` 指定正的对称半宽，并确认任务的单位。分组嵌套字段可用 `policy/vector` 形式。可用 `FLOWRL_ISAAC_PHYSICS=newton_mjwarp` 选择该任务已有的物理预设。
- 设置 `compute_final_obs=True`，由官方 `IsaacLabTorchRLWrapper` 将重置前的 `extras["final_obs"]` 写到完成行的 `next`，把重置后的 `obs_buf` 留给下一步。需要的末帧、有效标记或数值异常会停止采集。有限时域任务的超时标记遵循官方包装器规则。
- 外部目标仅影响策略输入和选择的奖励、损失。施力、接触积分或重置前才有的私有测量应接在任务内部的动作、事件或奖励回调，避免再调用一次 step。标准仿真路径不对物理状态反向传播。

## 5. 复查范围

CPU 上实测了 Isaac Lab 3.1.0、Newton 1.9.0、Warp 1.20.1、MJWarp、上述本地 USD 变体，以及官方批量包装器。验证项目包括部分及整批超时重置、一次官方 PPO 更新、FlowRL 训练和独立评估。运行环境为 Linux x86_64、glibc 2.41。未覆盖三个 Ubuntu 发行版的逐机安装、GPU、原始云端 USD 或摄像头任务。原始地面资产下载在测试环境中连接失败。

```bash
FLOWRL_TEST_ISAAC=1 "$FLOWRL_ISAAC_PYTHON" -m unittest discover -s tests -p test_isaac.py -v
```

代码参考 [Isaac Lab 的 TorchRL 包装器](https://github.com/isaac-sim/IsaacLab/blob/b417cecc7e0158b4cf1d85f021547ceaef2237a5/source/isaaclab_rl/isaaclab_rl/torchrl/vecenv_wrapper.py)、[官方训练入口](https://github.com/isaac-sim/IsaacLab/blob/b417cecc7e0158b4cf1d85f021547ceaef2237a5/source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_torchrl.py) 和 [Cartpole 任务配置](https://github.com/isaac-sim/IsaacLab/blob/b417cecc7e0158b4cf1d85f021547ceaef2237a5/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_manager_env_cfg.py)。
