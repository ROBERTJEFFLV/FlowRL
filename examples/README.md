# 从空画布搭建外部视觉实验

本指南使用独立的 FCEUX 和开源 NES Pong。你只需要在界面里搭网络、调参数、连端口。命令都在终端运行。请先完成 [安装](../README.md)，关闭已打开的 FlowRL 服务。以下菜单按中文界面记录，部分 CodefyUI 标签使用繁体中文。

**想先看效果**　准备好窗口后用「檔案 → 匯入...」打开 [Window_CUDA_Eval.json](Window_CUDA_Eval.json)，重新选择窗口并完成下面的读档校准。点「应用到节点 → 執行」，在「运行详情」查看第 21 次更新的评估结果。没有游戏时，先以 `MUJOCO_GL=egl` 启动并导入 `MuJoCo_Camera_Transfer.json`。

## 1　准备游戏和两个终端

只能使用有权运行的 ROM。包内没有游戏、游戏源码或存档。验收使用 [MIT 许可的 NES Pong](https://github.com/ZapadRo97/nes-pong-game/tree/baf4719f2af0889c9154c0311acf75a045807795)，[许可证](../evidence/environment/Homebrew-LICENSE.md) 和 [构建摘要](../evidence/environment/emulator.txt) 可核对。已有相同 ROM 可跳过编译。

```bash
sudo apt install fceux xvfb xauth xdotool x11-utils util-linux
# 仅自行构建这款 Homebrew 时
sudo apt install git cc65
game_dir=$(mktemp -d)
git clone https://github.com/ZapadRo97/nes-pong-game.git "$game_dir"
(
  cd "$game_dir" || exit 1
  git checkout baf4719f2af0889c9154c0311acf75a045807795
  mkdir -p out
  for name in main header init bg
  do
    ca65 "src/$name.s" -o "out/$name.o" || exit 1
  done
  ld65 -C main.x out/header.o out/init.o out/main.o out/bg.o -o pong.nes
  sha256sum pong.nes
)
```

**终端一**　在 FlowRL 根目录启动模拟器。首次建议给 FCEUX 一个干净的用户目录。换用自己的 ROM 时替换最后一个路径。若用另一款游戏，需自行确认存档、按键和测量区。

```bash
FLOWRL_FCEUX_HOME="$(mktemp -d)" bash adapters/fceux-x11.sh "$game_dir/pong.nes"
```

启动器打开静音模拟器，单独创建 X11 显示器并聚焦其进程。记下 PID。这个窗口从 FlowRL 的预览里看，日常桌面上的浏览器不会抢走它的焦点。保留终端一。

**终端二**　在相同根目录粘贴终端一打印的整行 `export DISPLAY=… XAUTHORITY=…`，再选一条启动命令。不要共享这行会话信息。浏览器从平时的桌面打开 [本机编辑器](http://127.0.0.1:8000/)。

```bash
# GPU 通过自检时
MUJOCO_GL=egl bash start.sh
# 或显式使用 CPU 做功能验证
FLOWRL_DEVICE=cpu MUJOCO_GL=egl bash start.sh
```

## 2　新建项目，确认观测

1. 点左上「沒有專案 → 新增專案…」，输入 `External_Simulator_RL_Demo`。建立并打开后选择「空白圖」，点保存图标并命名。原生示例在无项目工作区，具名项目有自己的目录。
2. 在「節點」搜索 `Capture`，拖入 **FlowRLEnv**。点击节点，选 `backend = window`，打开「窗口与画面」。选与终端一 PID 相符的 FCEUX，确认「目标已聚焦」。面板底部显示后端、设备、显存可用性和库版本。
3. 先看「实时预览」及其刷新频率，再「捕获单帧」。在 Window 上选「裁剪区域」并拖框。验收的 512×470 窗口用 `X=16 Y=30 宽=480 高=376`，避开菜单、帧号和手柄。界面缩放变化时重新选区。
4. 输出宽、高均为 84，勾选灰度，除数 255。逐段点 Crop、Resize、Grayscale、Normalize 和 Tensor。单击画面检查像素。最终为 `1×84×84 float32`。训练后用「运行详情 → 设备与输入」对照首帧、范围、均值与 CNN 实际接收类型。

[实时预览](../evidence/acceptance/03-live.png) · [裁剪位置](../evidence/acceptance/06-Crop.png) · [输入张量](../evidence/acceptance/10-Tensor.png) · [首次决策前的实际图像](../evidence/acceptance/26-preview-设备与输入.png)

## 3　从标题画面准备一次可重复的复位

以下按键在 Ubuntu 22.04 的 FCEUX 2.5.0 默认映射实测。参照 [FCEUX 控制说明](https://fceux.com/web/qt-guide/getting-started.html) 和 [快捷键](https://fceux.com/web/qt-guide/hotkeys.html)。开始前让标题画面运行约 20 秒，方便用四位帧号。请用独立存档槽，存档会替换该槽的旧内容。

1. 在「动作与时间」选同步步进，点「启用控制」。展开「准备窗口 · 手动按键」。每次输入一个键名或组合，点「发送一次」。检查反馈。已经准备好的暂停窗口可以跳过按键开局。
2. 从全新会话依次发送 `period`、`comma`、`backslash`，核对帧号、手柄显示以及暂停。发送 `Return+backslash` 两次，再单发 `backslash` 约 12 次。确认 PRESS START 已消失，球和挡板可见。
3. 发送 `i` 保存开局，`p` 读档，再发一次 `backslash`。记下**此时屏幕上的数字**。验收是 [1370](../evidence/acceptance/04-read-counter.png)，不同会话通常不同。计数器只供同步，不进入 CNN。
4. 设置单帧键 `backslash`、复位键 `p`、标称帧率 60 和你的起始值。点「框选计数器」，只选等宽的浅色数字。实测四位数 `6,412,48,14`，每位宽 12。五位数相应改宽度。避免起始值太接近进位导致位数改变。
5. 点击「校准 10 帧」。十个不同的数字和复位值必须都能被验证。看到「按键已释放」后继续。校准失败时先核对暂停状态、存档、起始值和矩形，重新启用后重试。

**动作表**　按顺序填写下表，NOOP 的键位留空。持续帧数先设 5，逐行点「触发」。观察模拟器手柄灯、挡板和连续帧号。组合后触发 NOOP 检查释放。点复位回到起始值，改成 3 帧并应用。

| 动作 | NOOP | UP | DOWN | A | B | UP_A | DOWN_A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 键位 | 空 | Up | Down | f | d | Up+f | Down+f |

[手柄按下](../evidence/acceptance/13-UP_A.png) · [下一次无按键](../evidence/acceptance/14-NOOP.png) · [复位](../evidence/acceptance/20-reset.png)

**安全停止**　红色「紧急释放」使控制授权失效。工具栏「停止」用于中断执行。同步模式可在决策边界暂停和恢复。切换窗口、关页、丢焦点、目标退出或心跳中断后，请检查原窗口状态，再显式启用和校准。启动器终端按 Ctrl+C 会退出本次独立显示会话。关闭 FlowRL 不会关闭模拟器。

## 4　逐层建立 CNN，先跑一次无记忆 PPO

拖入 FlowRLPPO、FlowRLRun 和三个 SequentialModel。右键分别重命名为 CNN Encoder、Actor、Critic。点每张模型卡片内「編輯模型架構 → 从空白重建 → 清空层」。在样例输入填表中尺寸，逐层点「追加」，填写属性。点右侧「逐层检查」里的层可回到其参数。

| 模型 | 输入 | 依次追加 | 核对输出 |
| --- | --- | --- | --- |
| CNN Encoder | 1×84×84 | Conv2d(1,32,8,4) → ReLU | 32×20×20 |
| 续上 | 32×20×20 | Conv2d(32,64,4,2) → ReLU | 64×9×9 |
| 续上 | 64×9×9 | Conv2d(64,64,3,1) → ReLU | 64×7×7 |
| 续上 | 64×7×7 | Flatten → Linear(3136,256) → ReLU | 256 |
| Actor | 256 | Linear(256,7) | 7 个动作的 logits |
| Critic | 256 | Linear(256,1) | 1 个价值估计 |

卷积参数按输入通道、输出通道、核大小、步长排列，padding 均为 0。Flatten 保留批次维。CNN 共 874,912 个参数。数值前向用样例张量和常数权重，能检查形状。实际模型输入在执行后查看。[逐层检查截图](../evidence/acceptance/22-network.png)

拖入 Start，画布上显示「開始」。从输出圆点拖到下表的输入端口。一个输出可以连接多个输入。

| 输出 | 输入 |
| --- | --- |
| Start.trigger | FlowRLEnv 的触发输入 |
| FlowRLEnv.env | FlowRLRun.env |
| FlowRLPPO.ppo | FlowRLRun.ppo |
| CNN Encoder.model | FlowRLRun.encoder |
| Actor.model | FlowRLRun.actor |
| Critic.model | FlowRLRun.critic |

1. 点「自動排版」。[基础接线图](../evidence/acceptance/25-cnn-wiring.png) 有 7 个节点、6 条边。
2. 环境的「進階」里设 `max_steps=4`。PPO 选 `model=mlp`，hidden=256、steps=8、updates=1、epochs=1，保留更新诊断。这个选项取消记忆，已连接的 CNN 仍工作。
3. 保持 FlowRLRun 的 checkpoint 为空，选 `preview` 点击「執行」。看「运行详情 → 设备与输入、样本与奖励、动作与时序」。确认 Categorical、图像、动作、奖励和帧号，再改为 `train`，eval_steps 填 0，执行。确认三个模块的「参数变化」大于零。

## 5　增加记忆、视觉奖励和辅助损失

**GRU**　在 FlowRLPPO 中将 model 改为 gru，hidden=256、steps=5、updates=2。无需修改代码或接回环边。在「GRU 序列」核对回合首步的输入记忆为 0、跨批次仍能携带数值，批首计算图截断。切换模型时清空不兼容的旧检查点。

**奖励**　在窗口面板选测量区域 `24,264,16,16` 和结束区域 `432,38,16,18`，阈值 0.05。点应用，拖入 FlowRLReward 并连 `reward_fn → FlowRLRun.reward_fn`。选中节点展开属性。基础权重 0.5、index 3、operation next、feature_weight 0.3、end_weight −1、custom_weight 0。第 0–3 列依次为裁剪区绝对像素差均值、亮度、间隔秒数、测量区亮度。结束区比较当前画面与本回合初始画面。

在「样本与奖励」查看各项原始值、权重、贡献和总和。把区域权重在 0.1 与 0.3 之间切换，用同一检查点预览两次。也可选择差值、绝对差或平方误差。有代码需求时，将 PythonScript 返回的函数接到 formula 并设 custom_weight。接口见 [脚本说明](../codefy/README.md)。

**下一特征预测**　再拖入一个 SequentialModel，命名 Predict next。从空白添加 Linear(263,256)。拖入 Loss，选择 MSELoss。搜索 `Stop Gradient`，拖入 FlowRLAuxLoss。按以下方式连接。

| 输出 | 输入 |
| --- | --- |
| CNN Encoder.model | 同时连接 FlowRLAuxLoss.source、target，保留原 encoder 线 |
| Predict next.model | FlowRLAuxLoss.predictor |
| Loss.loss_fn | FlowRLAuxLoss.criterion |
| FlowRLAuxLoss.auxiliary | FlowRLRun.auxiliary |

263 来自 256 维当前 CNN 特征和 7 维动作独热码。目标使用动作后、下一次复位前同一 CNN 的输出。weight 填 0.2，勾选 stop_gradient、learn_encoder、learn_predictor。执行后检查目标没有梯度，预测头和编码器收到辅助项梯度。取消 learn_encoder 只切断辅助项到 CNN 的路径，PPO 仍可更新 CNN。[完整接线](../evidence/acceptance/38-ready.png) · [梯度记录](../evidence/acceptance/39-final-train.png)

## 6　训练、评估和复现

- 若想重放 GPU 验收，直接通过「檔案 → 匯入...」选 [GPU 主图](../verification/cuda/acceptance/External_Simulator_RL_Demo.json)。选自己的窗口，输入实际起始帧并校准。FlowRLRun 的 checkpoint 填 `verification/cuda/acceptance/External_Simulator_RL_Demo.pt`，mode 选 `eval`，eval_steps 填 32。执行后核对「已恢复第 3 次更新」和 `cuda:0`。若想从头训练，清空 checkpoint。
- [Window_CUDA_Target.json](Window_CUDA_Target.json) 已配置相对路径，可从第 3 次更新继续训练。测量框为 `24,304,16,96`，基础权重 0，亮度权重 1，终止权重 −1。每动作 8 帧，回合上限 12，steps=24、updates=18、epochs=3、lr=0.0001。用训练结果页的评估按钮评估你自己的模型。`Window_CUDA_Eval` 固定指向随包第 21 次更新。要观察挡板进入测量框，可把 eval_steps 改为 4，执行后在「窗口与画面 → 捕获单帧 → 测量区域」核对位置。[训练前](../verification/cuda/example/08-before-image.png) 与 [训练后](../verification/cuda/example/12-after-image.png) 均为同一存档的第 4 步。
- 对照本次完整实验，动作持续 30 帧、环境最长 16 步、steps=13、updates=3、epochs=2，学习率 0.0003，训练时 eval_steps=0。一次更新包括采样和两次 Adam 步进。等待界面的已完成状态。
- 在训练结果页点「用此检查点评估 8 步」，将 eval_steps 改为 32 并执行。此按钮先修改运行配置，需要再点「執行」。保存项目、紧急释放、关闭页面后，重启服务，重新打开「圖表」中的图并校准，再执行。续训按钮恢复参数与优化器，从新回合开始。
- 要分享，先清空本机绝对路径。窗口选择「不绑定窗口 → 保留设置并解绑」，再「匯出 → 匯出為 JSON」。在另一台机器重新准备存档，改起始值并校准。加载图不会自动授权输入。
- 实时模式只用于持续运行的外部程序。先在手动按键区按实际快捷键恢复程序运行，再选择「异步实时」，设置复位等待和动作毫秒数。每轮更新后会重置。无校准计数时只能按时间估算未采样帧数，重复帧状态为未知。同步模式需等待逐帧读数。两组结果分开比较。

**解释回报**　这款 Homebrew 的初始挡板落在第一个测量框内，保持静止也会得分。试着导入 `Window_Paddle_Target.json`，观察改到 `24,72,16,176` 的目标框。训练从第 3 次更新继续 18 轮，K=8，回合上限 12 步，steps=24、epochs=3，基础权重 0、测量权重 1、结束权重 −1。`Window_Paddle_Eval.json` 已指向第 21 次更新。目标仅为把挡板移入该亮区，不能据此推断胜率、过关或游戏进度。
