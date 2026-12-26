# FlowRL 第二轮验收记录

2026-12-26，香港时间。结论按项目分列。硬件和多窗口联合训练仍有未通过项，不能宣称全部验收通过。基线为 main 的 `212c7b89`，工作区原有的 Breakout 附件未动。系统和版本见 [initial.txt](base/initial.txt) 与 [doctor.log](base/doctor.log)。UI 经 Playwright 真实鼠标和键盘搭建，项目 JSON 来自「匯出為 JSON」。没有写浏览器状态、项目存储或通过 API 建图。复查程序只读取导出物，单测构造的图单列。

本表与[记忆及多分支明细](modules/README.md)、[普通屏幕及结果页明细](ui/README.md)、[并行、FC、Isaac 和性能明细](external/README.md)共同组成验收表。各分表的证据路径相对分表目录。旧 P0–P4 的运行只计兼容性。设备栏 CUDA 对应 RTX 4070 Ti 的 cuda:0，Gymnasium、MuJoCo 物理及独立 FCEUX 运行在 CPU。训练和独立重算保持 FP32，逐位一致与绝对误差小于 1e-5 分列。

## P0 与固定批

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|P0.1|新建空白 CartPole，拖 11 节点 14 线，预览后训练、重开|首帧可看，8 步同批更新两次|原正常路径可用|复用 gui_algorithms.py 和 ClipPPOLoss|131 参数，版本 0→2，重开后评估 96 步|CUDA|base/01-wires.png、algorithms/ui/P0.json、algorithms/runs/P0-train|通过|
|P0.1a|右键 Shared→Critic 插 Detach，改 scale 0、0.5、1，再接回|首损失相同，只有价值到共享层的导数改变|沿用原有梯度算子|canvas.py 分项与调用记录|1.70923758 不变，0.483629→None→0→0.241814→0.483629，Critic 保持 1.304459|CUDA|algorithms/ui/P0-edge.png、algorithms/numeric.json、release/release-numbers.json|通过|
|P0.1b|价值项置零、移除、在总损失后截断，另测已有动量|区分零、无路径与失败|旧摘要无完整状态|CanvasLearner.optimize、build|零时 raw 全零，移除为 None。全断开在形状预检拒绝。动量沿用已有回归|CUDA、CPU|algorithms/ui/P0-no-grad.txt、tests/test_canvas.py、base/final/all.log|通过|
|P0.1c|policy 同接 a、b，系数 +1、−1|两项保留，总和与梯度零|仅按源端命名会覆盖|Frame.compute RLSum|同源两个目标、贡献相消，三个模块增量均 0|CUDA|algorithms/runs/P0-cancel、algorithms/numeric.json|通过|
|P0.1d|断一条线、两条线、接回、旧图重放|缺线须指明，旧图保留|双断后旧 9283 参数模型成功，第一次只查剪枝后图仍漏检|graph_engine.py 和 FlowRLRun.engine|双缺线提示两端口，接回预览成功。旧图明确 legacy|CUDA|base/07-fallback.png、08-blocked.txt、09-blocked.txt、10-no-opt.txt、11-corrected.txt、ui/final|通过|
|P0.1e|孤立或重复目标、缺 loss、重复参数，单样本自定义损失|写入前报错，合法自定义可执行|原软更新按需初始化可能晚失败|Graph、CanvasLearner.build、runner.run|孤立 target、重复和无梯度拒绝。InvertedPendulum 单样本非 PPO 可更新|CPU|tests/test_round2.py、tests/test_canvas.py、base/final/all.log|通过|
|P0.2a|改动作顺序、键、裁剪、除数，再恢复并换窗口|控制前拒绝，身份不影响语义|显式图原只核对结构|checkpoint.py、runner.restore|四类差异均在 WindowEnv.reset 之前拒绝，改回后恢复 update 1。实机重绑另见 F10|CPU 夹具、X11|tests/test_external.py 中 explicit_preflight_order、external/rebind|通过|
|P0.2b|改观察布局、目标字段、步长、连续边界、参数次序|有差异不得写入|乱序原只在形状异时被发现|checkpoint.restore|检查字段及顺序。迁移预览报告差异，兼容权重迁移后版本重置，原件可再续训|CPU|base/red2.log、green2.log、tests/test_round2.py|通过|
|P0.2c|旧权重及固定批切在线评估、继续、撤销|提示旧格式，清除冲突，不自动执行|旧面板残留 fixed_batch|RunResults.tsx|评估 8 步或继续训练，清除冲突标志并允许撤销|Chromium、CUDA|ui/README.md P0.2、external/README.md G6|通过|
|P0.3a|同批改变 gamma 和 lambda，手工反推优势和目标|折扣由各节点独立决定|批内固定折扣掩盖设置|rollout.py、canvas.gae|r 为 2 时 0.81、0.25 与 0、0，另测 1、0.5、1.25。缺时间、非正或非有限值拒绝|CPU、CUDA|tests/test_round2.py、base/red.log、algorithms/parameter-errors.json|通过|
|P0.3b|改变未来样本、改接 critic、区分终止与截断|在线输入因果，截断用复位前观测|归一化混合时间，特权直连漏检|Graph.visit、Frame.compute、rollout.py|首时刻输出保持，直连被拒绝，接回后可重新训练|CPU、CUDA|base/causality-red.log、guard/wrong.txt、guard/repaired.png、modules/README.md|通过|
|P0.4a|按导出图推导单批调用和实际读取|各次调用、版本及读入一致|旧程序只查已存在的行|tests/check_execution.py|历史 14 组另验。本轮 P0、World、PPO、SAC 分别比对 78、54、84、79 次核心调用，84、53、104、70 次输入读取|CUDA 产物|base/historical-execution.log、algorithms/execution-check.json|通过|
|P0.4b|同步破坏双份追踪、仅留端点、删计数、换源、旧版本、摘要、关闭|每次定位首个缺项或证据不足|相等的空记录可漏检|detailed、round2|四图各 7 项均拒绝。完整计数验证限单批平面图，嵌套另按映射独立复算|CPU|algorithms/execution-check.json、modules/README.md|通过|
|P0.4c|隔离注入 a−2b 换位、重采与缓存旧值|数值反例失败，撤销后恢复|原缺实际算子反例|tests/test_round2.py|定位 contrast.out、draw.logp、contrast.v1，另用 FP64 gradcheck|CPU|base/faults.log、base/action-green.log|通过|
|P0.4d|展开两层子图，从本轮导出的接口映射独立预期|状态引用与数值调用分离|平面图不含实例映射|check_execution.check_cell_instances|24 节点，34 条引用，1543 次实际读，2 层×10 步的门计算各 20 次|CUDA 记录|modules/memory/R2_Cell、algorithms/execution-check.json|通过|

## P1 至 P3

下表为跨阶段复查。逐门、分支、脚本、状态和尺寸用例见 [P1/P2 的逐项验收](modules/README.md)。同图干预不重复计为空白搭建。两套分辨率、单卡封装、具名实例、错误定位和配置切回见 [P3 的逐项验收](ui/README.md)。

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|P1.1|空图接 CNN、GRU、LSTM，分别选择、冻结、设组学习率|共享参数只写一次，冻结仍可传输入梯度|原记忆仅输出状态|canvas_nodes.py、canvas.py、memory.py|单组与四组、显式 h/c、共享权重和独立状态均有逐参数对照|CUDA|modules/memory/comparison.json|通过|
|P1.2|改更新时间界，整段与多段回放|自举、回合清空、截断分别处理|内部分块误作逻辑边界|memory.py、rollout.py|两步前向 9，梯度 [6,6]→[0,6]。错时终止和边界扰动另见分表|CPU、CUDA|modules/README.md P1-M10 至 M15|通过|
|P2.1|新建双图像网络、向量、多输出脚本、预测目标|裁剪仅影响自身支路，接回还原|原形状假设末轴向量|Frame.compute、RLJoin.axis|35 组独立复算，主要分支最大绝对差约 2.39e-7|CUDA|modules/maps、modules/nested、tests/check_round2_modules.py|通过|
|P2.2|将 CropA.x 换成 vector，TD.terminated 换成 reward|禁止对时间轴切片与掩码广播|裁剪只看末两维，原返回值可广播|Frame.compute RLCrop、RLReturn|分别提示空间轴不足、需 bool。恢复后两图均严格续训|CPU、CUDA|base/axes-red.log、guard/R2_Maps-blocked.txt、guard/P4_SAC-continue.txt|通过|
|P2.3|替换 CSV 目标、只改跟踪权重|输入可见性与学习目标分离|原默认目标短段相同，无法区分|保留 TargetSource，使用 goal_probe.csv|Actor 均值 -0.053747 不变，损失 1.706390→1.702579→原值|CUDA|modules/maps、tests/test_signals.py|通过|
|P3.1|双击结果定位，故意改错宽度或清空上游函数|定位真正出错节点，保留项目|最外层异常与旧结果遮住根因|Frame.get、RunResults.tsx|跳转 Error.out 或 Duo，修复后原图重新执行|Chromium、CUDA|ui/README.md、modules/scripts/retry|通过|
|P3.2a|离线仅前向、仅反向、更新和复原|不启动环境或外部源，逐调用留证|旧路径建立模拟器|runner.py、checkpoint.offline_inputs|三种模式 0 外部步，拦截环境构造、TargetSource、Sampler。真实外部程序关停试验见 F6|CPU、CUDA|base/runs/13-offline 至 15-replay、tests/test_round2.py、external/offline|通过|
|P3.2b|固定首批，基础奖励 1→2→1|行为不变，奖励与目标重算|原路径可沿用旧派生值|offline_inputs 复用 scores|首损失 1.709238→3.673148→1.709238。缺原始信号拒绝|CUDA|release/release-numbers.json、base/action-green.log|通过|
|P3.3a|1052675 参数多损失，预热 5 次后各 100 次|三模式梯度、Adam、RNG 和权重一致|原每次均克隆并写出|CanvasLearner.optimize、record|off、summary、full 各 0.231、0.216、0.258 秒，增量文件 0、0、1，full 上限 1，25261941 字节。非吞吐排名|CUDA|base/benchmark.json、tests/bench_round2.py|通过|
|P3.3b|注入磁盘错误、取消、重复反传|原检查点可恢复，无重复副作用|手写 backward 可被分项诊断重复调用|check_diagnostic_backward、原子快照|异常前检查点逐字节保持，可恢复。自定义 backward 在首次调用前拒绝。GUI 取消保留 7 个完整批|CPU、CUDA|base/red2.log、base/action-green.log、release/runs/05-stop|通过|
|P3.4|1366×768、1920×1080 右侧面板开着从右下环境拖线|无需强制点击或加大窗口|原交互矩阵需覆盖真实屏幕|现有端口和视图、gui_viewport.py|36 组命中，6 组执行。两屏各 15 节点 20 线|Chromium|ui/README.md、release/02-wire.png|通过|
|附加精度|卷积支路隔离后接回|严格逐位相等|单个权重有末位差异|记录，无放宽断言|最大绝对差 3.73e-9。达到 FP32 阈值，逐位要求未达到|CUDA|ui/numeric.json|失败|

## P4 与独立复查

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|P4.1a|空图展开 PPO，加 0.03 倍辅助 MSE，Clip.k 0.2→0.0001→0.2|同一批第二次概率比越界才分歧|首轮回放遇主机内存压力，原图重开|复用 RLProbability、RLGAE、数学和优化节点|第二步 8 个越界，损失 1.646596→1.647480，首步相同。最大误差 1.94e-7|CUDA|algorithms/ui/P4_PPO.json、algorithms/parameter-errors.json|通过|
|P4.1b|空图双 Q、重参数、延迟目标、独立更新，tau 0.005→0.1→恢复|仅改变软更新，Actor 步冻结 Q|原动作梯度仅保留世界模型|RLAction 复用 retain_grad|Actor 动作梯度范数 0.083325，两 Q 更新量为零。初轮逐参数最大误差 2.39e-7|CUDA|sac/sac-numbers.json、algorithms/parameter-errors.json|通过|
|P4.1c|容量 24，连续 3 次各采 16 步，重开并从检查点继续|写指针和物理槽位还原|旧验证未跨容量|沿用 replay_state，增加预检|大小 16、24、24，指针 16、8、0。逐槽核对动作和观测|CUDA|algorithms/numeric.json、tests/check_round2.py|通过|
|P4.1d|空图拟合世界模型，Fit 5→2→5，展开 3 步|前两步相同，第三步改为 Actor|训练批误差不能代表留出数据|runner.evaluate 保存独立评估转移|40 个相同且不跨回合的起点，1、3、5 步 MSE 为 0.12738、0.26307、0.49590。拟合次数 2 时动作梯度 0.06774|CUDA|algorithms/runs/P4_World-eval/evaluation_batch.pt、algorithms/numeric.json|通过|
|P4.1e|三图均保存、关页、重开、续训、独立评估|权重、回放和优化器匹配|无额外失败|复用原评估入口|每图 96 步，13 个完整回合，均值 6.0。不能说明学会控制|CUDA、CPU 物理|algorithms/runs/*-resume、*-eval|通过|
|P4.2|进程环境 1、2、4，各自复位|独立种子与实际工作进程，批量推理|进程代理转发不存在的属性|rollout.py、FlowRLEnv.workers|串行和进程各组比较、停止与严格续训见 G1–G7|CPU、CUDA|external/workers.json、external/README.md|通过|
|P4.3|同步 30 帧，预热后比较采集与完整训练|同图同跨度，分别计时|外部等待为主|沿用真实窗口帧号校验|三次热测采集 1.958、完整 UI 1.494 决策/秒。固定总样本独立回放 1/2/4 窗为 1.133/2.203/4.177，不能作为联合训练吞吐|X11、CUDA|external/timing.json、external/README.md|通过|
|P4.4|CartPole 三训练种子各十个配对开局|初始条件相同，评估冻结。无合法 NOOP|短训练可能输出固定动作|UI 训练，独立 Gymnasium CPU 评估|每策略 30 局。左 9.6，右 9.4，随机 20.0，训练前 13.8，训练后 20.8。种子增益 0、0、21，均值 7，样本标准差 12.12|CUDA 训练、CPU 评估|algorithms/pairs.json、tests/check_round2.py|通过|

## 交付构建复查与设备矩阵

最终入口为 `index-DHmxQIZd.js`，SHA256 见 [entry.sha256](ui/release/entry.sha256)。空白起点、真实选中状态及第一条线见 [空图](release/Release-blank.png)、[右下角](release/01-environment.png)、[拖线](release/02-wire.png)。前一次入口 BZC5C79X 的 CartPole 复查保留在 `review-BZC5C79X/`，与最后一次分开。不同项目的节点 ID 与种子初始化不能混配。最初预期和各轮失败的浏览器日志也保留在对应目录。已脱敏失效的连接令牌。

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|复查 1|全新工作区，空图建 Release，停止、保存关页、重开，关闭浏览器和后端再恢复|保留完整批、严格续训|未复用上一轮图|tests/gui_blind.py --release，重启后追加 --reload|停止保留 7 批。独立训练 14970f93，评估 48 步，续训 351ed0f7 从 v2 至 v4|CUDA|release/play.log、release/runs、release/release-numbers.json|通过|
|复查 2|同批右键截断再接回|首损失不变，价值分支从共享层消失|无新增失败|tests/check_release.py|首步 Shared 47 个增量改变，Actor、Critic 均 0 个。恢复后模型与优化器逐位一致|CUDA|release/cut.png、back.png、release-numbers.json|通过|
|复查 3|上游函数清空，从下游点击详情再恢复|显示正确错误和位置|此前显示 RunDataExpiredError|RunResults.tsx|定位至 Duo，补回后 14 节点 18 线不变，预览首样本相同|Chromium|modules/scripts/retry、ui/release|通过|
|系统 1|Ubuntu 20.04 启动测试|运行与 GPU 检查|没有该主机|无|未进行|无|base/initial.txt|未测|
|系统 2|Ubuntu 22.04.5 空图训练|核对实际 runtime|无|锁未改|Python 3.12.11，torch 2.11.0+cu128，torchvision 0.26.0+cu128，TorchRL 0.14.1，TensorDict 0.14.3，NumPy 2.3.1|4070 Ti|base/doctor.log|通过|
|系统 3|Ubuntu 24.04 启动测试|运行与 GPU 检查|没有该主机|无|未进行|无|base/initial.txt|未测|
|CPU|独立前向、反向与中心差分|不调用平台更新函数|无|独立公式程序|相机、FC、CPU 回归分别记录|CPU|ui/numeric.json、external/README.md、base/shipping/all.log|通过|
|CUDA|核对硬件、模型、输入、loss、梯度|实际设备一致|无|保留 hardware 证据|cuda:0，显存 12282 MiB，CUDA 12.8|4070 Ti|base/shipping/cuda.log、release/runs/06-train/report.json|通过|
|MuJoCo|标准向量、EGL 相机、FC 同图迁移|沿用训练器|原图图像通道不符|通过 UI 改输入、网络和奖励|InvertedPendulum-v5 及 Camera 实跑|CPU 物理、CUDA 网络|base/shipping/camera.log、external/README.md F11|通过|
|FC|黑盒 FCEUX 和本地 Pong，独立窗口|只看画面、定向按键、可核对帧计数|无真实计分接口|复用现有适配器|单窗实际采集及断开模拟器复算见分表|X11、CUDA|external/signed、external/README.md|通过|
|窗口并行|隔离两窗与四窗、失焦、超时、退出|互不干扰，失效时停止|高负载时校准被拒绝|保留一窗口一租约|控制、复位及故障隔离见 F13–15|专用 X 显示|external/isolated|通过|
|联合训练|单训练器采四个活动窗口|严格隔离多租约|当前只支持单目标|未解除保护|无多窗联合 PPO 结果|未连接|external/README.md F16|阻塞|
|Isaac Lab|探测并从画布启动，验证桥接协议|独立 Python 运行时|缺可用的 Isaac、Warp 依赖|isaac_job.py、_bridge.py|协议、取消和超时已测。未取得物理设备证据|进程测试|external/README.md I1–3|阻塞|
|Newton|原生物理、复位与重评|以实际后端为准|缺少该运行时|无替代运行|无物理实测|无|external/isaac-runtime.txt|阻塞|

## 复跑与解释

- `bash verify.sh --round2` 用导出图和实际批次重算，检查实际读取、反例、梯度、Adam 矩、恢复以及策略配对结果。脚本把本次输出放入临时目录。原始逐参数结果在 [数值表](algorithms/numeric.json)、[误差与索引](algorithms/parameter-errors.json) 和 [终版复算](release/release-numbers.json)。
- `MUJOCO_GL=egl bash verify.sh`、`bash verify.sh --cuda`、`MUJOCO_GL=egl bash verify.sh --camera` 与示例结构检查见 [本轮退出码](base/shipping/results.txt)。[早期与历史回归](base/results.txt) 单独列出。raw 为总损失一次 backward 后裁剪前梯度，clip 为裁剪后梯度，delta 为写入差。分项导数按未乘权重的原始损失解释。
- FC 视觉代理的遮挡反例失败，未观测到可靠的本方得分与真实终局。训练种子和独立开局数量也不足，详见外部分表 Q1–Q5。CartPole 的 30 个配对开局来自 3 个训练种子，不能把 30 个开局当成独立训练结果。吞吐数据没有证明比旧版更快。

## 最终外部窗口复算

在交付构建的新浏览器和工作区，`Round2_Final_FC` 从空白图拖入 31 个节点、44 条连线。真实 FCEUX 的训练运行号为 `20261226T142114Z-9f0b6090`，网络有 14764 个可训练参数。关闭模拟器并移除显示连接后，使用同批同初值执行以下三次。控制方式始终为画面和定向按键，未读取游戏内存。

|操作|运行 ID 尾码|首损失|价值到 CNN|价值到 GRU|价值头|第二次损失|真实环境步|
|---|---|---:|---:|---:|---:|---:|---:|
|原图|0961b9e6|0.09598573|0.261479|0.220801|0.472756|0.09018391|0|
|仅截断价值线|2d2355bf|0.09598573|无路径|无路径|0.472756|0.09168252|0|
|接回|61733afe|0.09598573|0.261479|0.220801|0.472756|0.09018391|0|

四组独立 CPU 重算的最大绝对误差为 5.96e-7。实际界面见 [空白起点](external/signed/Round2_Final_FC-blank.png)、[训练](external/signed/29-train.png)、[接回](external/signed/36-restore.png) 和 [单独记录](external/README.md)。这证明改线影响学习过程，不足以证明游戏能力提高。
