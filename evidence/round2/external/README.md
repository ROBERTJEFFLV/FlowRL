# 从独立窗口到显式训练图

本轮从提交 `212c7b89` 开始。主机 Ubuntu 22.04.5、Python 3.12.11、RTX 4070 Ti 12 GiB。CUDA 12.8、Torch 2.11、TorchRL 0.14.1、TensorDict 0.14.3。采样策略、损失和梯度实测在 cuda:0，Gymnasium/MuJoCo 物理在 CPU，FCEUX 2.5.0 为独立本机程序。仅用已有 MIT Pong、独立 Xvfb、私有窗口与测试存档副本。没有游戏内存读取、ROM 下载或打包。未测 Ubuntu 20.04 和 24.04。Isaac Lab 与 Newton 缺独立解释器，单列阻塞。

## 复现路径

- 本机已装示范环境可用 `bash verification/zip-cuda-check/emulator.sh` 启动副本。只在自己的终端使用启动器提示的显示环境，再运行 `bash start.sh`。换机须用自己有权使用的程序和存档。查阅仓库的窗口说明，重新测量起始帧和矩形，切勿套用他人的目标身份。
- 点项目菜单、新增專案、空白圖，設定种子 7。拖入 FlowRLEnv，选 window，在“窗口与画面”按 PID 选目标。实时预览、单帧检查、启用控制。示范副本通过界面逐一发送 period、comma、backslash、p、backslash，核对 4522，再紧急释放。裁剪 (16,30,480,376)，窗口灰度缩放 84×84，除 255。测量 (24,264,16,16)，结束 (432,38,16,18)，阈值 0.05。单帧键 backslash、复位键 p、计数框 (6,412,48,14)。先校准 10 帧，再逐项试动作和复位，每次训练决策验证 30 帧。
- 拖线接 Start、环境、奖励、FlowRLRun。空白 SequentialModel 逐层建 Conv2d(1→4,6,6)、ReLU、Flatten、Linear(784→16)、ReLU。两次调用共享网络，经 GRU(16,4 步截断) 到两个头。按 `tests/gui_external_round2.py` 的可见手势搭建逐项 PPO，预测器输入 16 个特征与标量动作，目标来自下一帧并 Detach，权重 0.2。RLSample 8 步，RLOptimize 用 Adam、学习率 0.001、裁剪 1、重复两次。FlowRLRun 选 full。预览通过再训练。
- 图表页“匯入...”可用 `examples/round2/Round2_Blind.json`，导出前已解绑。关闭模拟器也可导入 `Round2_Offline.json`，在仓库根运行，配套文件在 `Window_Batch/`，无需重授权。右键 Memory 到 ValueHead 的线，点“截斷梯度 · RLDetach”，运行后删除新增节点并重新连线。看“运行结果与梯度”。回到在线图先检查固定批已清空，重绑、重校准，评估用 `examples/round2/Round2_Blind.pt`。
- `Round2_Camera` 是从 FC 项目另存的相机变体。`Round2_Processes` 是第二份独立空图两进程 MuJoCo。早期 `Round2_Parallel` 从 CartPole 切换后又导出 `Parallel_MuJoCo_4.json`，两份图内部标题都为 Round2_Parallel，请分工作区导入。四进程图只能配本轮重训的同名 pt。详细 SHA256 在 `final/checkpoints.txt`。

## 证据约定

`explore/` 为首次试用和并行对照，`device/` 为开发空图。独立复查图见 `blind/`、`offline/`、`rebind/`，入口 index-BGWnGmXW.js。最新复核另列。截图均在 1920×1080，普通拖拽，无强制点击。操作控制使用浏览器可见控件。只有超时、断连、失焦故障注入使用隔离的子进程夹具。各行缩写运行号为 `runs/` 内唯一后缀；完整 ID 见同名截图旁的 txt 或报告。保留现场路径仅作排查，导出的项目没有这些绝对路径。日志不含授权，未把任何显示凭证装箱。

## 并行与进程边界

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|P4.2-G1|空图找 workers 并选 process|串行仍默认，进程数可见|仅 SerialEnv，TorchRL 有 ParallelEnv|flowrl/config.py、flowrl/rollout.py、codefy/nodes/flowrl_nodes.py|保留 serial，process 选择 spawn，含单进程；短任务提示启动成本|CPU 物理、CUDA 策略|explore/01-parallel-missing.png、05-choose-workers.png、workers-red.txt|通过|
|G2|2 个 CartPole，预览、训练|环境并行、推理批量|ParallelEnv 代理缺失属性，误触窗口钩子|Sampler.collect 仅对本地环境探测|2 步预览；两个 worker 61743、61744，64 步，loss 4.285047|CPU、CUDA|workers-proxy.txt、explore/06、07，4351d178|通过|
|G3|保存、续训、独立评估、停止|恢复更新位置，评估换种子，取消无半成品|原未开放选择|同 G1|更新 1 后续采 64 步，评估恢复 2、16 步，停止为 cancelled 且无 latest.pt|CPU、CUDA|explore/09–11，c45d6209、d3d401f9、131145b0|通过|
|G4|InvertedPendulum-v5 改为 1、2、4，串行与进程对照|相同训练种子、初值、步数下逐环境张量及权重一致|多进程控制周期依赖不可序列化对象|make_env 由规格实例取 dt，Sampler.reset 记录实际 PID 与种子|16、32、64 步；1、2、4 个子进程；3 对全部采样张量和末权重最大差 0|CPU、CUDA|explore/n*、workers.json、tests/audit_external.py|通过|
|G5|等待部分环境提前结束|仅 done 对应轨迹清记忆|需查真实批次|独立验证|四环境索引 3、5、7、9、12、14 部分复位；初值与六次复位合计 10 个零输入。其他窗口的 next、GRU、步号与回合号精确连续|CPU 核对 CUDA 产物|workers.json、ab43fc33/batch.pt|通过|
|G6|旧权重评估和严格续训，再重训恢复|语义不齐应提示并阻止严格续训|早期文件缺 semantics|flowrl/checkpoint.py，新 UI 同图重训|旧 eval 有警告，续训明确拒绝。重训 64 步，PID 78183–78186，loss 1.594993；严格续训 64 步 1.322011|CPU、CUDA|final/02–04、6a48e4d1、5040ac35|通过|
|G7|另一个空项目再建 GRU 与 PPO|保留入口、种子、批量轴|切项目有未保存页，系统要求确认|返回保存再切换|新图 2 环境 32 步、PID 79581 与 79582、种子 7 与 881585298；loss 1.089358，重载评估 16 步|CPU、CUDA|final/safe-switch.png、07、08、11，65705f67、2f66a7aa|通过|
|I1|显式图选 Isaac|桥移交可表达子集，禁止回退|原有显式图统一拒绝|codefy/_bridge.py、codefy/isaac_job.py、FlowRLRun 和 runner|以 Graph.plan 重建 Ref 和 Op，一实例一个对象；共享身份、状态 9 维和优化顺序相同；无脚本 WeightedReward 可传|CPU 夹具|explore/03、04，bridge-red.txt、bridge-optimizer.txt|通过|
|I2|在桥传入不可表达脚本、取消、超时、错误输入|启动前指出节点，进程异常回传|原未传显式图|同 I1|outer/internal_fn 在启动前拒绝；0.25 秒超时及取消夹具，真实子进程用独立解释器运行 Gym、恢复、报告 missing-obs|CPU 夹具|tests/test_external_workers.py、final/regression.txt|通过|
|I3|新空图设 Isaac-Cartpole 两环境，改回 Gym|真实设备探测、部分及整批复位、末帧、更新及重评|缺独立 Isaac Lab、Warp 和 Newton|保留解释器边界、明确提示配置|doctor、probe、verify --isaac 均不可运行；实际提示 FLOWRL_ISAAC_PYTHON，改回 CartPole 预览成功|未取得 Isaac 设备|isaac-runtime.txt、isaac-main.txt、final/09、10|阻塞|

Isaac 传输白名单见 `codefy/_bridge.py`。支持现有向量输入、RLLayer、RLCall、拼接、截断、显式状态、GRU/LSTM、采样、Clip、概率、GAE、数学、合并、参数选择和优化。外部 Python、原生模型对象与未列算子不跨此显式图进程边界。完整权重通过用户选定的检查点由工作进程按原有恢复逻辑读取。可用 FLOWRL_ISAAC_TIMEOUT 指定进程超时秒数。并行环境的 Python observation_fn 需保留 serial。串行仍适合短批。

## 外部窗口与固定批

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|P4.2-F1|新增專案，右下角拖出环境连线|属性栏展开，端口可点|本组复测已有修复|复用原生画布交互|空图 0 节点，1 倍视图端口中心 (1233.8,903.9)，hit，运行后共 31 节点 44 线|1920×1080|blind/Round2_Blind-blank.png、23-connected.json|通过|
|F2|选择、校准、触发七种动作并复位|焦点检查、每帧可见、释放明确|无|复用窗口编辑器|512×470 RGB uint8 → 1×84×84；UP_A、NOOP、DOWN_A、UP、DOWN、A、B 均释放，回 4522|独立 X11|blind/03–21|通过|
|F3|建立可编辑 CNN、GRU、两个头、展开 PPO、下一帧预测|同一网络两次调用，目标端截断|无|原生 SequentialModel、RLNetwork、RLCall、RLDetach|14,764 可训练参数；36 条实际取值连接全在导出图中，另两条模型引用及六条外层声明；目标输出梯度 None|CUDA|blind/24–29、wiring.json、f82c02a7|通过|
|F4|初始预览、训练、停止|同策略收 8 步，重复优化两次，中断不提交|高压断连时主动拒绝训练|重新授权继续，保留保护|4523–4762 计数逐帧连续，逐步与序列 GRU 差 0，价值最大差 1.49e−8，首概率比误差 1.19e−7；取消无 latest.pt|CUDA|blind/heartbeat-disconnect.png、30-stop-*.png，c68b3c7f、3df97b18|通过|
|F5|保存解绑、关页重开、严格评估|无自动控制权限，不改检查点|无|新页面重新选择校准|恢复更新 1，8 步全 DOWN，环境代理和 0.0194566，未完成一局|CUDA|blind/31、32，ed3314d4|通过|
|F6|关闭模拟器与原服务，去掉 DISPLAY，固定批做前向、反向、正常更新|环境调用 0，仅副本可更新|原本固定批仍需环境；由主线修复|flowrl/runner.py、checkpoint.py 和 FlowRLRun|首损失同为 0.093772218；forward、zero_grad→backward→clip、再加 step 三种顺序，环境步数 0，源存档哈希不变|CUDA|blind/offline.txt、offline/01–03、immutable.json，b3bb4651、43ab8c45、eee6a9d0|通过|
|F7|同一批右键切断 GRU 到 ValueHead 再接回|首次变化在价值分支反向，首损失、策略梯度和价值头不变|无|原生插入 RLDetach 再删除重连|价值到 CNN、GRU 0.193117、0.220478 → None → 原值；价值头 0.480140，策略到 CNN 0.086878 不变|CUDA|offline/17、34–36，ca801e9f、8b8e37c7|通过|
|F8|用真实 ID 独立计算 GAE、GRU、四项损失和 Adam|每参数、分项路径、裁剪、写入和矩最大差 ≤1e−5|无|tests/replay_external.py|4 组共 8 次 Adam；最大差 2.38419e−7。第二次损失 0.08690824 → 0.08731642 → 原值，切线后 CNN 和 GRU 权重最大差 0.003997 与 0.004000，接回五组权重全部差 0|CPU 对照 CUDA|offline/replay.json、wiring.json|通过|
|F9|固定批改辅助权重 0.2→0.05 并恢复，再改区域权重 0.3→0.1 并恢复|仅改辅助时奖励不动；改变区域权重用原始信号重算|无|同一项目设置|辅助权重改后第二损失 0.04160786，均奖仍 0.108396；区域权重改后均奖 0.037696，恢复回 0.108396 与 0.08690824|CUDA|offline/37–40，1884cf41、b3811455、baff2b5a|通过|
|F10|切换到新 PID 再授权评估|相同动作和分数，不能接管旧目标|原进程已关闭|重选、校准、评估|新 PID 70835 仍全 DOWN，8 步环境代理和 0.0194566|CUDA|rebind/41、42，6f34e045|通过|
|F11|另存项目并换 MuJoCo camera|错误通道拒绝，用户改图和奖励后可训练|保留旧权重结构时明确指出 RGB 与 Conv2d 输入不合|改样例 3×64×64，输入通道 3、线性输入 400，奖励改为环境奖励加负平方误差与终止惩罚|分布随动作规格 Categorical → TanhNormal，8 步含一次超时，loss 1.116195，重开评估均回报 3.992491|MuJoCo CPU、EGL、CUDA|rebind/43-incompatible-dialog.txt、44–47、final/05，7c9e0080、634731d4|通过|
|F12|重新导入便携离线图|免显示设备，结果相同|无|使用相对路径配套 initial 和 batch|0 环境步，第二损失 0.08690824|CUDA|final/06，93694238|通过|

`tests/replay_external.py` 用 PyTorch 卷积、门方程与逐步递推 GAE，从 plan 解析参数身份，行为动作取自原始实测，不调用图执行器。按 4 步截断。结果中的 index 为扁平索引。分项按未加权项比较，实际梯度按加权总和比较。重放使用已记录像素与动作，不是重新训练。

## 隔离、吞吐和策略质量

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|F13|先两个再四个独立程序，同时反向动作、只复位首窗|唯一授权、相同动作相同图、不同动作不同图|内存紧张时第二台校准帧不连续，正确拒绝|关闭冗余试验后新建私有会话，不放宽校验|每实例独立 PID、显示、窗口、存档副本、服务端、浏览器与心跳。四台产生两组哈希，首窗复位其余均未变|本机 4 个 Xvfb|isolated/window-2/calibration-fail.png、window-controls/opposite-*.json、window-*/fixture.json|通过|
|F14|单台失焦、进程冻结、紧急释放|故障台禁用动作，另一台正常|测试夹具最初找不到本地 xdotool|tests/gui_window_trials.py 限私有子显示焦点，不发按键|三项均报告中断，另一台每次连续前进 30 帧。恢复焦点或进程后重新授权并复位，原起点哈希相同|独立 X11|window-controls/focus.json、timeout.json、stop.json 及 window-4/fault-*|通过|
|F15|120 帧动作期间刷新浏览器、关闭单个模拟器、重启|失去授权，错误动作不进入采样|关闭连接后需重新选择|原有窗口租约|重载后触发按钮禁用，重校准成功；退出报 X11 断开，新启动 PID 76428 后重做 4 台对照。异常试验是手动验证，不提交样本|独立 X11|window-controls/offline.json、exit.json、window-restarted/、blind/heartbeat-disconnect.png|通过|
|F16|尝试单训练器同时采四个外部窗口|须隔离控制，禁止重用单一授权|每服务只包装一个 WindowEnv，尚无多租约聚合|保留 num_envs=1 和 workers 参数保护|未实现外部多窗口联合 PPO，四台仅独立控制与固定轨迹回放|X11|flowrl/config.py、tests/test_external_workers.py|阻塞|
|P4.3-T1|同一 FC 图预览、预热、再测三次 8 步|帧号、动作与奖励完全一致|一次高负载连接过期，废弃整次，保留失败记录|重授权后重新预热，未修改速度默认值|GUI 1.4943±0.0008 决策/秒，44.83 帧/秒，采样 1.9578±0.0051；更新 39.60±3.02 ms/批|CUDA、X11|blind/hot-*、timing.json、file-times.txt|通过|
|T2|固定总数、每窗数和墙钟交叉比较|复用同批策略动作，逐帧与视觉奖励不变|无|独立 UI 采集测试|固定总数下 1/2/4 窗口 1.133/2.203/4.177 决策/秒；奖励最大差 3.87e−9 以内|CPU、X11|window-controls/frozen-*.json、window-summary.json|通过|
|T3|窗口快捷键 equal，再 minus 恢复|K=30 不变、图像与代理不变|无|复用手动按键|普通 505.13±19.18 ms、加速 411.23±12.27 ms、恢复 499.88±4.08 ms；裁剪像素哈希、逐帧序列与奖励相等|FCEUX|isolated/speed.json、paired/speed-*、window-summary.json|通过|
|P4.4-Q1|先看固定截图上的 PLAYER2|识别一次从零到一的变化，拒绝误称胜负|局部亮度易受遮挡|保留视觉代理，独立人工标注|4822 仍为 0，4852 首次看到 1；8 张手标图中 5 张变化、3 张未变，查准率及召回率均 1，来自同一次失球|可见窗口|isolated/labels/manual.json、对应帧 PNG|通过|
|Q2|球拍、背景闪烁、计数器、读档、分区遮挡负例|排除非得分变化|遮挡计分区触发假阳性|tests/audit_window_quality.py 纯数值扰动，未改游戏|前四例差 0；计分区白块差 0.697 超过 0.05 阈值。球拍会改变亮度奖励|CPU 参考|window-summary.json 中 artificial|失败|
|Q3|确认本方得分、真实终局|需多个独立真实正例|仅对方一次得分，之后游戏仍继续|无|不报告胜率；本轮结束条件表示人工切回合|X11|isolated/labels/4852.png、5002.png|阻塞|
|Q4|独立环境，同开局对比不动、固定、随机、前后权重|冻结所有训练产物，统一决策限额|无|只读 PyTorch 前向，浏览器触发可见动作|两个留出球拍位置共 10 段，全部 8 步未结束，策略前后均 DOWN，代理差 0|CPU 独立评估、X11|isolated/quality/episodes.json、artifacts.json、window-summary.json|通过|
|Q5|FC 三个训练种子与十个开局|需独立留出局面|只做单种子与两个开局的短测|无|样本不足以检验改善|未测|isolated/quality/|未测|

### 如何读计时

`hot-0` 为本组预热，`hot-1..3` 为均值与样本标准差，观察区间从点击执行到按钮重新可用。首次开进程、模型创建与浏览器启动不并入预热结果。独立低负载组里平均 5.354 秒/批，8 步采集阶段 4.086 秒，含样本摘要及 full 初值与批次写入。单次外部动作是主要等待。下表列每批逐步 P50、P95 再取三批算术平均，单位 ms。采集内部分项存在重叠，不能相加。

|字段|P50|P95|
|---|---:|---:|
|同步单步|503.80|508.82|
|末帧抓取|0.244|0.477|
|图像处理|1.650|2.213|
|主机到设备|0.222|0.274|
|主机侧推理|2.150|4.109|
|发送前数据龄|9.917|14.031|

每批输入传输 225,920 字节。X11 到设备的 transfer_ms 先执行 torch.cuda.synchronize；推理计至主机读取动作有限性检查结果，更新为整批实际等待时间，包括同步取回的梯度诊断，不解读为纯 GPU 核耗时。三批观察的进程显存峰值均值 101.94 MiB，RSS 峰值约 1,827 MiB。每批复位一次，240 次可见帧计数连续，无重复和跳帧。文件系统下 `latest.pt` 临时文件创建至最后写入约 2/1/1 ms，粒度约 1 ms，仅估计写入窗口，未采集序列化前准备和刷盘完成耗时。高压触发心跳失效的一批没有权重，单列失败，全套复测未混入该批。

多窗口以同份采样的动作前缀作为固定输入，逐帧检查相同画面和代理奖励，计时包括真实 UI 点击、等待与画面核对。每项预热一次后重复三次。表中有效决策每秒，乘 30 得有效帧每秒。总数固定 4，每窗固定 2，墙钟固定 1.75 秒。墙钟以整组窗口都完成为界，未完成的尾批不计入分子，完成时间仍记录。每轮先复位再计时，复位单列。每窗任务很短，墙钟仅够整组完成一次，不能外推。

|窗口|总样本固定|每窗固定|墙钟固定|固定总数 P50/P95 动作 ms|固定总数复位秒|
|---|---:|---:|---:|---:|---:|
|1|1.133±0.007|1.138±0.003|0.571|498/506|0.372|
|2|2.203±0.023|2.215±0.002|1.143|506/581|0.398|
|4|4.177±0.009|4.190±0.016|2.286|501/515|0.328|

`window-controls/w*` 是不同的手动 UP、DOWN 对照，`frozen-*` 才是回放实际策略前缀的可比数据。没有把独立采样数字代作训练吞吐。同步速度单测的每一阶段都是一次预热加三轮，每轮两次动作。只对画面裁剪区比较哈希，计数区逐帧单独核对；未改默认键和动作帧数。

### 评估限制与回归

原始环境量是裁剪 RGB 的绝对变化均值除 255，代理奖励为此量乘 0.5，加局部球拍亮度乘 0.3，触发区域差阈值时减一。变化可能来自球拍自己。独立进程以首次训练未用的向上或向下 30 帧作为预置动作，重新清空评估记忆。每条 8×30 帧约 4 秒游戏时间，UI 墙钟约 9.5 秒。表中仅给定长片段的代理和，完整回报均缺失。

|预置|不动|恒 UP|随机|初值|训练后|
|---|---:|---:|---:|---:|---:|
|UP|0.004324|0.008928|0.013951|0.181817|0.181817|
|DOWN|0.004324|0.183423|0.521007|0.007321|0.007321|

UP 与 DOWN 映射的裁剪哈希不同。贪心全 DOWN 时分布熵仍约 1.934 → 1.934 nat，接近七类均匀熵 1.946。一次短批更新没有改变最大概率类别。单次失球之后游戏继续，不能把代理终止称为游戏结束。建议增加不同开局的双方计分和终局人工标注、遮挡拒识，确认真实奖励后再扩大试验。

```bash
E=evidence/round2/external
.venv/bin/python tests/replay_external.py "$E"/runs/*-{f82c02a7,eee6a9d0,ca801e9f,8b8e37c7} --out /tmp/flowrl-replay.json
.venv/bin/python tests/audit_window_quality.py "$E"
OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/test_external_workers.py tests/test_external.py tests/test_window.py tests/test_isaac.py
```

回归结果在 `final/regression.txt`，36 通过、1 跳过、5 子测试通过。跳过的是真实 Isaac。独立 GUI 测试需另配 Playwright、Chromium 和授权的本机模拟器。夹具仅在专用测试显示上用 xdotool 选择焦点，所有模拟器按键均点 FlowRL 可见按钮。

## 独立重建与构建标识

多次重建具有不同的模型 ID 和实际初始权重，数值对照始终限定在同一项目、同一固定批。吞吐、配对录像评估、旧失败和早期兼容性测试保留原构建标识。最后交付构建的独立空图见 `signed/`，下表将它与旧构建、已导出图的兼容性复查分开。

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|R1|index-BZC5C79X.js 下从新目录、新浏览器再建 Round2_Release|从零独立搭建，不能载入第一组图|无|复用平台|新 PID 80267，31 节点 44 线，8 步 2 次 Adam，取消无半成品，保存解绑和重开通过|X11、CUDA|release/01–32、74a04bea、774abe8b|通过|
|R2|退出 80267、无 DISPLAY 新进程上断开价值梯度再恢复|相同初损失 0.09968820，分歧先出现在反向|无|与 F7 同步骤|价值至 CNN、GRU 0.453753、0.236712 → None → 原值，价值头 0.481554 不变。二次损失 0.08617365 → 0.08906011 → 原值，独立最大差 2.124e−7 以内|CPU、CUDA|release/33–36、replay.json、wiring.json|通过|
|R3|更换到 85564，再授权评估|不同窗口，同一检查点|无|按可见窗口重新绑定|重开和重绑均 8 步 NOOP，未结束的环境代理和均为 0.00822880，5 个模块兼容，未改原训练存档|X11、CUDA|release/37–38、immutable.json、ee206a78、04dcfa99|通过|
|R4|index-DHmxQIZd.js 新工作区，导入上一轮 Round2_Release，指定配套 batch，NextMSE 改 mean 再恢复 mse|错误应定位到上游 NextMSE 而非下游求和，复原后同值|旧版多层异常起点不清|复用最新上游定位|无 DISPLAY；0 环境步，错误明确指出 mean 不接受 b，实际跳至 NextMSE · 7edd1a.out。修复前后损失 0.0861736536|CUDA|last/01–04、25b97437、fdb760a0、c2257a50|通过|
|R5|最终 index-DHmxQIZd.js 在全新工作区和全新浏览器创建 Round2_Final_FC|不导入任何图，右下角真实拖线，从选窗到预览|无|只用可见编辑器|PID 87764；1920×1080，属性栏展开，端口实际命中。0 节点起步，最终 31 节点、44 线，逐层前向验证通过，1 步预览|私有 X11、CUDA|signed/bundle.txt、Round2_Final_FC-blank.png、01–28，7264e648|通过|
|R6|8 步同策略 2 次更新，停止、保存、关页重开、再授权评估|检查实际设备与权重，取消不写入|无|普通用户操作|初始概率比误差 0、状态误差 0、价值最大差 7.45e−9；参数、输入、图像、梯度与损失全在 cuda:0。取消的批无最新权重，恢复更新 1 评估 8 步|4070 Ti|signed/29–32、9f0b6090、eed48d47、9515fe7a|通过|
|R7|本机结束 PID 87764，无 DISPLAY 的新后端中原图→截断→接回|相同权重、批次及 RNG，0 环境副作用、分支分离|无|右键插入 RLDetach，删除后真实拖线|首损失 0.0959857255，二次损失 0.0901839063 → 0.0916825160 → 原值。价值到 CNN 与 GRU 0.261479、0.220801 → None → 原值，价值头 0.472756 不变，策略对 CNN 与 GRU 0.069801、0.093873 不变。三次环境步 0|CUDA|signed/offline.txt、33–36、0961b9e6、2d2355bf、61733afe|通过|
|R8|独立重算四组最终批|按图中实际模块 ID 读权重，逐参数、每个路径、两次更新一致|无|tests/replay_external.py、tests/audit_external.py|最大绝对误差 5.961e−7 以内，所有 None 判断一致，接回参数逐元素相等|CPU 参考、CUDA 原始数据|signed/replay.json、wiring.json|通过|
|R9|重新开启新显示与 PID 90014，在原项目再校准、授权、评估|同一权重、同一映射、重新开始|无|选目标、恢复第 1 次更新|两次评估都全 DOWN，8 步环境变化量和 0.0194566121，未结束，无语义差异，原存档哈希未变|X11、CUDA|signed/37–38、immutable.json、validation.txt、2c1dcd97|通过|

最终图 `examples/round2/Round2_Final_FC.json` 绑定自己的窗口后再评估，配 `examples/round2/Round2_Final_FC.pt`。也可以从仓库根启动，单独导入 `Round2_Final_FC_Offline.json` 在没有模拟器时直接运行，使用 `evidence/round2/external/runs/20261226T142114Z-9f0b6090/` 下的配对初值和样本。在线图和离线副本的标题都为 Round2_Final_FC，建议分工作区打开。没有混合使用三个项目的训练权重。较早的 Round2_Release 也是同样的配对方式。

```bash
E=evidence/round2/external
.venv/bin/python tests/replay_external.py "$E"/runs/*-{9f0b6090,0961b9e6,2d2355bf,61733afe} --out /tmp/final-fc-replay.json
```
