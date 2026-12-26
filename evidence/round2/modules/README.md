# 第二轮记忆、参数选择与多分支验收

环境为 Ubuntu 22.04.5，RTX 4070 Ti 12 GB，PyTorch 2.11.0+cu128，TorchRL 0.14.1，TensorDict 0.14.3。原版本、锁定环境和首次失败见 `before/`。真实页面使用 Chromium 147、1920×1080，前端标识见 `memory/frontend.txt` 和 `maps/frontend.txt`。训练与回放用 cuda:0，MuJoCo 物理在 CPU。这里仅验证短批更新和评估，不代表收敛。

## 复跑方式

在仓库根目录，用两个全新的临时目录设置 `FLOWRL_CODEFY_DATA` 和 `CODEFYUI_PROJECTS_ROOT`，指定 `PORT=8151 MUJOCO_GL=egl bash start.sh`。等待启动后用已装 Playwright 和 Chromium 的 Python 跑下列脚本。每次换任务请使用新的目录。证据复算用项目虚拟环境，需 CUDA。

```bash
python tests/gui_round2_modules.py --task memory --out /tmp/round2-modules/memory
python tests/gui_round2_modules.py --task maps --out /tmp/round2-maps
python tests/gui_round2_modules.py --task actions --out /tmp/round2-actions
.venv/bin/python tests/check_round2_modules.py evidence/round2/modules/memory
.venv/bin/python tests/check_round2_modules.py evidence/round2/modules/maps
.venv/bin/python tests/check_round2_modules.py evidence/round2/modules/nested
.venv/bin/python -m pytest -qs tests/test_round2_modules.py tests/test_memory_graph.py
```

空白起点分别为 `memory/R2_GRU-blank.png`、`maps/R2_Maps-blank.png`。后续结构沿用同图另存。先连 Start → FlowRLEnv → FlowRLRun，在 RLInput 取 camera 像素与 cart 实测状态。Actor 和 Critic 送入 RLSample，batch 接 RLClip 和运行节点，RLSum 合并损失，RLOptimize.step 接回运行节点。两图使用同一训练循环。采样和更新均记录完整审计。实际手势见脚本和各自的 `walkthrough.log`，预期见 `predictions.txt`。运行图导出的 JSON 及训练产生的同名检查点放在 `examples/round2/`。R2_Goal、R2_MLP 在新工作区先通过 FlowRLTarget 上传同目录的 `goal_probe.csv`。R2_Maps 和 R2_Shared 默认使用 `examples/targets.csv`。

`comparison.json` 按实验记录各参数最大绝对误差与展平索引，`change_from_baseline` 是干预前后真实梯度和增量的最大绝对差。检查器读取导出图标签、初始权重、批次和更新快照，显式重算卷积、门控、时间截断、TanhNormal、反向 GAE、PPO 分项、逐参数梯度、裁剪、Adam 和动量。没有调用训练循环。不同策略仅在固定批对照模式比较，不生成可续训检查点。分支中间值比对的是实际跟踪记录可读的形状、类型、设备、样本值和均值，梯度和权重逐项比对。所有实验在原图固定种子下完成。恢复对照阈值为 1e-5。

## P1 记忆和参数选择

R2_GRU 是新图，LSTM、Fusion、Cell 均从各自上一步另存。四学习率配置直接从 Fusion 临时改线导出，文件 R2_Rates.json 内部标题依然是 R2_Fusion，导入后请另存。检查器复算了 16 组真实结果，最大绝对误差 1.79e-7。另有 25 个 CPU 数值测试。两步标量演示使用 CodefyUI 记录梯度，记录器显示 dtype 和大小，未显示设备，因此不计入 CUDA 训练覆盖。

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|P1-M01|空图 CNN → 双层 GRU → 双头，单选 GRU 后撤销|仅该组更新，首步损失不变|记忆无 model 输出，无法选择|codefy/nodes/canvas_nodes.py、flowrl/canvas.py model_ref 与 build|损失 1.161159，单选增量范数 0.030485，其余为 0|CUDA|before/memory-ports.png、before/after-ports.png、memory/R2_GRU-only、memory/R2_GRU-all|通过|
|P1-M02|删除 GRU 换为 12 维 LSTM，单选后恢复|只写 LSTM|同 M01|同 M01|增量 0.034614，其余为 0。损失 0.964543|CUDA|memory/replacement-clear.png、memory/R2_LSTM-only、memory/R2_LSTM-all|通过|
|P1-M03|冻结 GRU 后再解冻|CNN 仍接收梯度，冻结组无动量写入|原无 freeze|同 M01|冻结时 GRU 增量 0，CNN 策略梯度范数 0.040870，增量 0.017750。另用 Adam 衰减 0.15 连跑两次，GRU 和 LSTM 冻结参数及状态逐项相等|CUDA、CPU|memory/Frozen、memory/Thawed、tests/numerical.txt|通过|
|P1-M04|仅在 CNN → GRU 插入 Detach 后接回|CNN 断梯度，其他原始梯度不变|已有 Detach|沿用 RLDetach|CNN 增量 0，GRU、Actor、Critic 原始梯度最大差均 0。全局裁剪系数随总范数变动|CUDA|memory/Cut、memory/Rejoined、memory/comparison.json|通过|
|P1-M05|状态 → 2×8 GRU，相机 → 1×12 LSTM，同步选 CNN、GRU、Actor、LSTM 四组|单次前向反向，Critic 排除|原只支持组内同学习率|canvas_nodes.py RLParameters、canvas.py build 与 schedule|0.0001/0.0002/0.0003/0.0004 对应增量范数 0.001951、0.005362、0.001944、0.014383。Critic 为 0，Adam 状态逐项核对|CUDA|memory/R2_Rates.txt、memory/R2_Rates、memory/R2_SingleRate|通过|
|P1-M06|同一记忆参数两次调用，显式不同初态|参数身份唯一，状态隔离，禁止无状态调用|model_ref 不认识记忆|canvas.py model_ref、model|GRU 和 LSTM 均通过。矛盾学习率与重复同端口均被拒绝|CPU 单测|tests/before.txt、tests/numerical.txt|通过|
|P1-M07|双击 LSTM，分别接 HiddenInit、CellInit|显示实际层，h、c 可独立配置|旧卡片不可见门结构|前端 MemorySetup、flowrl/memory.py|h=−0.25，c=0.125。界面明示 LSTM 不支持逐门编辑|CUDA|memory/lstm-details.png、memory/R2_LSTM|通过|
|P1-M08|将 GRU 投影分成 r/z/n，手接门算子并折叠两层|与原生 Cell 逐项对齐|已有算子|沿用 RLGRUFields、RLMath|GRU 原始梯度最大差 3.73e-9，增量差 7.45e-9|CUDA|memory/cell-math.png、memory/GRU Gates-opened.png、memory/R2_Cell|通过|
|P1-M09|嵌套内仅换更新门 iz→ir→iz|门输出与梯度发生变化，恢复时还原|旧算子可用|沿用子图端口|GRU 输出均值 0.089214→0.080559→0.089214，原始梯度最大差 0.009328|CUDA|memory/GateChanged-edge.png、memory/GateChanged、memory/GateRestored|通过|
|P1-M10|两环境各 10 步、错时重置，GRU 段长 4 截断 2，LSTM 段长 5 截断 3|每步状态和连续分段可重算，独立轨迹不受干扰|状态初值需按调用隔离|memory.py、canvas.py Frame.compute|Fusion 在环境 0 第 4 步和环境 1 第 3、9 步重新初始化。扰动单个环境时另一环境变化为 0|CUDA、CPU|memory/R2_Fusion、memory/comparison.json、tests/numerical.txt|通过|
|P1-M11|同一评估切为 300、256+44、5×60|内部读取不触发逻辑重置|此前第 256 步就误重置|flowrl/rollout.py collect|动作、价值、隐藏状态、累计返回逐元素相等|CPU 单测|tests/before.txt、tests/numerical.txt|通过|
|P1-M12|禁用逻辑批间保留，比较 3+4 步非终止边界|自举和下次前向使用同一状态重置规则|原自举不识别下一逻辑起点|canvas.py bootstrap、rollout.py|两个环境的 next.state_value 与下一批首值匹配|CPU 单测|tests/test_round2_modules.py、tests/numerical.txt|通过|
|P1-M13|空图构造 x=[1,2]，按 h₂² 反传，切断 h₁ 后再跑|前向不变，首步输入梯度清零|已有能力|原生张量、PythonScript、BackwardOnce|两次均为 9，梯度 [6,6]→[0,6]|UI 未显示设备|actions/P2_ActionPaths-Actions.txt、actions/P2_ActionCut-Actions.txt、actions/P2_ActionCut-Loss.txt|通过|
|P1-M14|固定第 3 步截断，逐参数中心差分|远端梯度为零，本段仍有梯度|已有能力|沿用 Memory|双精度 GRU 最大差 2.00e-10，LSTM 4.80e-11|CPU 单测|tests/numerical.txt|通过|
|P1-M15|把末位改成 1e32 并标 padding|不支持的变长批在更新前拒绝|训练仅实现等长连续段|canvas.py update|mask、valid、collector.mask 三例均拒绝，优化器无状态，版本为 0|CPU 单测|tests/numerical.txt|通过|

## P2 单相机双裁剪与局部算子

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|P2-M01|从空图用层编辑器新建两个 4 通道、核与步幅均 4 的卷积，输出继续卷积|保留批次、时间与图像轴|首次预览拒绝任何非 [N,F] 输出|flowrl/canvas.py Frame.compute|原图重开即通过。新图两路输出各 [1,8,4,16,8]|CUDA|before/conv-error.txt、before/after-conv.txt、maps/conv-A.png、maps/R2_Maps/execution.json|通过|
|P2-M02|EncodeA 同时接 1×1 预测卷积，EncodeB 经 Detach 接 MSE，系数 0.15|局部预测损失只回传 A 与预测器|同 M01|同 M01|MSE 0.0997016，梯度范数 A 0.176214、B 无、预测器 0.315283|CUDA|maps/before-flatten.png、maps/comparison.json 的 R2_Maps.details.paths.out|通过|
|P2-M03|两个独立 CNN，固定批只选 A|B 无写入|原分支曾被错误截平|同 M01|A 增量范数 0.01399465，B 0，两支均无运行缓冲|CUDA|maps/SelectA、maps/SelectA.txt|通过|
|P2-M04|将 EncodeB 的 model 改接 ModelA|一份权重，两次调用独立|M01|flowrl/canvas.py model_ref 与 model|A、B 输出均值 0.011370 与 0.010827，按参数身份验证 Adam 无重复|CUDA|maps/R2_Shared、maps/R2_Shared-eval|通过|
|P2-M05|A 裁剪起点 0→4→0|仅 A 分支输入改变，恢复梯度|无新增失败|沿用 RLCrop|A 均值 0.011371→0.013346，B 0.050292 不变|CUDA|maps/AChanged、maps/ARestored|通过|
|P2-M06|B 裁剪起点 32→28→32|仅 B 分支输入改变，恢复梯度|无新增失败|沿用 RLCrop|B 均值 0.050292→0.050025，A 0.011371 不变|CUDA|maps/BChanged、maps/BRestored|通过|
|P2-M07|PythonScript 返回 a+2b、3a−b，分别输入 TailA、TailB，交换两输入再恢复|输入均值不变，两个输出都改变|M01|flowrl/canvas.py RLFunction|均值 0.111955、−0.016180 → 0.073034、0.139505，恢复后损失 1.706390|CUDA|maps/local-python.png、maps/Swapped、maps/Original|通过|
|P2-M08|拼接当前状态和目标，并接两种记忆。删除记忆改接 20 维 Tanh|沿用损失和优化器，能独立评估|无新增失败|沿用 RLJoin、RLLayer|R2_MLP 无记忆，训练损失 1.058729，第 7 步重置，CSV 也从头读取|CUDA|maps/R2_MLP、maps/R2_MLP-eval|通过|
|P2-M09|固定批调整跟踪系数 0.2→0.75→0.2|决策与局部误差不变|无新增失败|沿用 FlowRLTracking|Actor 均值 −0.053747 不变，总损失 1.706390→1.702579→1.706390|CUDA|maps/RewardChanged、maps/RewardRestored|通过|
|P2-M10|目标到策略的系数 1→0→1|仅策略输入改变，目标和奖励保留|原 CSV 前 0.28 秒目标全零，无法区别|增加 examples/round2/goal_probe.csv，界面上传|8 个不同目标逐项一致。Actor 均值 −0.054304→−0.053736→−0.054304，原全零对照无变化|CUDA|maps/csv.png、maps/R2_Goal、maps/ZeroGoal、maps/ResetGoal|通过|
|P2-M11|特征图沿通道拼接，再变为 token|批次与时间不变，压平时间应报错|统一输出维数检查|flowrl/canvas.py、codefy/nodes/canvas_nodes.py|[2,5,10,8,4] 和 [2,5,32,5]，错误压平被拒绝|CPU 单测|tests/numerical.txt、tests/test_round2_modules.py 中 test_feature_maps_and_script_shapes|通过|
|P2-M12|同一 BatchNorm 和 Dropout 模型重复用于采样、学习、评估|三相前向一致，缓冲不写入，学习仍可反传|已有 eval 行为|沿用 PyTorch eval|输出逐位相等，参数和运行缓冲逐项相同，输入梯度非零|CPU 单测|tests/numerical.txt、tests/test_round2_modules.py|通过|

17 项 P2 独立复算最大误差 2.38e-7。首次独立检查器未匹配实际 cuDNN 卷积精度，某个 Adam 参数增量偏差 1.011e-5，见 `tests/map-roundoff.txt`。检查器按运行报告采用 IEEE FP32 后通过，未放宽阈值。R2_MLP 的第 7 步开启新回合，所以外部时钟按实际 step_id 回到 0。两处均保留原训练数据。自动布局曾让两张未接线卡片重合，使用工具栏「排版全部」后继续。

## 补测两层嵌套与 Python 异常

子图修复后的前端标识为 `index-BZC5C79X.js`，见 `nested/frontend.txt`。上游错误定位修复使用 `index-DHmxQIZd.js`，见 `scripts/retry/fixed-frontend.txt`。受影响操作在同一工作区的独立副本上重试。最初的未接线副本被编辑器拒绝，已向两个实例都接入向量。切换输出后保存的状态区间随实例顺序改变，检查器依照各自批次中的 `spec.state` 和完整实例路径定位 h、c，检查无重叠及遗漏，再逐项比较。

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|P2-M13|复制 GRU Cell 并分别命名 Active 与 Dormant，关闭重开、评估|两个实例共用定义，别名保留|重开两者均变回 GRU Cell，子图序列化丢失别名|CodefyUI 前端子图序列化|重开后两处独立别名均在，实际路径 5eb6d5/cc4cf6|CUDA|nested/renamed.png、nested/R2_Nested-reopened.png、nested/labels-arranged.png、nested/R2_Instances.json|通过|
|P2-M14|子图内将 UpdateIn 从 add 改为 subtract 并 Ctrl+Z，改接另一实例的 y 后保存重开|仅路径变化，参数和梯度仍一致|最初检查器假设状态打包顺序固定|tests/check_round2_modules.py|路径改为 c05b45/cc4cf6，独立重算两组最大差均为 1.19e-7|CUDA|nested/changed.png、nested/undone.png、nested/R2_Rerouted、nested/comparison.json|通过|
|P2-M15|在 Active → GRU Gates 删除暴露输出的 NextHidden，并撤销|指明受影响端口和两个调用实例|原无提示，返回时确实断线|前端 store/tabStore.ts|右键和键盘均指出 out、Active、Dormant、GRU Gates 和撤销方式|浏览器|nested/delete-port.png、nested/delete-on-exit.png、nested/warning-menu.png、nested/warning-key.png|通过|
|P2-M16|R2_GRU 副本在 CNN 后接二元函数，断开 b|报告函数位置和输入形状|原错误缺输入摘要|flowrl/canvas.py RLFunction|预览失败时明确缺 b，实测输入 [2,16]|CUDA|scripts/First、scripts/missing-b.txt|通过|
|P2-M17|清空 Python 再补回|显示缺实现并拒绝执行|原生编辑器已有标记|沿用 PythonScript|Duo 显示尚未输入代码，指出缺少 run，补回后预览成功|UI、CUDA|scripts/empty-retry.txt、scripts/Restored|通过|
|P2-M18|重开 R2_Script，清空 Duo，点下游运行结果再点定位报错节点|看到本次上游异常并选中出错节点，补回代码后恢复|上游失败时下游没有结果，原来只提示结果过期|前端 RunResults.tsx 等|弹窗显示缺少 run，点击后选中 Duo 并打开编辑器。补回原函数后重新预览，1531 个可训练参数，首样本与原结果相同|浏览器、CUDA|scripts/empty-fn.txt、scripts/retry/upstream.txt、scripts/retry/located.png、scripts/retry/Recovered.txt|通过|

`trial/` 仅保留早期调试记录，不计入正式验收。P1、P2 的主图均从空白画布搭建，子图补测与脚本异常用这些图的副本，没有在最后一次前端修复后重建整个实验。对真实训练只主张以上短批覆盖。
