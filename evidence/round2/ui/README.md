# 普通屏幕与运行追踪验收

本目录记录第二轮前端实测。空画布在独立的 8152 服务运行，使用 Chromium 147、Ubuntu 22.04.5、RTX 4070 Ti、Python 3.12.11 和 PyTorch 2.11.0+cu128。浏览器通过可见控件、真实鼠标和键盘操作，读取 DOM 测量端口，不改 React 状态。交付构建入口为 `index-DHmxQIZd.js`，见 `release/entry.sha256`。未访问用户已有项目。

## 构建与证据版本

- `release/` 是交付构建，修复 P2-M18 后重新测量两屏与矩阵。在同一个空白临时数据目录分别用全新浏览器从“空白图”建立 Regular1366 和 Regular1920，使用独立文件和运行目录。其余步骤同 gui_regular.py。前端实测 30 个测试文件 1067 项通过，见 `release/upstream-all.log`。运行结果页只沿本次提交的输入线查找最近失败节点，图已改动时禁用跨节点推断。
- `final/` 来自上一版 `index-BZC5C79X.js`，含新工作区两屏独立建图、端口命中矩阵与旧导出图的形状错误定位复测。子图别名和边界端口删除测试由另一独立浏览器会话执行。
- 其余目录保留开发过程。原始构建见 `baseline.log`。`index-BGWnGmXW.js` 完成同批损失对比、断梯度与早期普通屏测试后，嵌套子图测试发现改名丢失、删除输出缺少提示，触发下一次重建。
- `final/alias-all.log` 记录当时 30 个测试文件、1066 项通过。`final/alias-build.log` 记录 483 处对比度检查、TypeScript 及生产构建。为限制内存，中止并关闭一次并行启动的矩阵服务，过程保存在 `final/interrupted-grid`，不纳入统计。

## 重建与复查

1. 在隔离项目里新建空图。将 Start 接到 FlowRLEnv，选择 `FlowRL-CameraPendulum-v0`，设置 `cart` 和 `camera`，每五步截断。将环境接到 FlowRLRun。
2. 从 RLInput.pixels 接到卷积层，再接两层 GRU。宽度 8、截断长度 2、子序列 4。右键打开节点详情，查看逐层结构，用“封装并进入子图”进入真实可编辑的实例。可选状态线需在封装前连接。
3. 分出 Actor、Critic，接 RLSample 和 RLClip。向 RLSum 接策略、价值、熵和下一步预测误差。预测头为宽度 2 的线性层，误差用 RLMath.mse 对照 RLInput.next。用 RLOptimize 完成更新。奖励通过 FlowRLReward 使用环境奖励加第 0 维变化乘 −0.5。每批 8 步，1 次更新，启用 full。
4. 先保存，再执行。用“追踪与对比”载入该次 report.json，筛选 learn、版本 0、环境 0、时间 2、端口 .y。点结果进入子图。奖励页试算 base 1 改 2，应用后按 Ctrl+Z。关闭图表标签页、重开并用 latest.pt 评估 8 步。
5. 便携图及对应检查点在 `examples/round2/Regular1366` 和 `Regular1920`，扩展名分别为 .json 和 .pt。历史截图及日志中的本机绝对路径只用于核对。新机器请选择本机实际路径。固定批复算使用同目录的 batch.pt 和 initial.pt。

在已安装 Playwright 和 Chromium 的解释器运行前两条命令。用全新的临时数据目录与项目目录，先启动 8152 的服务。第三条命令读取本目录已有的实测产物，以独立 PyTorch 公式从 CartPole 初值与输入批复算概率、GAE、PPO，再核对屏幕、训练及断线前后结果。

```bash
python tests/gui_regular.py --port 8152 --output /tmp/regular-check
python tests/gui_viewport.py --port 8152 --execute --output /tmp/screen-check
.venv/bin/python tests/check_regular.py evidence/round2/ui
.venv/bin/python tests/check_regular.py evidence/round2/ui/final --screens-only
.venv/bin/python tests/check_regular.py evidence/round2/ui/release --screens-only
```

## 验收表

路径以本目录为准。源码缩写均指 `vendor/CodefyUI/frontend/src` 内同名文件，测试文件位于仓库的 tests。

|编号|用户操作|预期变化与不变量|首次失败及原因|修改位置|复测实值|实际设备|证据路径|状态|
|---|---|---|---|---|---|---|---|---|
|P0.1d-旧|图表导入仓库旧图 01_preview，运行|旧 FlowRLPPO 继续工作且注明引擎|旧兼容路径可用|RunResults.tsx|legacy、TanhNormal、9283 参数，首步奖励 1|CUDA|release/legacy/run.png、report.json|通过|
|P0.2-评估|同一固定批检查点切在线评估，撤销|冲突配置整组清除，撤销还原|旧按钮只换模式，仍留 fixed_batch|RunResults.tsx|评估 8 步、strict，固定批空，三个标志均 false，撤销恢复批路径|Chromium|before/05-eval.json、after/21-eval.json、22-undo.json|通过|
|P0.2-续训|点击继续训练|切换配置，不发起执行|同上|RunResults.tsx|train、eval_steps 0、固定批空，指定最新检查点|Chromium|after/29-continue.json|通过|
|P1-入口|打开记忆卡片，封装并返回|保留层宽、状态和外部线|无入口，原生封装拒绝单个节点|RunSetup.tsx、NodeDetailModal.tsx、subgraph.ts、tabStore.ts|两层 GRU 封装后仍 20 条线，LSTM 可查看 h、c 和层结构|Chromium、CUDA|before/08-gru.png、subgraph-red.log、after/15-lstm.png 至 18-lstm.json、1366/inner.png|通过|
|P2-实例名|复制并分别重命名两个嵌套子图，保存后重开|实例名独立，定义与端口共享|顶层及内部序列化跳过实例名称，重载和刷新覆盖别名|subgraph.ts、utils/index.ts、tabStore.ts|Active 和 Dormant 在导出及重开后都保留|Chromium|alias-red.log、../modules/nested/R2_Instances.json、R2_Instances-reopened.png|通过|
|P2-删除端口|在嵌套子图删除 NextHidden 并撤销|显示受影响端口和当前嵌套路径上的实例|既有实现静默移除连线|tabStore.ts|右键菜单和键盘删除均收到提示，Ctrl+Z 恢复|Chromium|../modules/nested/warning-menu.png、warning-key.png|通过|
|P2-M18|清空 Python 并在下游查看结果|显示上游原始错误，点击跳转|旧面板只看 FlowRLRun，缺少结果时提示过期|RunResults.tsx|定位到 Duo，显示缺少 run，修正后预览成功。无关分支错误由隔离测试排除|Chromium|upstream-red.log、../modules/scripts/retry/upstream.png、located.png、Recovered.txt|通过|
|P3.1-版本|运行后改参数，再切回|过期结果禁用定位与应用|未记录提交快照|flowrlRun.ts、useGraphExecution.ts、RunResults.tsx|版本提示可见，重跑后恢复，布局变化由单测验证|Chromium|before/06-stale.png、after/23-stale.png、TraceExplorer.test.tsx|通过|
|P3.1-对比|同输入、初值、随机流下只改 RLSum.b 0.5→0.25→0.5|前序不变，首差可定位|原结果页不支持两次运行比对|TraceExplorer.tsx|前 26 条一致，learn v0 调用 1 的 out[0] 为 1.70923758→0.85115802→1.70923758。CPU 独立误差最大 2.385e−7 以内，权重差异 26→0|CUDA、CPU|after/25-compare.png、26-jump.png、28-equal.png、numeric.json|通过|
|P3.1-实例|筛选环境、时间、阶段和版本，点 GRU.y|到实际实例和端口|原记录无筛选和跳转|TraceExplorer.tsx、NodeDetailModal.tsx|两屏均定位到环境 0 时间 2，带 y 的实测值|Chromium、CUDA|release/1366/filtered.png、jump.png、release/1920/jump.png|通过|
|P3.1-梯度|在 Predict.out 到 Error.a 右键插入 RLDetach，选 Error 分项，再删节点接回|前向相同，预测支路梯度断开后恢复|既有断线支持，之前不能按损失筛选和识别原因|RunResults.tsx|同批三次环境步均 0，损失均 1.22159529。CNN、GRU、Predict 分项梯度从 0.0177551、0.181766、0.511789 变无路径，再恢复。Predict 更新量 0.00424263→0→0.00424263|CUDA|1920/cut-context.png、direct-grad.txt、cut-grad.txt、back-grad.txt|通过|
|P3.1-写入|读取以上三次的 latest.pt|权重和 Adam 状态在 FP32 限值内恢复|无|check_regular.py|断线后 CNN 323、GRU 701、Predict 18 个标量不同，两头均 0。恢复后 CNN 最大误差 3.7253e−9，Adam 一阶矩 2.7285e−12|CUDA、CPU|numeric.json 中 cut|通过|
|额外-逐位|逐位比较重连前后快照|检查是否连末位也相同|CNN 权重 [5,0,1,1] 末位有差异，原因未定|check_regular.py|记录独立的严格比较失败，未声称 CUDA 逐位确定|CUDA、CPU|numeric.json 中 restored|失败|
|P3.1-形状|预测宽度改 3，再改回 2|显示实值，原项目可复跑|错误嵌套，首次按钮指向外层 RLSum|gui_regular.py --shape|实际 [1,2,3] 与 [1,2,2] 不匹配，恢复后同图成功。原始跳转复测见下一行|CUDA|1920/shape-detail.png、shape-repaired.png|通过|
|P3.1-根因|重开本轮 1920 导出图，设 Predict.width 为 3 再改回 2|按钮跳到实际形状不合的端口|此前首个 UUID 属于外层 RLSum|flowrl/canvas.py Frame.get|按钮命中 Error.out，点击显示 out，恢复宽度后训练成功|CUDA|release/shape-retry/1920/shape-jump.png、shape-repaired.txt|通过|
|P3.4-小屏|1366×768 空图搭建、运行、保存、重开、评估|不调整浏览器尺寸|首次双击只选中节点，改用右键打开节点详情|gui_regular.py|15 节点、20 线、1549 参数，8 步训练，恢复第 1 次更新，8 步评估|CUDA|release/1366/Regular1366-blank.png、graph.png、train.txt、Regular1366-reopened.png、eval.txt|通过|
|P3.4-大屏|1920×1080 独立再建同结构|同上|无|gui_regular.py|15 节点、20 线，两屏首批损失均 1.22159529，恢复后评估 8 步|CUDA|release/1920/Regular1920-blank.png、train/、eval/|通过|
|P3.4-视口|两屏各 75%、100%、125% 画布缩放，右下角开属性栏、拉线、切面板、适配|六个阶段端口均可点，能真实预览|脚本首次漏填未命名导出提示|gui_viewport.py|36/36 命中，6 组每组两条实线且得到首个样本|Chromium、CUDA|matrix/、release/matrix-final/、release/matrix.log|通过|
|P3.4-复制|复制 Actor、撤销、重做、再撤销|副本避让已测量节点|原来固定偏移导致重叠|tabStore.ts|适配后原卡和副本分开，节点数 12→11→12→11，连线保持 14|Chromium|before/07-copy.png、after/32-fitcopy.png 至 35-revert.png|通过|
|P3.4-取消|从 goal 拖线中按 Esc|不生成新边|既有功能|无|仍为 11 节点、14 线|Chromium|after/36-cancel.png|通过|
|P3.4-停止|副本训练中改 b 为 0.125，点击停止|只影响下次运行，最近更新可留存|缺少生效时机提示|RunResults.tsx|提交 b=0.5，7 次更新共 224 步均保持，状态 cancelled，检查点已写|CUDA|1366/cancel-edit.png、cancel-edited.json、cancelled/|通过|
|P3.4-试算|同一样本 base 1→2，应用，再撤销|不发环境动作，写回可撤销|已有试算，不能应用|RunResults.tsx|两屏 1.00491→2.00491，原值 1，试算无请求。导出系数 2→1|Chromium|release/1920/trial.json、trial.png、applied.json、undo.json|通过|
|P3.4-配置|查看运行节点详情|看清采样量、优化、折扣和截断|配置分散|RunSetup.tsx|1 环境 × 8 步，优化 1 次，BPTT 2、子序列 4，按决策步折扣|Chromium|release/1366/setup.png|通过|

## 证据范围

- `before` 为初次失败，`after/01` 至 `14` 为开发中间复测，`after/15` 起及未加 `final/` 前缀的两个屏幕目录和 `matrix-final` 为上一次构建。第一次固定批运行后另一测试会话误切临时项目，从项目菜单切回 FirstP0 并重跑 `20b-recovered`。未把其他工作区输出混作本次结果。
- 追踪只比较能对齐且已采集的数值前缀，报告缺失、版本不符或数据截断均不说明完整张量一致。权重梯度按模块显示，未独立测量的单边贡献和分叉局部梯度未知。剪贴板避让依赖节点已测量。奖励应用目前只支持运行节点直连的顶层 FlowRLReward。封装后的内层 BPTT 参数需进入实例查看。LSTM 尚无逐门编辑。
- `final-tests.log` 记录 28 个测试文件、993 项通过。构建日志含 483 处对比度验证、TypeScript 和 Vite。这里未覆盖实物控制、FC 授权、所有错误类型、其他系统或长时间策略质量。对应项目见总验收表。
