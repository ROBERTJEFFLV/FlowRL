# 发布版独立验收

本次验收使用 `index-B69o34JR.js`。在仓库根目录可用 `sha256sum -c evidence/p0p4/fc/release/bundle.sha256` 核对。与此前的 Final 轮分开保存，项目及配套检查点为 `examples/p0p4/FC_Expanded_Release.{json,pt}` 和 `examples/p0p4/MuJoCo_Expanded_Release.{json,pt}`。导出图的内部名称仍为 FC_Expanded 和 MuJoCo_Expanded。请使用同轮检查点。

新建 CodefyUI 数据目录、工作区及浏览器上下文。独立 Xvfb、FCEUX 2.5.0 和本机 Pong 测试存档副本。通过 Playwright 现搭 29 个节点和 42 条边，沿用 [上一轮](../README.md) 的动作、奖励及网络。操作采用 tests/bench_fc_canvas.py 的搭建、截断与相机步骤。本轮先在 1920×1080 以 100% 缩放拖入右下角环境节点。右侧面板占 661 px，节点及 env 输出端口在面板左侧可见，端口中心命中。见 [截图](01-lower-right.png) 和 [几何记录](viewport.json)。在该节点切换窗口模式、选择、预览、校准、验证动作、复位，随后扩展浏览器到 3020×2050，逐个放置其余节点。无图导入、服务 API 建模或图文件修改。

| 运行 UTC | 实际环境步 | 检查结果 |
|---|---|---|
| 130253、130259、130315 | 1、8、8 | 独立窗口预览、训练、解绑保存，重开授权后检查点评估。每步连续核验 30 帧且释放。Categorical，2,216 参数，两次 Adam，损失 0.04836364 → 0.04356201。评估 A 一次、UP_A 七次，无完整回合 |
| 130327、130335 | 0、0 | 固定训练批和初值，清空 checkpoint。右键插入 RLDetach 切断价值路径，再删除并连回。末次损失 0.04365291 → 0.04356201。恢复后全部张量最大绝对差 1.49e−8 |
| 130345、130349、130356 | 1、8、8 | 另存替换 MuJoCo 相机，预览、训练、保存重开及评估。TanhNormal，2,419 参数，两次 Adam，损失 1.12384009 → 1.11939275 |

两次训练的输入、参数和梯度位于 cuda:0。时间轴为 environment、time。FC 图像形状 [1,8,1,84,84]，相机 [1,8,3,64,64]，next.pixels 均标注 before_reset。两次评估均恢复更新 1，无优化步。原始报告和张量见 runs/，汇总见 [运行清单](runs.json) 与 [梯度重放对照](comparison.json)。本轮仅展示奖励试算栏，未在 FC 图修改试算值。各独立验证不构成胜率或收敛证据。
