# 在 FlowRL 里训练和评估 Breakout

这组图使用 Gymnasium 的 `ALE/Breakout-v5`。按 [Atari 原版说明书](https://www.digitpress.com/library/manuals/atari2600/breakout.pdf#page=2)，一局清完两面砖墙得 864 分即获胜。先看[实际结果](../evidence/breakout/38-score-864.png)。

## 先让策略打一局

1. 首次使用完整包时，按 [安装说明](../README.md) 安装。请在解压后的 `FlowRL-cu128` 根目录运行 `bash start.sh`。如果已在使用这次更新的 FlowRL，可直接打开[本地界面](http://127.0.0.1:8000/)。只加载可信的图、脚本和权重。
2. 本机已保存的项目里，点左侧「圖表」打开 `Breakout_RL`。新工作区请先新建项目，点「圖表 → 匯入...」，选择 [Breakout_RL.json](Breakout_RL.json)。保留 [Breakout_RL.pt](Breakout_RL.pt) 在项目根目录下的 `examples/`。轻量实验包需解压到已更新的 FlowRL 根目录。
3. 看顶部设备是否为 NVIDIA CUDA。选中 `FlowRLRun`，核对 `mode=eval`、`eval_one_episode=true`、`eval_steps=45000`、`eval_score_goal=864`。打开齿轮设置，核对图的种子为 8。FlowRL 评估会加 10000。
4. 点「執行」，完成后打开「运行详情 → 样本与奖励」。看末帧、原始得分、首次达标步数和动作次数。「设备与输入」显示模型与模拟器各自的设备。逐步数据在结果目录的 `evaluation.csv`，行号字段 `step` 从 0 开始。

## 自己训练一份策略

用同样方式打开 [Breakout_Train.json](Breakout_Train.json)。种子设为 7，`checkpoint` 留空。可先把 `mode` 设为 `preview` 执行一步，再改为 `train` 点「執行」。训练采样 48 × 256 步。检查「训练与梯度」里的参数变化，并记下结果目录。打开评估图，将 `checkpoint` 指向刚生成的 `runs/运行编号/latest.pt`，确认种子为 8 后执行。

想从空白图重搭时，按[画布截图](../evidence/breakout/newuser/09-training.png)拖入以下节点。两段脚本可在训练图的 PythonScript 属性编辑器中查看和复制。

| 来源 | 目标 | 用途 |
| --- | --- | --- |
| Start | FlowRLEnv 触发端口 | 启动环境 |
| FlowRLEnv.env | FlowRLRun.env | `gym`、`ALE/Breakout-v5`、单环境，进阶参数 `ale_frameskip=1`、`ale_sticky=0.25` |
| FlowRLPPO.ppo | FlowRLRun.ppo | MLP，宽度 64，steps 256，updates 48，epochs 5，lr 0.003，gamma 0.88，gae_lambda 0.92，entropy 0.014 |
| Ball and paddle.out1 | FlowRLRun.observation_fn | 从相邻 RGB 帧计算带运动补偿的水平偏差、偏差绝对值、球板距离及球不可见标记 |
| Alignment reward.out1 | FlowRLRun.reward_fn | 训练时用对齐改善、居中和发球奖励，加上 0.1 倍环境奖励。评估图移除此节点 |

## 怎样读成绩

网络只接收四项视觉特征。脚本没有读取游戏内存，也没有替策略选择动作。Actor 在 NOOP、FIRE、RIGHT、LEFT 中决策。评估使用最大概率动作，得分只累计游戏原始奖励。

为追踪高速小球，每个模拟帧都决策一次。[ALE v5 默认](https://ale.farama.org/environments/breakout/)每四帧决策一次。实验保留了 0.25 的粘滞动作概率。更改跳帧、颜色或裁剪范围会影响特征和控制效果。

同一检查点在三个评估种子下依次得到 849、864、805 分。[逐局比较](../evidence/breakout/trials.json)包含失败记录。种子 10008 的复跑只能验证复现性。清墙后 ALE 仍允许继续，FlowRL 在本批结束时停止，单独记录达标时刻和游戏结束标志。
