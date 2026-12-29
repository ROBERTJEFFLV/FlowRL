import type { ExampleTranslations } from './types';

/**
 * Simplified Chinese for the example gallery, keyed by the `path`
 * `/api/examples/list` returns.
 *
 * Names are absent on purpose: an example's English name is its handle in the
 * docs, in `examples/` on disk and in a `run_graph.py` argument, so it reads
 * the same in both locales and only the description changes.
 *
 * A description is one line of at most 40 columns -- what a card, a sidebar
 * row and the detail pane show without cutting -- saying what the graph does
 * and what it is explaining, never what a run needs. A download, a GPU, a
 * pack, a key, a sibling example to run first, and every longer explanation
 * live in a canvas note. `exampleLocales/zh-TW.test.ts` pins the rule.
 */
const zhCN: ExampleTranslations = {
  // ── Usage examples -- the beginner-facing starters ──
  'Usage_Example/Api-Function': {
    description: '把 POST body 里的消息原样返回',
  },
  'Usage_Example/CNN-MNIST/InferenceCNN-MNIST': {
    description: '加载存好的权重，认出一个数字',
  },
  'Usage_Example/CNN-MNIST/TrainCNN-MNIST': {
    description: '60,000 张训练，10,000 张测试',
  },
  'Usage_Example/GPT-Mini/TrainGPT-Mini': {
    description: '注意力用在图像，不只在文本',
  },
  'Usage_Example/HuggingFace-Dataset/TrainCNN-Beans': {
    description: '数据集的每一段都是一个节点',
  },
  'Usage_Example/ResNet-CIFAR10/TrainResNet-CIFAR10': {
    description: '每个块只学一个修正量',
  },
  'Usage_Example/ResNet18-CIFAR10-Baseline': {
    description: '每一层都在编辑器里，不写 Python',
  },
  'Usage_Example/Segmentation-Synthetic-Shapes': {
    description: '替每个像素标上圆形、方形或背景',
  },

  // ── Classical ML ──
  'Classical/Iris-Sklearn-KNN': {
    description: '两个花瓣字段，五个邻居投票',
  },
  'Classical/Tabular-Iris-Pipeline': {
    description: '每个特征的平均值最后都接近 0',
  },
  'Classical/Classifier-Showdown-Moons': {
    description: '哪一种边界弯得够',
  },

  // ── LLM -- embeddings, retrieval, causal-LM training ──
  'LLM/RAG-LLMChat-API': {
    description: '检索在本机，生成不在本机',
  },
  'LLM/RAG-Local-Offline': {
    description: '0.5B 模型靠五篇笔记作答',
  },
  'LLM/Sentence-Similarity-zhTW': {
    description: '四组句子意思相同，用字不同',
  },
  'LLM/TrainCausalLM-TinyStories': {
    description: '从随机权重到一则短故事',
  },
  'LLM/Word-Embedding-Analogy': {
    description: 'King - man + woman 得到 queen',
  },

  // ── Diffusion ──
  'Diffusion/Forward-Process': {
    description: '加一步噪声；那个 7 还看得出来',
  },
  'Diffusion/Mini-UNet-Compact': {
    description: '跑一步去噪，输出形状与输入相同',
  },
  'Diffusion/Toy-Sampling': {
    description: '20 步；没训练过，输出仍是噪声',
  },
  'Diffusion/Train-DDPM-Blobs': {
    description: '先学会去噪，再采样出新图像',
  },

  // ── Transformer ──
  'Transformer/MoE-TopK-Routing': {
    description: '每个 token 只跑 4 位专家中的 2 位',
  },
  'Transformer/Causal-Attention-From-Scratch': {
    description: 'Q K^T、缩放、掩码、softmax、乘上 V',
  },

  // ── RNN ──
  'RNN/RNN-OneStep': {
    description: '同一组权重，每一步都复用',
  },
  'RNN/LSTM-Recall-First-Token': {
    description: '把一个 token 带过 9 步杂讯',
  },
  'Papers/Gradient-Clipping-RNN': {
    description: '裁剪梯度后 RNN 就学得会',
  },
  'Papers/Autoencoder-MNIST-2D': {
    description: '每个数字压成 2 个数，和 PCA 对照',
  },
  'Papers/LSTM-Forecast-Sine': {
    description: '预测波形的下一个值',
  },
  'Papers/Transformer-Sort': {
    description: '用自注意力排序 10 个数字',
  },
  'Papers/Weight-Decay-Regression': {
    description: '同一个网络，有无权重衰减',
  },
  'Papers/Early-Stopping-Regression': {
    description: '验证损失回升时就停止训练',
  },

  // ── Paper reproductions ──
  'Papers/Dropout-Srivastava-2014': {
    description: '同一个 MLP 加与不加 dropout 0.5',
  },
  'Papers/BatchNorm-Ioffe-2015': {
    description: 'SGD lr 0.5 下的 MLP，有无 BN',
  },
  'Papers/ResNet-Degradation-He-2016': {
    description: '20 层 MLP：一般与加快捷方式',
  },
  'Papers/Adam-Kingma-2015': {
    description: '同一个 MLP 用三种优化器训练',
  },
  'Papers/Label-Smoothing-Szegedy-2016': {
    description: '硬标签与 label smoothing 0.1',
  },
  'Papers/SGDR-Loshchilov-2017': {
    description: '余弦重启与固定学习率',
  },
  'Papers/Vanishing-Gradients-Glorot-2010': {
    description: '深层 sigmoid MLP 与 ReLU 版',
  },

  // ── Reinforcement learning ──
  'RL/RLHF-Reward-and-KL': {
    description: '一个给答案打分，一个不让策略跑远',
  },
  'RL/Reward-Hacking-Shortcut': {
    description: '训练集满分，保留集却被骗',
  },
  'RL/GRPO-Step-GridWorld': {
    description: '每一回合都和同组的回合比较',
  },

  // ── Paper reproductions -- reinforcement learning ──
  'Papers/REINFORCE-CartPole': {
    description: '直接用回报做策略梯度',
  },
  'Papers/DQN-CartPole': {
    description: '从经验回放学出 Q 值',
  },
  'Papers/PPO-CartPole': {
    description: '裁切比值的策略更新加上 GAE',
  },
  'Papers/QLearning-GridWorld': {
    description: '用 Q 值绕过两个陷阱走到终点',
  },

  // ── Vision-language-action ──
  'VLA/TrainVLA-PushWorld': {
    description: '该推哪一颗冰球，由命令决定',
  },

  // ── Model architectures -- illustrative forward passes ──
  'Model_Architecture/BERT-Encoder-Transformer': {
    description: '每个 token 都注意到其他每一个',
  },
  'Model_Architecture/BiGRU-SpeechRecognition-RNN': {
    description: '32 帧，每帧 50 个音素分数',
  },
  'Model_Architecture/ConvNeXt-CNN': {
    description: 'patchify stem、一个 7x7、两个 1x1 卷积',
  },
  'Model_Architecture/DQN-Atari-RL': {
    description: '四张堆叠画面换四个 Q 值',
  },
  'Model_Architecture/DiT-Diffusion-Transformer': {
    description: '带噪 patch 进去，预测的噪声出来',
  },
  'Model_Architecture/EfficientNet-CNN': {
    description: '先扩张，再 squeeze-excite，最后投影',
  },
  'Model_Architecture/GPT-DecoderOnly-Transformer': {
    description: '同一个张量同时当输入与 memory',
  },
  'Model_Architecture/LLaMA-Decoder-Transformer': {
    description: '整个堆叠前先做一次 LayerNorm',
  },
  'Model_Architecture/PPO-Robotics-RL': {
    description: '376 个输入换 17 个动作概率',
  },
  'Model_Architecture/ResNet-SkipConnection-CNN': {
    description: '快捷方式就画成 Add 节点',
  },
  'Model_Architecture/Seq2Seq-Attention-RNN': {
    description: '解码器每一步都查询 10 个状态',
  },
  'Model_Architecture/SwinTransformer-Transformer': {
    description: '64 个 token 并成 16 个更宽的 token',
  },
  'Model_Architecture/TimeSeries-LSTM-RNN': {
    description: '24 笔历史读数，输出一个数字',
  },
  'Model_Architecture/UNet-Segmentation-CNN': {
    description: '每个像素一个 logit，输出 32x32',
  },
  'Model_Architecture/ViT-ImageClassifier-Transformer': {
    description: '一张图像变成 16 个 patch token',
  },

  // ── plugin: foundations -- Foundations teaching pack (C1, C2) ──
  'plugin:foundations/C1-3/Kernel-Effects': {
    description: '边缘、锐化、垂直边缘与模糊',
  },
  'plugin:foundations/C2-1/Supervised-Learning-101': {
    description: '用 160 个点训练，保留的 40 个点评分',
  },
  'plugin:foundations/C2-2/Concentric-Circles-Failure': {
    description: '两圈点，没有直线切得开',
  },
  'plugin:foundations/C2-3/Decision-Tree-Iris': {
    description: '深度 3 的树，印成一条条规则',
  },
  'plugin:foundations/C2-3/SVM-RBF-Beats-Circles': {
    description: '画出来的边界收成一个圈',
  },
  'plugin:foundations/C2-4/MLP-Solves-Circles': {
    description: '两道 ReLU 转折，把圈变成区域',
  },
  'plugin:foundations/C2-4/MLP-Without-Activation': {
    description: '两层线性叠起来还是一层',
  },
  'plugin:foundations/C2-5/MLP-Inline-Demo': {
    description: '两个月牙形；一个节点拟合又分类',
  },
  'plugin:foundations/C2-5/MLP-MNIST-Training': {
    description: '图像摊平，再走 784-128-64-10',
  },
  'plugin:foundations/Classical/Column-Stats-101': {
    description: '逐列印出平均、标准差与最小值',
  },
  'plugin:foundations/Classical/KNN-from-Scratch': {
    description: 'k=5 的多数决，画成散布图',
  },
  'plugin:foundations/Classical/Linear-Logistic-Compare': {
    description: '同一套骨架，输出数值或品种',
  },

  // ── plugin: deep -- Deep Models teaching pack (C3, C4, C6) ──
  'plugin:deep/C3-1/Conv2D-Kernel-Effects': {
    description: '8x8 图像变 32 张特征图，池化成 4x4',
  },
  'plugin:deep/C3-1/LeNet-MNIST-Training': {
    description: '5 个 epoch，测 10,000 个没看过的数字',
  },
  'plugin:deep/C3-2/UNet-Forward-Shapes': {
    description: '16 缩到 4 再放大回来，跳接 48 通道',
  },
  'plugin:deep/C3-3/Diffusion-Denoise-Loop': {
    description: '20 步；U-Net 没训练过，输出仍是噪声',
  },
  'plugin:deep/C4-1/LSTM-Sequence-Forward': {
    description: '10 个 hidden state，最后一个另外印出',
  },
  'plugin:deep/C4-2/Co-Reference-Attention': {
    description: '14 个字、25 个 token、25x25 的图',
  },
  'plugin:deep/C4-3/Transformer-Block-Assembled': {
    description: '六颗节点，(1, 5, 8) 进、(1, 5, 8) 出',
  },
  'plugin:deep/C4-4/LLM-Inference-Pipeline': {
    description: '一层：提示词进，hidden state 出',
  },
  'plugin:deep/C6-1/World-Model-Next-State': {
    description: '输入状态与动作，输出预测',
  },
  'plugin:deep/C6-2/ViT-Full-Forward': {
    description: '每块 4x4 patch 变成 48 维 token',
  },
  'plugin:deep/C6-3/VLM-Cross-Modal-Attention': {
    description: '9 块 patch 读 4 个文本 token，4 个 head',
  },
  'plugin:deep/C6-4/MoE-Routing': {
    description: '逐个 token 印出专家编号与权重',
  },
  'plugin:deep/Diffusion/Cross-Attention-101': {
    description: '两个 head，6 个 query 对上 4 个 key',
  },
  'plugin:deep/Diffusion/Mini-UNet-Expanded': {
    description: '每个块都看得到；skip 用 Concat 合并',
  },
  'plugin:deep/LLM/Multi-Head-Causal': {
    description: '两张 5x5 的图，掩码处画上斜线',
  },
  'plugin:deep/LLM/Self-Attention-101': {
    description: '6 个 token，一张谁读谁的 6x6 图',
  },
  'plugin:deep/Transformer/Patchify-101': {
    description: '图像变成 16 个 token，每个 48 个数字',
  },

  // ── plugin: rl -- Reinforcement Learning teaching pack (C5) ──
  'plugin:rl/C5-1/RL-Trajectory-Mockup': {
    description: '状态、动作、奖励与回报',
  },
  'plugin:rl/C5-3/RLHF-Reward-Model': {
    description: '未训练的奖励头给两份回答打分',
  },
  'plugin:rl/C5-4/GRPO-Group-Advantage': {
    description: '8 个奖励与组内平均，不用 critic',
  },
  'plugin:rl/RL/Policy-Gradient-101': {
    description: '一步 REINFORCE：损失与优势',
  },

  // ── plugin: eval -- Eval pack ──
  'plugin:eval/Eval/AB-Text-Classification': {
    description: '两个情感分类模型逐笔比较',
  },
  'plugin:eval/Eval/VQA-Shapes': {
    description: '图像加问题，答案逐条评分',
  },

  // ── plugin: stats -- Stats teaching pack ──
  'plugin:stats/Stats/Confusion-Matrix-Heatmap': {
    description: '真实对上预测，45 列 iris 数据',
  },
  'plugin:stats/Stats/Iris-Describe-Table': {
    description: '四个字段，各八项统计量',
  },
  'plugin:stats/Stats/Iris-GroupBy-Chart': {
    description: '三根长条：平均花瓣长度',
  },

  // ── Data and IO examples (feat/examples-data-io) ──
  'Usage_Example/Augment-Then-Train': {
    description: '训练时旋转数字并调整明暗',
  },
  'Usage_Example/Resume-From-Checkpoint': {
    description: '10 个 epoch 后保存，再接着训练 10 个',
  },
  'Classical/KFold-Cross-Validation': {
    description: '三份数据、三个误差、一个平均',
  },
  'Others/Reduce-And-Switch': {
    description: '选一个字段，折叠成一个数字',
  },
  'Others/Tensor-Ops-Tour': {
    description: '对同一个网格切分、堆叠、选择行、池化',
  },

  // ── Built-ins added after the plugin blocks (papers, concepts, llm) ──
  'Papers/GroupNorm-Wu-2018': {
    description: '一次 2 张：BatchNorm 对上 GroupNorm',
  },
  'RNN/Conv1d-Sequence-Classifier': {
    description: '时间卷积用滑动窗口读 token',
  },
  'RL/Reward-Model-Bradley-Terry': {
    description: '训练前后的 Bradley-Terry 损失',
  },
  'RL/Discounted-Returns': {
    description: '一个奖励、三个 gamma、三种回报',
  },
  'LLM/Data-Mix-Ratios': {
    description: '两个语料：照原样混合，再 1:1 混合',
  },
  'Others/One-Backward-Pass': {
    description: '梯度只会到达被查过的那几列',
  },
  'Others/Image-Batch-IO': {
    description: '写入 8 张图像，再读回整个文件夹',
  },
  // ── Practical recipes: data, evaluation, experiments, deploy ──
  'Data/Dataset-Inspection': {
    description: '数量、样本与像素统计',
  },
  'Data/Split-And-Leak-Check': {
    description: '切出三份，再检查有无外泄',
  },
  'Training/Early-Stopping-Best-Checkpoint': {
    description: '验证 loss 不再进步就停，存最佳权重',
  },
  'Training/Transfer-Frozen-Backbone': {
    description: '沿用数字骨干，只用 20 张学新标签',
  },
  'Evaluation/Multi-Seed-Mean-Std': {
    description: '同一做法跑五次，报平均与标准差',
  },
  'Evaluation/Checkpoint-Confusion-Matrix': {
    description: '混淆矩阵与各数字的准确率',
  },
  'Evaluation/Compare-Two-Checkpoints': {
    description: '第 1 与第 15 个 epoch 同场比较',
  },
  'Evaluation/Embedding-Projection-2D': {
    description: '把分类器的隐藏层用 PCA 投影',
  },
  'Research/LR-Range-Test': {
    description: '学习率范围测试，再用挑出的值训练',
  },
  'Research/LR-BatchSize-Grid': {
    description: '2x2 的训练网格，依分数排名',
  },
  'Research/Ablation-Input-Standardization': {
    description: '同一模型，有无输入缩放',
  },
  'Deploy/Classifier-Service/Train-And-Export': {
    description: '在 iris 上训练，保存为 safetensors',
  },
  'Deploy/Classifier-Service/Serve-As-Function': {
    description: '加载权重，透过 HTTP 回答',
  },
  'LLM/RAG-Retrieval-Hit-Rate': {
    description: 'RAG 检索器的 hit@1 与 hit@3',
  },
  'LLM/Finetune-Char-LM-Custom-Text': {
    description: '先学故事，再用事实微调',
  },
};

export default zhCN;
