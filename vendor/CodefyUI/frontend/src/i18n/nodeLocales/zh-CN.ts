import type { NodeTranslations } from './types';

const zhCN: NodeTranslations = {
  // ── Control ──
  Start: {
    description: '指定执行入口，从 trigger 所连接的节点开始运行',
    details:
      '相当于 Scratch 的「当绿旗被点击」积木：节点本身在运行时不做任何事，也不传递数据。trigger 连接是告诉引擎要运行图上的哪一块，' +
      '因此通常接到 Dataset 之类的数据起点。',
  },

  // ── Classical (sklearn) ──
  Accuracy: {
    description: '比较预测标签与真实标签，输出准确率、正确数与总数',
    details:
      '准确率是答对数除以总数，范围在 [0, 1]。标签会转成字符串比较，所以 0 和 \'0\' 算相同；两份列表长度必须一致，两边都空的时候返回 0。' +
      '准确率也会记录为 run metric accuracy，让 sweep 可以依此排序。',
  },
  RegressionMetrics: {
    description: '比较预测值与真实值，输出 MSE、MAE 与 R²',
    details:
      'MSE 是均方误差，MAE 是平均绝对误差，R² 是 1 - SS_res / SS_tot，其中 SS_tot 是目标值相对其平均的离散程度：' +
      '1 代表完全拟合，0 代表和直接预测平均值一样，低于 0 则更差。[N] 与 [N, 1] 逐元素比较。' +
      '有多个输出时（预测值与目标值都是相同形状的 [N, T]），R² 会逐列计算后取平均，让尺度不同的输出权重相同；MSE 与 MAE 则对所有数值取平均。' +
      '某一列的目标值全部相同时 R² 为 NaN。三个数值也会记录为 run metric mse、mae 与 r2，让 sweep 可以依此排序。',
  },
  DecisionTreeClassifier: {
    description: '递归切分特征，输出学到的规则',
    details:
      'sklearn 的 CART 决策树，分割准则可选 gini、entropy 或 log loss。除了预测结果，还会输出 ' +
      'tree_text（if/else 规则的可读文本）与 feature_importances（每个特征一个分数，总和为 1）。' +
      'max_depth 设成 0 时会长到叶节点纯净为止。',
    params: {
      max_depth: '树的最大深度。0 = 不设限（一路长到全纯）。',
      criterion: '切分品质的衡量函数：gini 不纯度、entropy 或 log loss。',
      random_state: '同分时打破平手用的种子；可重现的关键。',
    },
  },
  KNN: {
    description: '以最近的 k 个训练点投票决定每条查询的类别',
    details:
      'sklearn 的 KNeighborsClassifier 以 KD-tree 或 ball-tree 索引训练集，能处理较大的数据；k ' +
      '会被限制在训练样本数之内。weights 设成 distance 时越近的邻居权重越高。另外会输出各类别的投票比例。foundations ' +
      '插件的 Edu-KNN 界面相同，以暴力法做同样的计算并输出距离，两者可直接互换。',
    params: {
      n_neighbors: '邻居数 k。',
      weights: '投票权重：uniform 每个邻居等权；distance 越近权重越大。',
      metric: '距离度量。minkowski 默认 p=2 等同 euclidean。',
    },
  },
  LinearRegression: {
    description: '以最小二乘法拟合，预测查询目标并输出系数与截距',
    details:
      'sklearn 的闭式解最小二乘法 $\\beta = (X^\\top X)^{-1} X^\\top y$，X 秩不足时改用 SVD 求解，' +
      '不需要学习率也不需要迭代。目标值可以是单列或多列，可以是张量，也可以是数字列表，例如切分后的 y_train；' +
      '关掉 fit_intercept 时回归会通过原点。',
    params: {
      fit_intercept: '若为 False，回归直线会通过原点（不拟合截距）。',
    },
  },
  LogisticRegression: {
    description: 'softmax 分类器，输出类别与各类概率',
    details:
      'sklearn 的 LogisticRegression。C 是正则化强度的倒数，越小正则化越强；penalty 可选 l2、l1 或 ' +
      'none，求解器会自动配合。y_train 至少要有两个类别；coef 每个类别一行，刚好两类时只有一行。界面与 foundations ' +
      '插件的 Edu-LogisticRegression 相同，两者可直接互换。',
    params: {
      C: '正则化强度的倒数（值越小，正则化越强）。',
      max_iter: '求解器最大迭代次数。',
      penalty: '正则化类型。l1 用 saga 求解器，l2 与 none 用 lbfgs。',
    },
  },
  MLPClassifier: {
    description: '训练前馈神经网络，标注每条查询的类别',
    details:
      'sklearn 的 MLPClassifier，以 Adam 训练。hidden_sizes 是以逗号分隔的各层宽度，\'16,16\' ' +
      '代表两层各 16 个神经元；activation 设成 identity 时整个网络仍是线性的。另外会输出 softmax ' +
      '概率与最后的训练损失。界面与线性分类器相同，换成这个节点不必重接线路。',
    params: {
      hidden_sizes: '逗号分隔的隐藏层大小。「16,16」代表两层、每层 16 个神经元。',
      activation: '隐藏层激活函数。「identity」会让整个网络退化成线性 — 用来示范为什么需要非线性激活。',
      max_iter: '最大训练迭代次数（在整个数据集上跑几轮）。',
      learning_rate_init: 'Adam 的初始学习率。',
      seed: '可重现用的随机种子。',
    },
  },
  SVMClassifier: {
    description: '以最大边界的分隔面切开类别，并标注每条查询',
    details:
      'sklearn 的 SVC。kernel（linear、rbf、poly、sigmoid）决定边界能有多弯，rbf、poly、' +
      'sigmoid 靠 kernel trick 做到。C 在边界宽度与训练违例之间取舍，gamma 可填 scale、auto 或数字。' +
      '另外会输出 support vectors，也就是落在边界附近的训练点；没有打开概率估计，因此没有 probabilities 输出。',
    params: {
      C: '惩罚强度；C 越小边界越宽，可容忍更多违规。',
      kernel: '核函数：linear 线性、rbf 高斯、poly 多项式、sigmoid。',
      gamma: 'rbf/poly/sigmoid 的核系数。「scale」用 1/(F·var(X))、「auto」用 1/F，也可以填数字字符串。',
    },
  },
  RandomForestClassifier: {
    description: '由多棵决策树投票决定每条查询的类别',
    details:
      'sklearn 的 RandomForestClassifier：每棵树在随机重抽的样本上训练，投票结果以各类别概率输出，' +
      '边界比单棵决策树平滑。n_estimators 决定树的数量，越多越稳也越慢；max_depth 设成 0 代表深度不限。输入与 ' +
      'predictions 输出和其他 classical 分类器一致。',
    params: {
      n_estimators: '森林里的树数量。越多通常越稳、越慢。',
      max_depth: '每棵树的最大深度，0 = 不限。',
      seed: '随机种子，固定后结果可重现。',
    },
    inputs: {
      x_train: '训练特征 [N, F]。',
      y_train: '训练标签（长度 N）。',
      x_query: '要分类的查询特征 [M, F]。',
    },
    outputs: {
      predictions: '每条查询的预测标签。',
      probabilities: '各类别的投票概率 [M, C]。',
      classes: '类别标签，与 probabilities 栏序一致（排序后）。',
    },
  },

  // ── CNN ──
  Conv2d: {
    description: '在图像上滑动可学习的卷积核，每个产生一张特征图',
    details:
      '底层是 nn.Conv2d：$y[i,j]=\\sum_{k,l} x[i+k,j+l]\\cdot w[k,l] + b$。' +
      'in_channels 必须等于输入的通道数；权重一开始是随机的，训练时才被学出来。',
    params: {
      in_channels: '输入通道数',
      out_channels: '输出通道数',
      kernel_size: '卷积核大小',
      stride: '卷积步幅',
      padding: '两侧的零填充',
      dilation: '卷积核元素之间的间距（1 = 一般卷积）',
      groups:
        '把通道分成这么多个独立的组。in_channels 与 out_channels 都必须能被它整除；groups = in_channels 就是 depthwise 卷积。',
      bias: '每个输出通道加上可学习的偏差。后面紧接 BatchNorm 时通常关掉。',
    },
  },
  Conv2dExplicit: {
    description: '用你指定的卷积核做卷积，不是网络学出来的',
    details:
      '没有可学参数，也没有随机初始化。内置默认为 EdgeDetection3x3、Sharpen3x3、VerticalEdge3x3；把 ' +
      'preset 设成 Custom 就能自填 NxN 矩阵，元素数量必须刚好是 kernel_size × kernel_size。' +
      '同一个卷积核以分组卷积（也就是 depthwise 卷积）逐通道应用，通道数不变。' +
      '整数或布林输入会先转成 float32，输出也是 float32。',
    params: {
      preset: '内置的 3×3 kernel，或选 Custom 自己写一个矩阵。',
      kernel_size: 'NxN kernel 的边长 N（只有 Custom 会用到）。',
      weights: '自定义的 kernel 矩阵（NxN）；格子大小跟着 kernel_size 走。',
      stride: '卷积步幅',
      padding: '空间维度两侧的零填充',
    },
  },
  MaxPool2d: {
    description: '取每个窗口中的最大值，缩小高与宽',
    details:
      '底层是 nn.MaxPool2d，只开放 kernel_size 与 stride，没有 padding。用默认值（kernel_size ' +
      '2、stride 2）时，高与宽各减半。',
    params: {
      kernel_size: '池化窗口大小',
      stride: '池化窗口步幅',
    },
  },
  BatchNorm2d: {
    description: '对每个通道在批次与高宽上归一化',
    details:
      '底层是 nn.BatchNorm2d：$y = \\frac{x - \\mu_C}{\\sqrt{\\sigma_C^2 + ' +
      '\\epsilon}} \\gamma + \\beta$，其中 $\\mu_C$、$\\sigma_C^2$ 是每个通道在 (N, H, W) ' +
      '上的统计量。num_features 必须等于输入的通道数。统计量一律取自这次运行的批次（不保留 running ' +
      '平均），所以每个通道至少要有两个值。',
    params: {
      num_features: '要归一化的特征（通道）数量',
    },
  },
  Dropout: {
    description: '随机把元素归零，其余按比例放大',
    details:
      '底层是 nn.Dropout，留下来的元素会乘上 $1/(1-p)$，让平均值维持不变。单独当节点用时每次都以训练模式重建，' +
      '评估阶段也照样丢弃；放进 SequentialModel 则跟随模型的训练／评估状态。',
    params: {
      p: '元素被归零的概率',
    },
  },
  Activation: {
    description: '应用选定的非线性函数，形状不变',
    details:
      '共十二种函数：relu、leaky_relu、elu、gelu、silu、mish、selu、prelu、sigmoid、tanh、' +
      'hardswish、softmax。softmax 在最后一个维度上归一化；prelu 每次运行都会新建一个未训练的斜率 0.25。',
    params: {
      function: '要应用的激活函数',
    },
  },
  Conv1d: {
    description: '沿着长度轴滑动可学习的卷积核',
    details:
      '底层是 nn.Conv1d：$y[i]=\\sum_k x[i+k]\\cdot w[k]+b$。in_channels 必须等于输入的通道数，' +
      'out_channels 决定要学几个滤波器。输入为 (N, C, L)。',
    params: {
      in_channels: '输入通道数',
      out_channels: '输出通道数',
      kernel_size: '卷积核大小',
      stride: '卷积步幅',
      padding: '两侧的零填充',
    },
  },
  ConvTranspose2d: {
    description: '把特征图上采样，放大高与宽',
    details:
      '底层是 nn.ConvTranspose2d，也称反卷积。输出高度为 $(H-1)\\times \\text{stride} - ' +
      '2\\,\\text{padding} + \\text{kernel\\_size} + \\text{output\\_padding}$，' +
      '宽度同理；多个输入尺寸对应到同一输出时，由 output_padding 决定取哪一个。',
    params: {
      in_channels: '输入通道数',
      out_channels: '输出通道数',
      kernel_size: '卷积核大小',
      stride: '卷积步幅',
      padding: '两侧的零填充',
      output_padding: '输出形状的额外大小',
    },
  },
  AvgPool2d: {
    description: '取每个窗口的平均值，缩小高与宽',
    details:
      '底层是 nn.AvgPool2d。窗口里每个数值都会纳入计算，结果比 MaxPool2d 平滑。用默认值（kernel_size 2、' +
      'stride 2）时，高与宽各减半。',
    params: {
      kernel_size: '池化窗口大小',
      stride: '池化窗口步幅',
      padding: '两侧的零填充',
    },
  },
  AdaptiveAvgPool2d: {
    description: '把每个通道平均缩到指定的高与宽',
    details:
      '底层是 nn.AdaptiveAvgPool2d，池化窗口由输入尺寸反推，因此任何输入都会得到 (N, C, output_height, ' +
      'output_width)。默认的 1x1 会把每个通道压成一个数字。',
    params: {
      output_height: '目标输出高度',
      output_width: '目标输出宽度',
    },
  },

  // ── Normalization ──
  LayerNorm: {
    description: '对每个样本在最后几个维度上归一化',
    details:
      '底层是 nn.LayerNorm：$y = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} ' +
      '\\gamma + \\beta$。normalized_shape 以逗号分隔整数，例如 512 或 64,32，必须与输入最后几个维度相符。',
    params: {
      normalized_shape: '要归一化的维度形状（逗号分隔整数）',
      eps: '数值稳定性的 Epsilon',
    },
  },
  GroupNorm: {
    description: '把通道分成几组，在每一组之内做归一化',
    details:
      '底层是 nn.GroupNorm。num_channels 必须等于输入的通道数，且能被 num_groups 整除；统计量与批量大小无关，' +
      '这点比 BatchNorm2d 稳定。',
    params: {
      num_groups: '将通道分成的群组数',
      num_channels: '通道数（必须能被 num_groups 整除）',
    },
  },
  InstanceNorm2d: {
    description: '每个样本的每个通道各自在高宽上归一化',
    details:
      '底层是 nn.InstanceNorm2d，等同于每个通道自成一组的 GroupNorm，风格转换与图像生成用的就是这种归一化。' +
      'affine 默认关闭，除非打开，否则没有可学的 $\\gamma$ 与 $\\beta$。',
    params: {
      num_features: '特征（通道）数',
      affine: '是否使用可学习的仿射参数',
    },
  },
  BatchNorm1d: {
    description: '对每个特征在批次上归一化',
    details:
      '底层是 nn.BatchNorm1d。输入为 (N, C) 或 (N, C, L)，num_features 必须等于 C；(N, C, ' +
      'H, W) 的图像张量请改用 BatchNorm2d。归一化后会再做一次可学的缩放与平移。统计量一律取自这次' +
      '运行的批次（不保留 running 平均），所以每个特征至少要有两个值。',
    params: {
      num_features: '要归一化的特征数',
    },
  },

  // ── RNN ──
  RNNCell: {
    description: '结合这一步的输入与前一步的隐藏状态',
    details:
      '底层是 nn.RNNCell：$h_t = \\phi(W_{ih} x_t + W_{hh} h_{t-1} + b)$，$\\phi$ 由 ' +
      'nonlinearity 决定，权重依 seed 确定性初始化。hidden 可省略，默认全零；把前一个 cell 的 hidden ' +
      '接到下一个的 hidden，即可手动展开递归。',
    params: {
      input_size: '每个时间步的输入向量维度。',
      hidden_size: '隐藏状态的维度。',
      nonlinearity: '应用在递归输出上的激活函数。',
      seed: 'W_ih / W_hh / 偏置初始化的随机种子。',
    },
  },
  LSTM: {
    description: '以四个门扫过序列，输出每步状态与最后状态',
    details:
      '底层是 nn.LSTM，四个门分别是输入、遗忘、记忆单元与输出。output 端口是每个时间步的隐藏状态，hidden 端口是最后的 h_n；' +
      '细胞状态 c_n 不对外输出。',
    params: {
      input_size: '输入的预期特征数',
      hidden_size: '隐藏状态的特征数',
      num_layers: '递归层数量',
      batch_first: '若为 True，输入/输出形状为 (batch, seq, feature)',
      bidirectional: '若为 True，则为双向 LSTM',
    },
  },
  GRU: {
    description: '以两个门扫过序列，输出每步状态与最后状态',
    details:
      '底层是 nn.GRU，两个门分别是重置门与更新门。output 端口是每个时间步的隐藏状态，hidden 端口是最后一步，形状为 ' +
      '(num_layers × 方向数, batch, hidden_size)。batch_first 打开时，输入为 (batch, ' +
      'seq_len, input_size)。',
    params: {
      input_size: '输入的预期特征数',
      hidden_size: '隐藏状态的特征数',
      num_layers: '递归层数量',
      batch_first: '若为 True，输入/输出形状为 (batch, seq, feature)',
      bidirectional: '若为 True，则为双向 GRU',
    },
  },

  // ── Transformer ──
  MultiHeadAttention: {
    description: '以 query/key/value 计算注意力与权重',
    details:
      '本层直接使用 PyTorch 的 nn.MultiheadAttention。' +
      '$\\text{Attention}(Q,K,V)=\\text{softmax}(\\frac{QK^T}{\\sqrt{d_k}})V$，' +
      'embed_dim 会平均分给 num_heads 个头；输入默认为 (seq, batch, embed)，打开 batch_first ' +
      '才是批次在前，输出的权重是各头的平均。',
    params: {
      embed_dim: '模型的总维度',
      num_heads: '平行注意力头的数量',
    },
  },
  TransformerEncoder: {
    description: '以多层自注意力编码序列',
    details:
      '共 num_layers 层，每层是自注意力加上宽度 dim_feedforward 的前馈网络，d_model 会分给 nhead 个头。' +
      '张量固定为 (seq, batch, d_model)，没有 batch_first 选项。',
    params: {
      d_model: '模型维度',
      nhead: '注意力头的数量',
      num_layers: '编码器层数',
      dim_feedforward: '前馈网络维度',
    },
  },
  TransformerDecoder: {
    description: '以编码器记忆解码目标序列',
    details:
      '共 num_layers 层，每层是自注意力、对 memory 的交叉注意力与宽度 dim_feedforward 的前馈网络，' +
      'd_model 会分给 nhead 个头。张量固定为 (seq, batch, d_model)，没有 batch_first 选项；' +
      '也不应用因果掩码，每个目标位置都看得到整个序列。',
    params: {
      d_model: '模型维度',
      nhead: '注意力头的数量',
      num_layers: '解码器层数',
      dim_feedforward: '前馈网络维度',
    },
  },
  MoELayer: {
    description: '每个 token 交给 top-k 专家，加权相加',
    details:
      'gate 以线性层对每个专家评分，softmax 只在选中的 k 个专家上归一化，每个 token 的权重和为 1；' +
      'routing_weights 与 expert_indices 会回报路由结果。专家权重每次运行都依 seed 重新初始化，前向也在 ' +
      'no_grad 下计算，所以这层不会被训练。Switch Transformer、Mixtral、DeepSeek-MoE ' +
      '都采用这个路由结构。',
    params: {
      num_experts: '专家 FFN 的数量。',
      top_k: '每个 token 路由到的专家数（会 clamp 在 num_experts 内）。',
      hidden_dim: 'Token 的隐藏维度 H。',
      expert_hidden_dim: '每个专家 FFN 内部的宽度。',
      seed: '初始化的随机种子，确保可重现。',
    },
  },

  // ── RL ──
  DQN: {
    description: '以 MLP 把状态转成每个动作的 Q 值',
    details:
      '深度 Q 网络：三层 Linear、中间夹 ReLU，大小由 state_dim、hidden_dim、action_dim 决定。' +
      'state 输入是可选的，只是拿刚建好的网络跑一次前向；没接时 Q 值全是 0。',
    params: {
      state_dim: '状态空间维度',
      action_dim: '动作空间维度',
      hidden_dim: '隐藏层维度',
    },
  },
  PPO: {
    description: 'Actor-Critic：共用主干、动作头与价值头',
    details:
      '两层 Linear 加 Tanh 的共用主干，接上 softmax 的 actor 与标量 critic，forward 返回 ' +
      '(action_probs, value)。state 输入是可选的，只是拿刚建好的网络跑一次前向；没接时 action 全是 0。',
    params: {
      state_dim: '状态空间维度',
      action_dim: '动作空间维度',
      hidden_dim: '隐藏层维度',
    },
  },
  EnvWrapper: {
    description: '依 ID 创建环境并 reset',
    details:
      '封装 Gymnasium，env_name 可填 gymnasium.make 接受的任何 ID，例如 CartPole-v1，' +
      '而且必须先安装该软件包。不想多装软件包时，改用 GridWorldEnv。reset 同时输出第一个观测。' +
      '设了种子的运行会用运行种子 reset 环境并设置动作空间的种子，所以第一个观测每次相同；没设种子时每次不同。',
    params: {
      env_name: 'Gymnasium 环境 ID',
    },
  },
  KLDivergence: {
    description: 'KL(p || q)，输入可为概率或 logits',
    details:
      'reduction 聚合每个样本的 KL（最后一轴的总和）：默认 batchmean 与 mean 都是对样本取平均，sum 加总，' +
      'none 每个样本给一个值，形状是输入去掉最后一轴（[B, T, V] 得到 [B, T]）。1-D 输入视为一个样本。KL 不对称：' +
      'p 是策略，q 是被拉近的那个冻结参考策略。',
    params: {
      input_kind: 'p、q 是已经算好的概率，还是尚未经过 softmax 的 logits。',
      reduction: '如何把每个样本的 KL 聚合起来。batchmean 与 mean = 对样本取平均（RLHF 的默认）；sum = 加总；none = 每个样本一个值。',
    },
  },
  RewardModel: {
    description: '用 MLP 头把隐藏状态打成每条一个标量分数',
    details:
      'RLHF 的奖励头：先用人类偏好训练它，再让 PPO 去最大化它给的分数。两层 Linear 加 ReLU 收成单一输出，依 seed ' +
      '初始化，所以初始权重可重现。可接受 [B, H] 或 [B, T, H]（取最后一个 token）；输入是可选的，没接时 rewards ' +
      '是空张量。',
    params: {
      input_dim: '隐藏状态的维度 H。',
      hidden_dim: 'MLP 中间层的宽度。',
      seed: '初始化的随机种子，确保可重现。',
    },
  },
  GridWorldEnv: {
    description: '方格世界，终点在对角，另有陷阱',
    details:
      '代理人从左上角出发，终点在对角：抵达终点以 goal_reward 结束回合，踩到陷阱以 trap_reward 结束，其余每步给 ' +
      'step_reward（默认 0）。不需要安装 gymnasium。观测是格子的 one-hot，所以 state_dim 等于 size ' +
      '× size，动作固定 4 个；单层 Linear 在这个 one-hot 上就是一张表格式策略。',
    params: {
      size: '格子边长。4 就是课本画的 4×4。',
      traps: "陷阱格，写成 '列,行'，多个用 ';' 分隔（例如 '1,1; 2,3'）。留空表示没有陷阱。",
      step_reward: '没有结束回合的那一步给多少奖励。0 让奖励保持稀疏 — 整个回合只在最后结算。',
      goal_reward: '走到终点的奖励（回合结束）。',
      trap_reward: '踩到陷阱的奖励（回合结束）。',
      max_steps: '步数上限。走满就结束回合，算没走到终点。',
    },
  },
  PolicyRollout: {
    description: '让策略跑 N 个回合，输出状态、动作与奖励',
    details:
      '动作是从 softmax(logits / temperature) 抽样而来，所以同一颗策略跑两次不会一样；seed 固定整批。' +
      '另外会输出 logits、抽样当下记录的 log_probs（PPO 的 log_probs_old）、每回合的回报、长度与 ' +
      'episode_ids，以及文本报告和第一个回合的逐步表格。env 只需要提供 reset() 与 step(action)：' +
      'GridWorldEnv 的，或 EnvWrapper 产生的 Gymnasium 环境（观测会转成浮点张量，terminated 或 ' +
      'truncated 时回合结束）。成功率与平均回合回报也会记录为 run metric：success_rate 与 mean_return，' +
      '让 sweep 可以依此排序。env 若不回报回合结果（Gymnasium 环境没有终点），就没有成功率：' +
      '该输出为空、报告会注明，只记录 mean_return。',
    params: {
      episodes: '要走几个回合。设成 1 看单一轨迹；设成 K 就是 GRPO 的一组样本。',
      temperature: '抽样温度。低 = 偏向利用（每次都挑概率最高的动作）、高 = 偏向探索。',
      seed: '抽样的随机种子，确保可重现。',
    },
  },
  RLTrainingLoop: {
    description: '训练智能体：REINFORCE、DQN、PPO',
    details:
      '反复运行「在环境中动作、更新网络」共 episodes 个回合，或在最近 20 个回合的平均回报达到 target_return 时提早结束。' +
      'REINFORCE 每个回合做一次策略梯度更新；DQN 每走一步就从 replay buffer 抽样更新一次，并使用 target network；' +
      'PPO 每收集 steps_per_update 步，就以 GAE 优势优化 clipped objective。REINFORCE 与 DQN 需要每个动作输出一个分数的模型' +
      '（DQN 或 SequentialModel）；PPO 需要返回 (policy, value) 的 actor-critic，例如 PPO 节点的模型。env 可用 GridWorldEnv，' +
      '或 EnvWrapper 产生、动作空间为离散的 Gymnasium 环境。所有随机性都来自 seed，所以相同权重重跑会得到相同结果。' +
      '一次只走一步的小型策略网络通常在 cpu 上最快。' +
      '训练时即时更新 loss 曲线，mean_return（达标后再加上 solved_at_episode）会记录为 run metric，让 sweep 可以依此排序。',
    inputs: {
      model: '智能体。REINFORCE 与 DQN 用每个动作的 Q 值或 logits；PPO 用 (policy, value)。',
      env: 'GridWorldEnv 或 EnvWrapper 产生的环境（离散动作）。',
      optimizer: '优化模型参数的 optimizer（使用它的学习率）。',
    },
    outputs: {
      model: '训练后的模型。',
      episode_returns: '[episodes] 每个回合未折扣的总回报。',
      losses: '每次更新一个 loss：REINFORCE 每次策略梯度更新、DQN 每个梯度步、PPO 每次 rollout（其 minibatch 的平均）。',
      metrics:
        'Dict：episodes、env_steps、updates、mean_return_last_20、best_return、solved_at_episode（未达标为 None）、wall_time。',
      report: '这次训练的简短摘要。',
    },
    params: {
      algorithm: 'reinforce（Williams 1992）、dqn（Mnih 等 2013）或 ppo（Schulman 等 2017）。',
      episodes: '训练预算，以完整回合数计。',
      gamma: '折扣因子。',
      max_steps_per_episode: '回合超过这个步数就截断。0 表示沿用环境自己的上限。',
      target_return: '最近 20 个回合的平均回报达到这个值就停止。0 表示不提早停止。CartPole-v1 以 475 算是解出。',
      seed: '决定环境重置、动作抽样、replay 与 minibatch 抽样的随机种子。',
      grad_clip_norm: '每次更新前裁剪梯度范数。0 表示不裁剪。',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
      log_interval: '每 N 个回合回报一次进度并记录 metric。',
      baseline: '从回报中减去的基准：none，或这次更新那一批回合的平均回报。',
      normalize_returns: '减去这一批回报的平均值后，再除以它们的标准差。',
      episodes_per_update: '每次策略梯度更新使用几个回合。多个回合让梯度更稳定，在奖励只出现在最后时也让基准更公平。',
      steps_per_update: '每次 PPO rollout 收集的环境步数。',
      ppo_epochs: '每份 rollout 要走过几遍。',
      minibatch_size: '每个 PPO 梯度步使用的步数。',
      clip_eps: 'ratio 的裁剪范围 ε。',
      gae_lambda: 'GAE 的 λ：1 是 Monte Carlo 回报，0 是一步 TD。',
      value_coef: 'value loss 的权重。',
      entropy_coef: 'entropy 奖励的权重，让策略持续探索。',
      replay_size: 'replay buffer 的容量（转移笔数）。',
      batch_size: '每个梯度步使用的转移笔数。',
      epsilon_start: '第一个回合的探索率。',
      epsilon_end: '衰减结束后的探索率。',
      epsilon_decay_episodes: 'epsilon 在这么多个回合内线性降到 epsilon_end。',
      target_update_every: '每 N 个环境步把模型复制到 target network。',
      learning_starts: '第一次更新前要先收集多少环境步的经验。',
      double_dqn: '用模型挑下一个动作，再用 target network 评分（Double DQN）。',
    },
  },
  Discount: {
    description: '折扣回报 G_t = r_t + γ·G_{t+1}',
    details:
      '由后往前折叠，所以每一步只算一次。奖励只落在第 T 步时，G_0 = γ^(T-1)。接上 episode_ids 就会在回合边界重新起算，' +
      '没接时整个张量当成一个回合。',
    params: {
      gamma: '折扣因子。1 = 完全不折扣；越小则越晚拿到的奖励越不值钱，智能体也就越偏好快点达成目标。',
    },
  },
  PPOClipObjective: {
    description: '逐样本 min(rA, clip(r,1±ε)A)',
    details:
      '可以直接给 ratio，也可以给 log_probs_new 与 log_probs_old，比值就是 exp(new - old)。' +
      '另外把未截断项与截断项分开输出，还有标量损失 -mean(objective)、被截断的样本掩码与 clip_fraction。clip ' +
      '压平的是目标而不是概率比：超出区间后再往前推得不到好处，但并没有被禁止。',
    params: {
      epsilon: '截断半径。常用 0.1–0.2：太大则一个幸运样本就可能暴冲，太小则学得很慢。',
    },
  },
  GroupRelativeAdvantage: {
    description: '组平均为基准：A_i = r_i - mean(r)',
    details:
      'GRPO 的基准：以组平均取代 PPO 学出来的 critic，基准是算出来的而不是估出来的。同组内的优势加总为 0，这是最快的接线检查；' +
      '一组样本分数全部相同时优势全为 0，这一组学不到东西。expand_index（PolicyRollout 的 episode_ids）' +
      '把优势摊回它涵盖的每一步，normalize 则再除以该组的标准差。',
    params: {
      normalize: '是否再除以组内的母体标准差（除以 n，unbiased=False）。默认关闭，这样算出来的数字还能跟手算对得起来。',
    },
  },
  PreferenceDataset: {
    description: '合成偏好对，分成训练与保留两份',
    details:
      '模拟 RLHF 的偏好数据。每条的真实品质是前 signal_dims 个维度的加权和，品质高的那一笔就是赢家。最后一个维度是快捷方式：' +
      '在训练集里跟品质高度相关，在保留集里则是纯杂讯，所以奖励模型只要抓到它，训练准确率满分、保留集准确率却会掉下来，这就是可重现的奖励作弊。' +
      'shortcut_strength 设 0 就没有快捷方式。',
    params: {
      n_pairs: '训练用的偏好对数量。',
      holdout_pairs: '保留验证用的偏好对数量，只拿来量、不拿来训练。',
      feature_dim: '一个回答的特征维度。',
      signal_dims: '有几个维度承载真实品质。越多越分散，也就越难赢过那条快捷方式。',
      shortcut_strength: '快捷方式维度在训练集里有多响亮。设 0 等于整条拿掉，也就是对照组（保留集准确率会维持在高点）。',
      seed: '数据生成的随机种子，确保可重现。',
    },
  },
  BradleyTerryLoss: {
    description: '从两个奖励分数算出偏好损失、P(w>l) 与准确率',
    details:
      '损失为 -log sigmoid(r_w - r_l)，只有两个分数的差有意义：两边同时加上一个常数，概率完全不变。这就是 RLHF ' +
      '从来不需要人类给绝对分数的原因，也是两个奖励模型的分数不能互相比较的原因。',
    params: {},
  },
  BradleyTerryTrain: {
    description: '在偏好对上训练奖励模型',
    details:
      '以 Bradley-Terry 目标训练一个两层 MLP，每个 epoch 记录损失与两个准确率。两个准确率之间的落差就是奖励作弊：' +
      '模型可以在训练过的那批数据上拿到满分 1.000，学到的却是快捷方式而不是偏好。保留集输入是可选的，没接时保留集的数字是 NaN。' +
      '每个 epoch 也会记录为 run metric：train_loss、train_accuracy，接了保留集时还有 holdout_accuracy，让 sweep 可以依此排序。',
    params: {
      epochs: '在偏好对上跑几轮。够把训练集完全学起来即可。',
      hidden_dim: '奖励头中间层的宽度。',
      lr: '学习率。',
      seed: '训练的随机种子，确保可重现。',
    },
  },

  // ── Data ──
  TensorInput: {
    description: '手动输入张量，或以随机、零、一、arange 填满',
    details: '随机模式的数值由 seed 决定，同一个 seed 每次都得到相同的张量；explicit、zeros、ones、arange 不受 seed 影响。',
    params: {
      shape: '张量形状，以逗号分隔的整数（例如 \'1,4,4\'）',
      dtype: '数据类型',
      value_mode: '张量填充方式',
      values: '巢状值列表（当 value_mode=explicit 时使用）',
      seed: '可重现随机数的种子（当 value_mode=random 时使用）',
    },
  },
  Dataset: {
    description: '加载图像数据集，如 MNIST、CIFAR10',
    details:
      '把变换链接到 train_transform 或 eval_transform 就能控制预处理与数据增强；两个都没接时应用 ' +
      'ToTensor 与 Normalize(0.5)。第一次运行会把文件下载到 data_dir。',
    params: {
      name: '要加载的数据集',
      split: '数据分割',
      data_dir: '下载/保存数据集的目录',
    },
  },
  ImageFolderDataset: {
    description: '从「一个类别一个文件夹」的结构加载自己的图像',
    details:
      '标签依文件夹名称的字母顺序决定，classes 输出也照同一顺序列出。split 决定要读 path 底下哪个子目录；类别文件夹直接放在 ' +
      'path 之下时选「(none)」。类别列表是 path 底下所有分割文件夹（train、val、valid、validation、test）中类别文件夹的排序联集，' +
      '所以某个分割缺少某个类别时，每个类别的编号仍与训练集相同；运行日志会列出缺少的文件夹。' +
      '接上 path 时会取代 path 参数，并排在产生它的节点之后运行。',
    params: {
      path: '放置各个分割的文件夹。相对路径会相对于同时放着 models/ 与 images/ 的数据目录。',
      split: '要加载的子文件夹。如果类别文件夹直接放在 path 底下、没有分割这一层，选「(none)」；这时没有分割可以区分两个 transform 端口，所以接了哪一个就用哪一个，两个都接时以 train_transform 为准。',
    },
  },
  SyntheticDataset: {
    description: '生成 2D 玩具数据集，如同心圆、双月',
    details:
      '底层是 sklearn 的 make_circles / make_moons / make_blobs / ' +
      'make_classification，seed 固定产生的点。三个输出与 CSVReader 相同，TrainTestSplit ' +
      '与分类器节点可以直接接上。',
    params: {
      kind: 'circles 同心圆（线性不可分）；moons 双交错半月；blobs 等向高斯群聚（线性可分）；classification 通用 sklearn make_classification。',
      n_samples: '要生成的样本总数。',
      noise: 'circles/moons：加在点上的高斯噪声标准差。blobs：群集的分散程度（cluster_std = 5 × noise，至少 0.1）。classification：随机翻转标签的比例（sklearn 的 flip_y）。',
      factor: 'circles 内外圈半径比，介于 0 与 1 之间。其他 kind 会忽略。',
      centers: 'blob 群聚的中心数（只在 kind=blobs 时使用）。',
      seed: '可重现用的随机种子。',
    },
  },
  SyntheticSequence: {
    description: '生成整数序列数据集，标签就在序列一端',
    details:
      '其余位置都是不带信息的干扰 Token。recall_first 把答案放在第 1 个位置，依赖距离等于整条序列，是检验 RNN ' +
      '梯度消失的标准任务；recall_last 放在最后一格，距离只有 1。vocab_size 输出等于 n_classes + ' +
      'n_distractors，即下游 Embedding 的 num_embeddings 最小值。',
    params: {
      kind: 'recall_first 答案在第 1 个位置（依赖距离 = seq_len）；recall_last 答案在最后一个位置（依赖距离 = 1）。',
      seq_len: '每条序列的长度 T。调大就是把依赖距离拉远。',
      n_samples: '要生成几笔序列。太少模型会直接背下来，建议上万笔。',
      n_classes: '答案有几种（也就是类别数）。乱猜的准确率是 1/n_classes、乱猜的 loss 是 ln(n_classes)。',
      n_distractors: '干扰 Token 有几种。它们不带任何信息，只负责把答案和输出隔开。',
      seed: '可重现用的随机种子。训练集与测试集请用不同的 seed。',
    },
    outputs: {
      dataset: '序列数据集：每条是 (序列 (seq_len,) int64、标签 int)。',
      vocab_size: '这份数据用到的 Token 种类数（= n_classes + n_distractors）。下游 Embedding 的 num_embeddings 至少要设成这个数。',
    },
  },
  HuggingFaceDataset: {
    description: '从 HuggingFace 加载图像分类数据集',
    details:
      '数据由 HuggingFace 的 datasets 软件包加载，第一次运行需要网络连接。数据集字段不是默认的 image / label ' +
      '时，请设置 image_column 与 label_column；split 也接受 train[:1000] 这种切片写法。',
    params: {
      dataset_name: 'HuggingFace Hub 上的 repo id（例：cifar10、ylecun/mnist、uoft-cs/cifar100）',
      subset: '多 config 数据集的 config 名称（空字符串=不指定）',
      split: '数据分割：train/test/validation，亦支持切片语法（如 train[:1000]）',
      image_column: '图像字段名（不同数据集可能是 image、img、pixel_values）',
      label_column: '标签字段名',
      cache_dir: '覆写 HuggingFace 缓存位置（空=用 ~/.cache/huggingface）',
    },
  },
  KaggleDataset: {
    description: '下载 Kaggle 数据集为 ImageFolder',
    details:
      '需要网络连接与 Kaggle 凭证：环境变量 KAGGLE_USERNAME 与 KAGGLE_KEY，或放在 ~/.kaggle 的 ' +
      'kaggle.json。类别文件夹不在下载内容的根目录时，用 subdir 指到真正的起点。' +
      '文件夹里只有分割文件夹（train、val、test）时会停止运行并要求设置 subdir，否则这些分割会被当成类别。',
    params: {
      dataset_slug: 'Kaggle dataset 的 owner/slug（例：puneet6060/intel-image-classification）',
      subdir: '下载后文件夹内，包含 class 子文件夹的相对路径',
      cache_dir: '覆写 kagglehub 缓存位置（空=用默认）',
    },
  },
  DataLoader: {
    description: '把数据集分成批次，供训练逐批取用',
    details: 'shuffle 每个 epoch 重新排序，用的是由本次运行种子衍生的产生器，所以顺序只取决于种子。',
    params: {
      batch_size: '每批次的样本数',
      shuffle: '每个 epoch 是否随机打乱数据',
      num_workers: '数据加载的子程序数量',
      pin_memory: '把批次放在锁页内存中，加快传到 GPU 的速度（在 CPU 上没有作用）',
      drop_last: '丢掉最后不满一批的数据，让每一批的大小都一样',
      persistent_workers: '在 epoch 之间保持 worker 行程存活。需要 num_workers > 0。',
      prefetch_factor: '每个 worker 预先加载几批数据。num_workers 为 0 时会被忽略。',
    },
  },
  Transform: {
    description: '为数据集装上预处理流程',
    details:
      '把变换链接到 transform 之后，下面三个参数就会被忽略。这个节点是给本身没有 transform 输入端口的数据集用的，例如 ' +
      'HuggingFaceDataset、KaggleDataset 与自定义数据集；Dataset 与 ImageFolderDataset ' +
      '自己就能接变换链。接在 DatasetSplit 的输出上时，流程只应用在那一份切分。' +
      'SyntheticShapes 与 SyntheticSegmentation 会忽略装上去的流程，运行日志会提示这一点。',
    params: {
      resize: '调整大小维度（0 表示不调整）。接上变换链时会被忽略。',
      normalize: '应用归一化（mean=0.5, std=0.5）。接上变换链时会被忽略；数据集统计值的预设组合在 NormalizeTransform。',
      to_tensor: '将 PIL 图像转为张量。接上变换链时会被忽略。',
    },
  },

  ResizeTransform: {
    description: '把每个样本缩放成指定边长的正方形',
    details: '放在 ToTensorTransform 之前。两边都明确指定，所以非正方形的图像会被压扁，不会维持原本的比例。',
    params: {
      size: '缩放后正方形的边长（像素）',
      interpolation: '重采样滤波器。nearest 保留硬边缘（掩码、标签图）；bicubic 在照片上比较锐利。',
    },
  },
  ToTensorTransform: {
    description: 'PIL 图像转成 0~1 的 CxHxW 浮点张量',
    details: '多数变换链的分界：几何与色彩步骤放在它前面，NormalizeTransform 放在它后面。',
  },
  NormalizeTransform: {
    description: '各通道标准化为 (x - mean) / std',
    details: '需要张量，所以放在 ToTensorTransform 之后。预设组合收录 ImageNet、CIFAR-10、CIFAR-100 公布的通道统计值。',
    params: {
      preset: '用来标准化的通道统计值。Half 会把 [0, 1] 映射到 [-1, 1]，也是 CodefyUI 在有预设组合之前一直采用的做法；想重现论文结果时，请选你实际训练的数据集。',
      mean: '每个通道的平均值，以逗号分隔。只给一个值就应用到所有通道。',
      std: '每个通道的标准差，以逗号分隔。只给一个值就应用到所有通道。',
    },
  },
  RandomCrop: {
    description: '先补边，再随机取一个 size x size 的窗口',
    details: 'size 32 配 padding 4 是标准的 CIFAR-10 设置：物体每轮都会偏移几个像素。',
    params: {
      size: '裁切后正方形的边长（像素）',
      padding: '裁切前四边各补上的像素数。设 0 会真的裁出比原图小的窗口；补的量等于想要的位移量时，输出大小会和输入一样。',
      padding_mode: '补上的边框内容。constant 是黑色，reflect 则镜射图像边缘（不会留下人工边框让模型去学）。',
    },
  },
  RandomHorizontalFlip: {
    description: '以概率 p 左右镜射图像',
    details: '用在照片上没问题；但左右有意义的数据（数字、文本）不能这样做。',
    params: {
      p: '每个样本被翻转的概率',
    },
  },
  RandomRotation: {
    description: '随机旋转，角度在 ±degrees 以内',
    details: '角度在范围内均匀抽样。小角度对手写与卫星图像有帮助；角度太大会破坏方向本身就是特征的类别。',
    params: {
      degrees: '旋转范围的半宽（度）。设 15 表示每个样本最多往任一边转 15 度。',
      expand: '放大输出画布，避免角落被裁掉。这会改变图像尺寸，所以下游任何假设固定形状的节点后面都要再接一个缩放。',
      fill: '旋转后空出来的角落要填什么值，单位取决于这一步在链中的位置。在 ToTensor 之前图像是 0-255，数值会取整数（255 是白色，0.5 变成 0）；在 ToTensor 之后是 0-1（1.0 是白色）。两种情况下 0 都是黑色。',
    },
  },
  ColorJitter: {
    description: '随机调整亮度、对比、饱和度与色相',
    details: '默认值（亮度、对比、饱和度 0.4，色相 0.1）是常见 ImageNet 配方采用的数值。',
    params: {
      brightness: '亮度会乘上一个从 [1-b, 1+b] 抽出的系数。设 0 表示禁用。',
      contrast: '范围规则与亮度相同。设 0 表示禁用。',
      saturation: '范围规则与亮度相同。设 0 表示禁用。',
      hue: '色相会平移一个从 [-h, +h] 抽出的量，色环宽度为 1，所以上限是 0.5。请设小一点：超过 0.2 左右，某个类别赖以识别的颜色就不再是那个类别的颜色了。',
    },
  },
  RandAugment: {
    description: '随机挑 num_ops 个操作应用，强度相同',
    details:
      '操作集合是倾斜、平移、旋转、色调分离、曝光过度、色彩、对比、亮度、锐利度、直方图等化、自动对比与 identity。需要 PIL 图像或 ' +
      'uint8 张量，所以放在 ToTensorTransform 之前。',
    params: {
      num_ops: '每个样本要应用几个操作。论文的默认值是 2。',
      magnitude: '所有操作的强度，范围是 0 到 num_magnitude_bins - 1。模型与数据集越大就调越高；小模型配小数据集，通常还没需要 15 就已经欠拟合了。',
      num_magnitude_bins: '强度刻度的分辨率。torchvision 的默认值是 31；改动它会连带改变 magnitude 的意义。',
    },
  },
  ComposeTransform: {
    description: '依端口的顺序把多条变换链合并成一条',
    details:
      '节点接节点本身就会组合，所以只有在两条链分开创建、又要合进同一条流程时才需要它。没接线的端口会跳过，三个端口只接 step_1 和 ' +
      'step_3 就是依序组合这两条。',
    params: {
      steps: '要合并几条链',
    },
  },
  CSVReader: {
    description: '把 CSV 加载为特征、标签与字段名称',
    details:
      '数值字段组成 [N, F] 的 float32 张量；include_columns 会再缩小这个范围，没设置时非数值字段一律舍弃。' +
      'target_column 指定的列位变成字符串标签列表，target_type 设为 number 时则变成浮点数列表；有行缺少目标值时会停止运行并列出数据行编号，打开 ' +
      'drop_missing_target 则改为舍弃这些行。整数标签显示为 \'1\' 而非 \'1.0\'。number 目标中有非数字的值时会停止运行并列出数据行编号。' +
      '特征字段中的 NaN 会保留，并记录警告。没设置 include_columns 时，标题空白的字段（保存时写入的行索引，或每行结尾多一个逗号产生的空列）' +
      '会被跳过，含有任何文本格（例如 \'?\' 或 \'1,000\'）的字段也会被跳过，两者都会在警告中列出。' +
      '文件没有标题行时关掉 skip_header，字段会依序命名为 0、1、2。',
    params: {
      path: 'CSV 文件路径（绝对路径或相对于后端工作目录）。',
      target_column: '标签字段名称（可选）。留空表示没有标签、纯数据加载。',
      target_type: 'class：目标变成字符串类别标签。number：目标变成浮点数列表，用于回归。',
      include_columns: '要保留的特征字段（逗号分隔，可选）。留空表示「除了 target 之外所有数值字段」。',
      drop_missing_target: '丢弃缺少目标值的行，并记录行号。关闭后，遇到这类数据会停止运行并列出行号。',
      skip_header: 'True 代表第一行是字段名称；False 则自动把字段命名为 0、1、2…',
    },
  },
  ColumnSelector: {
    description: '从 2D 张量中挑出指定的列位，依位置或名称',
    details: '用名称挑选时必须连上 columns 输入；indices 与 names 同时设置时以 names 为准。',
    params: {
      indices: '以逗号分隔的字段索引，例：「0,2,3」。当 names 为空时使用。',
      names: '以逗号分隔的字段名称。一旦设置就会盖过 indices，并且需要连上 columns 输入。',
    },
  },
  Normalize: {
    description: '沿指定轴归一化张量，并输出所用的统计量',
    details:
      'zscore = $(x-\\mu)/\\sigma$、minmax = $(x-\\min)/(\\max-\\min)$、unit_norm = ' +
      '$x/\\|x\\|_2$。axis=0 逐列计算，axis=1 逐行计算。整列数值相同时除以 1 而不是 0，结果为 0 而非 NaN。' +
      'stats 接上另一个 Normalize 的统计量时，直接应用、不重新计算：把训练集的 stats 接到测试集的 Normalize。' +
      '此时归一化方法依 stats 而定，mode 不起作用。逐行统计量（axis 1）只属于计算它的那些行，' +
      '所以 axis 1 时接上的 stats 只决定归一化方法，每一行都用自己的统计量归一化。两个节点的 axis 必须相同。',
    params: {
      mode: '归一化方法。',
      axis: '计算统计量的轴。0 = 逐列，1 = 逐行。',
    },
  },
  DatasetSplit: {
    description: '用固定种子把数据集切成训练与验证两份',
    details:
      '先用种子打乱样本索引，同一个种子每次都得到同样的切分。`subset` 会先只保留这么多笔打乱后的样本，' +
      '方便快速实验。两份共用输入数据集的 transform。',
    params: {
      val_fraction: '保留作为验证集的样本比例。0 表示全部归到训练集。',
      subset: '切分前只随机保留这么多笔样本。0 表示全部保留。',
      seed: '打乱用的种子。同一个种子得到同样的切分。',
    },
  },
  TensorDataset: {
    description: '把特征张量与目标配对成数据集',
    details:
      '包装 torch.utils.data.TensorDataset，让 DataLoader 与 TrainingLoop 能用张量训练，例如 CSVReader → TrainTestSplit 的输出。' +
      'target_type 为 number 时目标转成 float32，一维目标会变成 [N, 1]，对齐单一输出的模型，让 MSELoss 逐元素比较。' +
      '为 class 时目标转成给 CrossEntropyLoss 用的 int64 类别索引：标签依排序编号（全是数字时依数值排序），classes 列出这个顺序；' +
      '整数张量则直接视为类别索引。测试集或验证集请把训练集 TensorDataset 的 classes 输出接到本节点的 classes 输入：' +
      '这样即使该切分缺少某个类别，编号仍与训练集一致；出现训练集没有的标签时会停止运行。' +
      '为 token 时目标维持原本形状并转成 int64，例如给 LMCrossEntropyLoss 用的 [N, T] 下一个 token 编号；浮点目标会被拒绝。特征与目标的行数必须相同。',
    params: {
      target_type: 'number：float32 目标，用于回归损失。class：int64 类别索引，用于 CrossEntropyLoss。token：维持原形状的 int64 整数目标，例如给 LMCrossEntropyLoss 用的 [N, T] token 编号。',
    },
    inputs: {
      classes: '可选的类别顺序，用来为标签编号：在测试集的节点接上训练集 TensorDataset 的 classes 输出。',
    },
  },
  TrainTestSplit: {
    description: '把特征与标签切成训练集与测试集',
    details:
      '切分本身呼叫的是 sklearn.model_selection.train_test_split。打开 stratify ' +
      '会让两边维持相同的类别比例，标签不平衡时尤其重要。',
    params: {
      test_size: '保留作为测试集的样本比例，必须大于 0 且小于 1（0 或 1 会让其中一边是空的）。',
      seed: '随机洗牌的种子，方便可重现。',
      stratify: '是否在两边保留每个类别的比例（分层抽样）。',
    },
  },
  KFoldSplit: {
    description: '把 k 折切分中的一折留作验证集',
    details:
      'sklearn.model_selection.KFold 把数据行切成 `n_folds` 折；第 `fold` 折（从 0 起算）成为 x_val/y_val，其余各折成为 x_train/y_train。' +
      '交叉验证就是把 `fold` 从 0 扫描到 n_folds - 1，并依记录的指标排序，例如 RegressionMetrics 的 `r2` 或 Accuracy 的 `accuracy`；' +
      '各变体的平均值就是交叉验证分数。折的切法只取决于 n_folds、shuffle 与 seed，与运行的种子无关，所以每个变体切出的折都相同。' +
      '关掉 `shuffle` 时，每一折是依数据行顺序连续的一段。`stratify` 改用 StratifiedKFold，让每一折维持各类别的比例，需要类别标签。',
    params: {
      n_folds: '折数，至少 2，且不能超过数据行数。',
      fold: '留作验证集的那一折，从 0 到 n_folds - 1。把它扫描过这个范围就是交叉验证。',
      shuffle: '切折之前先打乱数据行。关闭时每一折是连续的一段。',
      seed: '打乱用的种子。同一个种子得到同样的折。',
      stratify: '让每一折维持各类别的比例（StratifiedKFold），需要类别标签。',
    },
    inputs: {
      features: '特征张量 [N, F]。',
      labels: '每个样本的标签或目标值（LIST 或张量）。',
    },
    outputs: {
      x_train: '`fold` 以外各折的特征。',
      y_train: '`fold` 以外各折的标签。',
      x_val: '第 `fold` 折的特征。',
      y_val: '第 `fold` 折的标签。',
    },
  },
  DatasetBatch: {
    description: '从数据集中取出一个批次，输出图像与对应标签',
    details:
      '图像输出形状为 (N, C, H, W)。标签在分类数据集是 (N,) 的类别编号，在分割数据集是 (N, H, W) 的逐像素掩码。' +
      'start_index 超过数据集长度时会绕回开头。',
    params: {
      batch_size: '一次取几笔样本（决定输出的 N）。',
      start_index: '从数据集的第几笔开始取（方便换不同样本观察）。批次超过最后一笔时会绕回开头：10 笔数据、start 8、batch 4 会取 8、9、0、1。',
    },
    inputs: {
      dataset: '来源数据集（例如 Dataset 节点输出的 MNIST）。',
    },
    outputs: {
      images: '图像批次张量，形状 (N, C, H, W)。',
      labels: '对应的标签：分类数据集是 (N,) 类别；分割数据集是 (N, H, W) 的逐像素掩码。',
    },
  },
  RowSelector: {
    description: '从 2D 张量中挑出指定的行，依位置或名称',
    details:
      '用名称挑选时必须连上 labels 输入，张量的每一行对应一个标签；indices 与 names 同时设置时以 names 为准。' +
      '一个名称会选出所有带有该标签的列，例如 labels 为 [cat, dog, cat] 时 names=cat 得到两行；多个名称时依名称列出的顺序输出。' +
      '要依条件（例如分数 > 80）筛选，请用 EDU 软件包里的 FilterRows。',
    params: {
      indices: '逗号分隔的行索引，例如 \'0,2,3\'。当 `names` 留空时使用。',
      names: '逗号分隔的行名称，每个名称选出所有带有该标签的列。设置时优先于 `indices`，且需要连上 `labels` 输入。',
    },
    inputs: {
      tensor: '输入的 2D tensor [rows, cols]。',
      labels: '可选的行标签列表——用 `names` 选择行时需要连上。',
    },
    outputs: {
      tensor: 'shape [len(selected_rows), cols] 的 tensor。',
    },
  },
  SyntheticSegmentation: {
    description: '生成图像与逐像素掩码的数据集',
    details:
      '每张是单通道小图，上面随机画一到两个形状；掩码逐像素标记 0 为背景、1 为圆形、2 为方形，规模小到能在 CPU 上训练 UNet。' +
      '全部由 seed 在内存中生成，不需要下载；训练集与测试集请用不同的 seed。',
    params: {
      image_size: '正方形图像边长（像素）。CPU 上建议 32–96。',
      n_samples: '产生几张图像。',
      noise: '加到图像上的高斯杂讯强度（不影响掩码）。',
      seed: '随机种子；换 seed 换一批不同的图（train / test 用不同 seed）。',
    },
    outputs: {
      dataset: '分割数据集：每条是 (图像 (1,H,W) float、掩码 (H,W) 整数，0/1/2 三类)。',
    },
  },
  SyntheticShapes: {
    description: '生成小图数据集，每张有一个柔和光斑',
    details:
      '图像为单通道，数值归一化到 [-1, 1]，也就是扩散模型训练惯用的范围。每个光斑是暗背景上的高斯函数，位置与大小由 seed 决定。' +
      '每条附一个固定为 0 的假标签，可以直接通过 DataLoader。',
    params: {
      image_size: '正方形图像边长（像素）。扩散在 CPU 上偏慢，建议 16–32。',
      n_samples: '产生几张图像。',
      seed: '随机种子，决定这批光斑的位置与大小。',
    },
    outputs: {
      dataset: '图像生成数据集：每条是 (图像 (1,H,W) float、范围 [-1,1])。',
    },
  },

  // ── Training ──
  Optimizer: {
    description: '把梯度变成权重更新：9 种算法',
    details:
      '共 9 种 torch 算法。超参数只会在接受它的算法下出现（momentum 属于 SGD 与 RMSprop，betas 属于 ' +
      'Adam 家族，amsgrad 只有 Adam 与 AdamW）；weight_decay 设成非 0 却选了没有这个参数的算法（如 ' +
      'Rprop）会直接失败，而不是悄悄忽略。',
    params: {
      type: '优化器算法',
      lr: '学习率',
      weight_decay: '权重衰减（L2 惩罚）',
      momentum: '动量系数（0 = 单纯的梯度下降）',
      betas: 'Adam 家族用来计算梯度与梯度平方移动平均的系数，格式为「beta1, beta2」',
      eps: '加在分母上的项，用来维持数值稳定。Adagrad 会沿用自己的 1e-10 默认值，不受此设置影响。',
      amsgrad: '使用 Adam 的 AMSGrad 变体',
      nesterov: 'Nesterov 加速梯度。需要 momentum > 0 且 dampening = 0。',
      dampening: '施加在动量项上的阻尼',
    },
  },
  Loss: {
    description: '交叉熵、MSE、BCE 等 11 种损失函数',
    details:
      '共 11 种 torch 损失函数。只有部分类型接受的选项（label_smoothing、类别权重、ignore_index、' +
      'pos_weight）只会在适用的类型下出现。在 TrainingLoop 里，CrossEntropyLoss 与 NLLLoss 遇到逐 token 的 ' +
      'logits [B, T, V] 搭配 [B, T] 类别目标时，会对每个 token 取平均，结果与 LMCrossEntropyLoss 相同：' +
      '输出的前两个维度与目标相符时，类别视为在最后一维。通道在前的输出 [B, C, L] 搭配 [B, L] 目标，' +
      '则照 torch 的读法处理。',
    params: {
      type: '损失函数类型',
      label_smoothing: '把 one-hot 目标变得平滑一些：0 表示硬目标，0.1 是常见的正则化强度',
      reduction: '如何合并每个样本的损失：mean（平均）、sum（加总）或 none（维持逐样本）',
      weight: '各类别的权重，以逗号分隔，例如两类不平衡时可用「1, 5」。留空表示每个类别权重相同。',
      ignore_index: '不计入损失、也不产生梯度的目标值，例如 padding 标签',
      pos_weight: '正类别的权重，可以是单一数字或每个输出各一个。留空表示不加权。',
    },
  },
  TrainingLoop: {
    description: '训练模型指定的轮数，输出训练后的模型与 loss',
    details:
      '验证、早停、学习率排程、梯度裁剪、混合精度与梯度累积都是选用。接续训练是把 CheckpointLoader.epoch 接到 ' +
      'start_epoch：轮数编号是整段训练的绝对值，losses 只涵盖这次运行跑过的轮。按停止会写出中断检查点并返回已算出的曲线，' +
      '不会报错。',
    params: {
      epochs: '训练 epoch 数量',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
      early_stopping_patience: '监控的指标未改善 N 个 epoch 后停止（0 = 禁用）',
      monitor: '早停监控的指标。val_loss：越低越好（默认）。val_accuracy：越高越好，仅在使用分类损失函数（CrossEntropyLoss/NLLLoss，或单一输出模型搭配 BCEWithLogitsLoss）且有接上 val_dataloader 时才会记录；两者缺一就会退回 val_loss 并记录警告，而不是去监控一个从未被算出来的数值。',
      checkpoint_every: '每 N 个完整 epoch 存一次检查点，让服务器崩溃时最多只损失 N 个 epoch，而不是整次运行。与 CheckpointSaver 互相独立，恢复方式也相同：把 CheckpointLoader.epoch 接到 start_epoch。每个检查点大小大约是模型加上优化器状态（常常是模型本身的好几倍），而且是在训练线程上同步写入；大模型搭配偏低的 N、跑很长的训练，运行完之前可能会用掉好几 GB 磁盘空间，因为运行中的任务当前没有机制限制这件事（0 = 禁用）',
      grad_clip_norm: '最大梯度范数裁剪（0 = 禁用）',
      batch_metrics: '同时把每一批的损失记录成 train_loss_batch 这条序列（默认关闭：每批一行数据量相当可观）',
      precision: '混合精度。bf16 在 Ampere 以后的显卡上可以把 activation 内存用量大约减半，其他都不用改；fp16 则是给更旧的显卡用的，会额外搭配 loss scaler。val_accuracy 会用跟这个相同的精度计算（不会强制转成 fp32），才能跟 val_loss 维持可比较性——但精度较低的 logit 在接近平手时可能让 argmax 换边，让量出来的准确率有些微变动。设备做不到的话会自动退回 fp32 并记录下来。',
      accumulate_steps: '累积这么多批之后才做一次优化器更新，同时把每一批的损失除以同一个数字。batch_size 8 搭配 4，梯度会等同于 batch_size 32，但内存里同时只放 8 笔（1 = 关闭）。',
      max_steps: '总共跑满这么多次优化器更新后就停止，不论 epochs 设置为何。算的是优化器更新次数而不是批次数，所以不管 accumulate_steps 设多少意思都一样（0 = 不限制）',
      log_interval: '打开批次指标时，每 N 批记录一次。长时间运行时调高可以让计算图稀疏一点。',
      scheduler_step: '学习率排程器何时前进（#297）。epoch 是历史行为；optimizer_step 会在每次优化器更新后走一步 — 以步数计价的排程（warmup_cosine、total_steps = max_steps 的 OneCycleLR）在步数预算的运行里需要这个模式。ReduceLROnPlateau 由指标驱动，两种模式下都维持每 epoch 一步。这个设置同时决定 LRScheduler 节点上每一个长度（T_max、total_steps、step_size）的单位是什么，以及排程长度提醒是拿哪一把尺去量：epoch 模式量的是 epoch 数，optimizer_step 模式量的是这次运行的优化器步数预算（#308）。',
      log_grad_norm: '每 log_interval 个优化器步记录一次裁剪前的全局梯度范数（grad_norm 序列；设置 grad_clip_norm 时另记 grad_norm_clipped）— loss 突波与稳定性鉴识的原料（#298）。',
      log_update_ratio: '每 log_interval 个优化器步记录 ||lr×grad|| / ||weights||（全局近似）为 update_ratio 序列 — 学习率健康度的经典信号，约 1e-3 是常见的健康量级（#298）。',
      val_every_steps: '每 N 个优化器步在接入的 val_dataloader 上做一次训练中途验证，记录 val_loss_step 序列（0 = 关闭）。epochs=1 + max_steps 的跑法里，这是获取验证「曲线」而非单一终点的唯一方式（#298）。',
      checkpoint_every_steps: '每 N 个优化器步存一个周期检查点（0 = 关闭）。步数里程碑快照是研究能力涌现的原料；单 epoch 的跑法里每 epoch 检查点永远不会触发（#298）。每个文件存的是已完成的 epoch 数，从它续训会重跑保存当下那个 epoch。文件大小警告同 checkpoint_every。',
      deterministic: '要求 PyTorch 使用确定性的运算核心。没有确定性实作的运算会发出警告，而不会让运行失败。',
      tensorboard: '同时把指标写成 TensorBoard 事件文件，放在这次运行专用的文件夹里。用 `tensorboard --logdir <路徑>` 打开；该路径会列在这次运行的产出文件中。',
      strategy:
        'single：在单一程序中训练（默认）。ddp：在排入 worker、指派两张以上 GPU 的运行中，每张卡一个程序，以 DistributedDataParallel 一起训练同一个模型；batch_size 是每张卡的批量大小。其他情况（画布、这台服务器、只有一张卡、导出的脚本）ddp 会在单一程序中训练，并留下提示。',
    },
    outputs: {
      optimizer:
        '这次运行实际用来训练的优化器。接到 CheckpointSaver.optimizer，保存来源就是画面上看得到的连接（#148）：输入的优化器可用时就是同一个对象，' +
        '参数对不上模型时则是重新创建的那一个；这种情况下从 Optimizer 节点接到 CheckpointSaver 会存到从未训练过的状态。' +
        '早停恢复最佳权重之后，优化器状态仍是最后一个 epoch 的。',
      grad_norms: '这次呼叫每一个优化器步裁剪前的全局梯度范数，一步一个值（不受 log_interval 稀疏化影响）。log_grad_norm 关闭时为空张量。',
    },
  },
  EvaluateModel: {
    description: '分类模型在数据集上的准确率，附答对数与总数',
    details:
      '以批次跑完整个数据集，对每条取 argmax 与标签比较。单一输出的模型（[B, 1] 或 [B]，例如用 BCEWithLogitsLoss 训练的）视为二元分类：logit 大于 0 预测为类别 1。标签可以是 [N] 或 [N, 1]。' +
      '准确率同时会以 eval_accuracy 指标记在指定的 step 上，' +
      '同一张图有两颗 EvaluateModel 就要设不同的 step，否则会盖掉彼此的点。',
    params: {
      batch_size: '评估时每批跑几笔（不影响结果，只影响速度/内存）。',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
      precision: '前向传播用的混合精度。bf16 在 Ampere 以后的显卡上可以把 activation 内存用量大约减半，其他都不用改；fp16 则是给更旧的显卡用的。不论选哪一种，参数都维持 fp32；但降精度的前向传播仍可能让量出来的准确率有些微变动（精度较低的 logit 在接近平手时可能让 argmax 换边），所以要回报的准确率应该用 fp32 这个数字。设备做不到的话会自动退回 fp32 并记录下来。',
      step: 'eval_accuracy 这个指标记录时使用的 step 值。同一张图里有多个 EvaluateModel 节点时（例如微调前后的比较），需要各自设置不同的 step，否则会在计算图上互相覆盖。',
    },
  },
  BackwardOnce: {
    description: '标记反向传播的起点，张量原样输出',
    details:
      'Backward 模式是工具栏上的开关。打开时，引擎会对这里输出的张量取合成标量 $\\mathcal{L} = ' +
      '\\sum(\\text{input})$ 再做反向传播；关闭时节点照样运行，只是原样传递、没有副作用。',
  },

  FreezeParameters: {
    description: '依名称前缀冻结或解冻参数',
    details:
      '对名称以 match 中任一前缀（以逗号分隔，空白表示全部）开头的参数设置 requires_grad；打开 invert 时改为作用在不符合的参数上：' +
      'match 填分类头的前缀并打开 invert，就是只训练分类头。模型就地修改后原样往下传。report 列出当前冻结与可训练的参数张量数与参数数，' +
      '并列出没有对到任何参数的前缀。',
    params: {
      mode: 'freeze 关闭 requires_grad，unfreeze 打开',
      match: '以逗号分隔的参数名称前缀；空白表示全部',
      invert: '改为作用在不符合前缀的参数上',
    },
  },
  LRScheduler: {
    description: '训练中改变学习率：10 种排程',
    details:
      '共 10 种排程，含 StepLR、CosineAnnealingLR、ReduceLROnPlateau、OneCycleLR 与 ' +
      'warmup 系列。step_size、T_max、total_steps 的单位由 TrainingLoop 的 ' +
      'scheduler_step 决定：默认是轮数，另一种是优化器步数。长度大于整段训练时排程跑不完。',
    params: {
      type: '排程器类型',
      step_size:
        'StepLR：每隔多久降一次学习率。MultiStepLR（milestones 留空时）：在此值的 1、2、3、4 倍处各降一次。单位跟着 TrainingLoop.scheduler_step 走（#308）：默认的 epoch 模式算的是 epoch（不是 batch），optimizer_step 模式算的是优化器步数。两种模式下都必须小于整次运行在该单位下的长度，否则第一次下降永远不会发生，整次运行都在同一个学习率上跑。',
      gamma:
        'StepLR、MultiStepLR、ExponentialLR 的衰减因子；ReduceLROnPlateau 也拿它当 factor。',
      T_max:
        'CosineAnnealingLR：一个 cosine 周期的长度。单位跟着 TrainingLoop.scheduler_step 走（#308）：默认的 epoch 模式单位是 epoch，要设成和 TrainingLoop.epochs 一样；optimizer_step 模式单位是优化器步数，要改成设成整次运行的步数预算（有设 max_steps 就是它，否则是 epochs × 每个 epoch 的批次数 ÷ accumulate_steps）。两种模式下设小了会让周期提早结束、cosine 曲线再往上翻，运行的尾段学习率反而是升的；设大了则是只走到曲线中途、结束时学习率还很高。两者通常会少掉几个百分点的准确率，而且画面上完全看不出来是排程造成的。这里刻意不强制：截断的排程本来就是合理选择。CosineAnnealingWarmRestarts 会把这个值当成 T_0（第一次重启前的周期长度），那种情况下设成和整次运行的长度一样反而永远不会重启。',
      milestones:
        'MultiStepLR：以逗号分隔的降速点，例如 "30, 80"，单位与 step_size 相同。留空则沿用旧规则：step_size 的 1、2、3、4 倍。',
      eta_min: 'CosineAnnealingLR / CosineAnnealingWarmRestarts：cosine 曲线降到的最低学习率。',
      T_mult: 'CosineAnnealingWarmRestarts：每次重启后的周期是前一个的几倍长。1 表示每个周期都是 T_max。',
      mode:
        'ReduceLROnPlateau：监看的指标应该下降还是上升。min 跟着验证损失（没有接 val_dataloader 时改看训练损失）；max 跟着 val_accuracy，需要接 val_dataloader 并使用分类损失。',
      patience: 'ReduceLROnPlateau：监看的指标（见 mode）连续几个 epoch 没有进步，才把学习率乘上 gamma。',
      threshold: 'ReduceLROnPlateau：损失要进步多少比例才算变好（1e-4 = 0.01%）。',
      min_lr: 'ReduceLROnPlateau：学习率不会降到这个值以下。',
      max_lr: 'OneCycleLR 的最大学习率',
      pct_start: 'OneCycleLR：整个周期中把学习率升到 max_lr 所占的比例，之后开始退火。',
      total_steps:
        'OneCycleLR：整个 one-cycle 排程的长度；warmup 家族也用这个值当总长（暖身斜坡 + 衰减）。单位跟着 TrainingLoop.scheduler_step 走（#308）：默认的 epoch 模式是 epoch 数，要填 TrainingLoop.epochs，不是 batch 数（OneCycleLR 官方文件讲的 step 是 batch）；optimizer_step 模式下它就是那个步数，要填整次运行的步数预算：有设 max_steps 就是它，否则是 epochs × 每个 epoch 的批次数 ÷ accumulate_steps。默认值 1000 远大于一般的 epoch 数，在 epoch 模式照着不改就只会走到周期的开头：学习率稍微升上去，然后从来不会退火下来。',
      warmup_steps:
        'warmup_cosine / warmup_linear / constant_with_warmup：先以线性斜坡从 ~0 升到优化器学习率的步数，之后才进入衰减段。以「排程器步」计价 — 搭配 TrainingLoop 的 scheduler_step=optimizer_step 并把 total_steps 设成该跑的 max_steps，「暖身 100 步再在 1500 步内退火」才是字面意思（#297）。默认的 scheduler_step=epoch 模式下一个排程器步就是一个 epoch，所以默认的 100 在只跑 5 个 epoch 的运行里斜坡根本爬不完，整次运行都不会用到你设置的学习率（#308）。',
    },
  },

  // ── IO ──
  ImageReader: {
    description: '读取图像为 (C,H,W) 张量，值域 [0,1]',
    details:
      '只写文件名时会先找上传图像目录，找不到才依原样相对于运行图的行程工作目录解析。resize 设为 0 就保留原尺寸。' +
      '把训练数据集用的变换链接到 transform，图像就会以相同方式预处理，此时 resize 与 [0, 1] 转换不再应用。' +
      'add_batch_dim 会输出 (1, C, H, W)，可直接送进需要批次维度的模型。',
    params: {
      path: '选择已上传的图像，或上传新文件',
      mode: '加载图像的色彩模式（L = 灰阶）',
      resize: '缩放为 (resize, resize) 正方形（0 = 不缩放）。接上变换链时会被忽略。',
      add_batch_dim: '输出 (1, C, H, W)，图像可直接送进需要批次维度的模型',
    },
  },
  ImageWriter: {
    description: '把图像张量保存为 PNG/JPEG/BMP/TIFF',
    details:
      '副文件名跟着选定的格式走（.jpeg 与 .tif 会照原样保留）。相对路径会写到数据目录下的 output 文件夹。超过一张的 (N, C, H, W) 批次会每张各写一个文件，' +
      '文件名后加上补零的编号（shape_0.png、shape_1.png……）；先前较大批次留下的文件不会删除。' +
      '浮点数值视为 [0, 1] 并裁切到这个范围，有负值时会在运行日志留下警告；uint8 图像视为 0-255。' +
      '把 directory 接到 ImageBatchReader 的 directory，就能在写完之后读回这些文件。',
    params: {
      path: '输出文件路径',
      format: '图像格式',
    },
  },
  VideoWrite: {
    description: '把帧张量编码成 mp4 或 gif，写入媒体目录',
    details:
      '输入可以是 (T, C, H, W) 或 (T, H, W, C)。PATH 上有 ffmpeg 运行文件就输出 mp4，没有就退回 ' +
      'Pillow 输出 gif。同名文件会被覆盖；另外输出可在编辑器嵌入播放的参照与中间帧的 PNG。',
    params: {
      filename: '媒体目录下的文件名（可含子文件夹）；副文件名依格式决定，同名会覆写',
      format: 'auto：PATH 上有 ffmpeg 则 mp4，否则 gif。gif 永远可用；mp4 需要安装 ffmpeg',
      fps: '播放帧率（每秒帧数）。mp4 照原值保存；gif 的帧间隔以 1/100 秒为单位，所以会取整成 100/n（24 → 25、30 → 33.3，最高 50），video 输出回报的是取整后的帧率',
      resize: '输出高度（像素），等比缩放、最近邻（0 = 原始大小）；96px 的研究画面放大 2-3 倍较易观看',
    },
  },
  VideoLoad: {
    description: '解码影片为帧张量 (T,3,H,W)、fps 与帧数',
    details:
      '帧是 float、值域 [0,1]。mp4 与 webm 走 ffmpeg 运行文件解码，gif 走 Pillow。相对路径以媒体目录为基准，' +
      '也就是 VideoWrite 的输出位置。没设 max_frames 时，长影片会整支载进内存。',
    params: {
      path: '影片文件：绝对路径，或相对于媒体目录',
      max_frames: '最多解码帧数（0 = 全部）；未设上限的长片会整段加载内存',
      stride: '每 N 帧取 1 帧（fps 输出会等比例下降）',
    },
  },
  ImageBatchReader: {
    description: '把目录下每张图像堆成 (N, C, H, W)',
    details:
      '符合 glob 样式的文件依文件名排序读入，并全部缩放成同一个正方形尺寸才能堆叠；开不起来的图像会跳过。max_images 可限制读取张数。' +
      '接到 transform 的变换链（训练数据集的 eval_transform）会取代 resize 与 [0, 1] 转换，批次的预处理就和训练数据完全相同；' +
      '此时每张图像处理后的尺寸必须一致。接上 directory（ImageWriter 的 directory 输出）时会取代 directory 参数，并在写入之后才运行；' +
      '规则相同，必须位于数据目录或示例目录之内。',
    params: {
      directory: '包含图像文件的目录',
      pattern: '文件比较模式（如 *.png、*.jpg）',
      resize: '将所有图像调整为此正方形大小（批次处理必需）。接上变换链时会被忽略。',
      max_images: '最大加载图像数（0 = 全部）',
      mode: '色彩模式',
    },
  },
  FileReader: {
    description: '读文本或 CSV 文件为字符串，数值 CSV 另出张量',
    details:
      'csv 模式把数值行转成 2D 浮点张量，只要有一格不是数字或某一行的列数不同，张量输出就是空的，运行日志会指出是哪一行；text 模式恒为空。相对路径落在 graphs ' +
      '目录（项目模式下是 assets/data），项目数据目录以外的文件一律拒读。',
    params: {
      path: '文件路径',
      mode: '读取方式',
      encoding: '文本编码',
      csv_header: 'CSV 是否有标题行（加载为张量时跳过）',
    },
  },

  ModelSaver: {
    description: '把模型权重或整个模块保存为文件',
    details:
      'state_dict 模式只存权重，也是默认；full_model 模式把整个模块 pickle 起来，遇到定义在函数内的层类别会直接拒存。' +
      '路径用 .pth 也可以，safetensors 只支持 state_dict，相对路径会写到 models 目录。',
    params: {
      path: '输出文件路径（.pt、.pth 或 .safetensors）',
      save_mode: '保存模式：state_dict（推荐）或完整模型',
      format: '文件格式：pytorch（.pt/.pth）或 safetensors（.safetensors）',
    },
  },
  ModelLoader: {
    description: '从文件加载权重到模型，或直接加载整个已保存的模型',
    details:
      'state_dict 模式要接上模型，可读 .pt、.pth 或 .safetensors。full_model 模式在 torch ' +
      '受限的 unpickler 下重建整个模块，只接受原生 torch.nn 层与 CodefyUI 自己的层，其余一律拒绝，' +
      '包含自定义节点与插件的类别。文件中的张量名称与模型完全对不上时会拒绝加载；strict 关闭时若只加载一部分，' +
      '运行日志会列出跳过的张量。',
    params: {
      path: '权重文件路径（.pt、.pth 或 .safetensors）',
      load_mode:
        '加载模式：state_dict（需要模型输入）或 full_model 完整模型。full_model 会重建保存中的模块本身，并且在 torch 的受限反序列化器下读取，因此只接受由标准 torch.nn 层与 CodefyUI 自己的层组成的模型，其余一律拒绝 —— 包含来自自定义节点或插件的类别，以及除了 transformer 层会存下的那两个 torch 激活函数以外的任何函数',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
      strict: '是否严格要求 state_dict 中的键值匹配（仅 state_dict 模式）',
    },
  },
  CheckpointSaver: {
    description: '存下模型、优化器、epoch 与损失历史',
    details: '学习率排程与 fp16 损失缩放状态在对应输入有接线时也会一并存入。相对路径会写到 models 目录，CheckpointLoader 读的是同一种格式。',
    params: {
      path: '输出检查点文件路径',
      epoch: '要存进检查点的 epoch 数：已完成的 epoch 数，CheckpointLoader.epoch 会把它交回 TrainingLoop.start_epoch。有接上 epoch 输入时以输入为准，忽略这个参数',
    },
  },
  CheckpointLoader: {
    description: '恢复模型与优化器，输出保存时的 epoch',
    details:
      'epoch 输出接到 TrainingLoop.start_epoch，损失历史与 fp16 损失缩放状态也会一并输出。只有 ' +
      'lr_scheduler 接上 LRScheduler 时才会恢复排程位置；没接就丢弃并提示，改由 TrainingLoop 重放 ' +
      'start_epoch 步数推算。',
    params: {
      path: '检查点文件路径',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
    },
  },
  Inference: {
    description: '以 eval 模式对模型做前向传播，不计算梯度',
    details:
      'eval() 与搬到指定设备这两件事都直接作用在接进来的模型上，节点结束后仍然有效。' +
      '浮点输入会转成模型的 dtype（float64 数据在任何设备上都能用）；整数输入原样传入，供以 Embedding 开头的模型使用。',
    params: {
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
    },
  },
  GraphInput: {
    description: '宣告这张图的具名输入，输出外部传进来的值',
    details:
      'API 呼叫端以 POST /api/graph/run 提供值；在画布上运行时改用 default 参数。要接一个 Start 节点进来，' +
      '这个节点才会运行。type=image 时 API 传 base64，画布则读服务器本机的文件路径。',
  },
  GraphOutput: {
    description: '宣告这张图的具名输出，返回接进来的值',
    details: 'POST /api/graph/run 会以这个节点的 name 为键返回该值，CLI 运行器读的是同一份契约。',
  },

  // ── Data Flow ──
  Switch: {
    description: '依从 0 开始的索引，转发其中一个输入',
    details:
      'selector 参数决定要转发哪个输入；selector 端口有接线时，改用运行时算出的值。接上最后一个空输入时会再多出一个。' +
      '索引超出范围或指到没接线的输入时，运行会停止并报告错误。用参数选择时，只接到未选输入的节点不会运行；' +
      '用端口选择时，要到运行中才知道选哪个，所以所有已接线的输入都会先算完。',
    params: {
      selector: '要转发的输入索引（从 0 开始）；selector 端口有接线时以端口的值为准',
      inputs: '可选择的输入数量',
    },
  },
  Map: {
    description: '对列表中的每个元素各跑一次子图，收集成结果列表',
    details:
      'subgraph 参数填的是已保存的预设组合名称；它的第一个对外输入接收每个元素，第一个对外输出就是该元素的结果。一个元素算一个工作单位，' +
      '中途停止会在元素之间中断并返回已完成的部分。',
    params: {
      subgraph: '要应用到每个元素的子图/预设组合名称',
    },
  },
  Reduce: {
    description: '把列表聚合成单一值：总和、平均、最小、最大',
    details:
      'operation 可选 sum、mean、min、max、concat、stack、first、last，dim 只对 concat 与 ' +
      'stack 有作用。除了 first 与 last 之外，元素必须是数值或张量，空列表会直接报错。',
    params: {
      operation: '聚合运算',
      dim: 'concat/stack 运算的维度',
    },
  },

  // ── Tensor Operations ──
  Permute: {
    description: '重新排列张量的维度顺序',
    params: {
      dims: '新的维度顺序（逗号分隔整数）',
    },
  },
  Squeeze: {
    description: '移除张量中大小为 1 的维度',
    params: {
      dim: '要压缩的维度（-1 表示全部）',
    },
  },
  Unsqueeze: {
    description: '在指定位置插入一个大小为 1 的维度',
    params: {
      dim: '要插入的维度位置',
    },
  },
  Add: {
    description: '两个张量逐元素相加，支持广播',
    params: {
      alpha: 'tensor_b 的乘数：a + alpha * b',
    },
  },
  Multiply: {
    description: '两个张量逐元素相乘，支持广播',
  },
  MaskedFill: {
    description: '把掩码标记的位置换成常数，默认 $-\\infty$',
    details:
      '放在 Softmax 之前：因为 $e^{-\\infty} = 0$，被挡住的位置会拿到恰好 0 的概率，其余位置重新归一化后加总仍为 1。' +
      '改在 softmax 之后才归零，该列就不再加总为 1。每一行至少要留一个位置不遮：整行都是 $-\\infty$ 时，' +
      'softmax 会得到 NaN。输入张量必须是浮点数。',
    params: {
      value: '填入被遮住位置的值。-inf 是注意力的标准做法（softmax 之后变成 0）；zero 与 custom 用于非注意力的掩码，不会得到正确的注意力权重。',
      custom_value: '当 value 选 custom 时实际填入的数值。',
    },
  },
  MatMul: {
    description: '两个张量的批次矩阵乘法',
    details: '行为同 torch.matmul：最后两维做矩阵相乘，前面的维度会以批次方式广播。两个一维输入则得到内积。',
  },
  Mean: {
    description: '沿一或多个维度取平均',
    params: {
      dim: '要缩减的维度（逗号分隔整数）；留空则对所有元素取平均',
      keepdim: '是否保留被缩减的维度',
    },
  },
  Softmax: {
    description: '沿指定维度把分数转成加总为 1 的概率',
    details: '$\\text{softmax}(x_i) = \\frac{e^{x_i}}{\\sum_j e^{x_j}}$，计算时会先减去最大值，避免数值过大而溢出。' +
      '某个切片的分数全是 $-\\infty$（整行被遮住）时没有最大值可减，结果会是 NaN。',
    params: {
      dim: '要应用 Softmax 的维度',
    },
  },
  Split: {
    description: '沿指定维度把张量切成数个块',
    details: '切法同 torch.chunk，维度长度无法整除时最后一块会比较小，也可能切出的块比输出端口还少。',
    params: {
      chunks: '要切分的块数',
      dim: '要切分的维度',
    },
  },
  Stack: {
    description: '沿新的维度把两个张量叠起来',
    details: '两个张量的形状必须相同。',
    params: {
      dim: '要堆叠的维度',
    },
  },
  TensorCreate: {
    description: '依指定形状创建张量：零、一、随机值或常数',
    details: 'arange 只会用到 shape 的第一个数字，输出一维浮点张量。',
    params: {
      shape: '张量形状（逗号分隔整数）',
      fill: '填充方法',
      value: '填充值（仅 full 模式）',
      requires_grad: '张量是否需要梯度',
    },
  },
  Argmax: {
    description: '沿指定维度取最大值的索引',
    params: {
      dim: '沿哪一维取 argmax。分割输出 (N,C,H,W) 取类别用 dim=1。',
      keepdim: '是否保留被取的那一维（长度变 1）。',
    },
    inputs: {
      tensor: '输入张量（通常是 logits）。',
    },
    outputs: {
      tensor: 'argmax 后的索引张量（少掉被取的那一维）。',
    },
  },
  ScalarMultiply: {
    description: '把张量的每个元素乘上一个常数',
  },
  TensorStats: {
    description: '张量的形状、最小、最大、平均、总和与标准差',
    details: '每项统计各有输出端口，report 也会印进运行 Log；张量本身原样传出，可直接插在任何连接上。std 是母体标准差（除以 N）。float32 与 float64 输入维持原本类型，与同一条连接上的 Mean 节点结果相同；' +
      '整数、布林与半精度输入改以 float64 计算。precision 只影响 report 文本。',
    params: {
      precision: 'report 文本的小数字数（标量端口不四舍五入）',
    },
    inputs: {
      tensor: '要统计的张量',
    },
    outputs: {
      tensor: '输入张量，原样传出',
      shape: '形状文本，例如 (1, 2, 48, 48)',
      numel: '元素个数',
      min: '最小元素',
      max: '最大元素',
      mean: '所有元素的平均',
      sum: '所有元素的总和',
      std: '母体标准差（除以 N）',
      report: '以上全部合成一段文本',
    },
  },

  // ── Utility ──
  Print: {
    description: '把值印到主控台，并原样传出',
    params: {
      label: '标签前缀',
    },
  },
  PythonScript: {
    description: '在画布上写 Python，返回以端口为键的字典',
    details:
      '脚本要定义 run(inputs, params)；返回的不是字典时视为 out1。只能碰 collections、itertools、' +
      'json、math、numpy、re、statistics、torch，限制的是能导入哪些函数库，不是它们能做什么：这是安全防护，不是沙箱，' +
      '代码以你的权限在 CodefyUI 行程内运行，只跑你信任的脚本。此节点不缓存，每次都重跑。' +
      '输入张量与产生它的节点共用同一块内存，所以原地修改（x += 1、x[0] = 0、x.add_(1)）会报错；' +
      '请创建新张量（x = x + 1，或先 x = x.clone()）。',
    params: {
      code: '定义 run(inputs, params) 的 Python 源码。每次编辑都会依 Tier-0 政策检查。',
      input_ports: '输入端口 in1..inN 的数量（1..8）',
      output_ports: '输出端口 out1..outN 的数量（1..8）',
      input_types: '每个输入端口的数据类型，以逗号分隔。列得比端口少时，最后一项会沿用到其余端口。',
      output_types: '每个输出端口的数据类型，以逗号分隔。ANY 可接到任何地方；填入实际类型则可让流程验证器替你检查接线。',
    },
  },
  Reshape: {
    description: '将张量重塑为指定形状',
    params: {
      shape: '目标形状，以逗号分隔的整数（例如 \'-1,784\'）',
    },
  },
  Concat: {
    description: '沿指定维度串接两个张量',
    params: {
      dim: '串接的维度',
    },
  },
  Visualize: {
    description: '把数据画成折线、直方图、热图或图像',
    details:
      '图由 matplotlib 绘制。line 遇到 K 不超过 12 的二维 [K, N] 输入时，每一行画成一条序列并附图例（series 0 到 series K-1），' +
      '其他多维数据则和 histogram 一样先摊平成一条曲线。heatmap 会把一维输入折成方形格子，' +
      'image 则把 (N, C, H, W) 或 (N, H, W) 批次排成网格。',
    params: {
      title: '计算图标题',
      plot_type: '要生成的计算图类型',
    },
    inputs: {
      data: '要视觉化的数据（张量、列表或 numpy 数组）。画 line 时，K ≤ 12 的 [K, N] 张量每一行各是一条序列。',
    },
  },

  Flatten: {
    description: '从 start_dim 起把张量的维度展平',
    details: '底层是 nn.Flatten，从 start_dim 到最后一维全部合并成一维。',
    params: {
      start_dim: '开始展平的维度',
    },
  },
  Linear: {
    description: '全连接层：$y = xW^T + b$',
    details: '底层是 nn.Linear，也叫密集（dense）层。in_features 必须等于输入张量的最后一维。',
    params: {
      in_features: '输入特征大小',
      out_features: '输出特征大小',
    },
  },
  SequentialModel: {
    description: '在架构编辑器里组出网络',
    details:
      '在节点上双击可编辑层的连接图。它是 DAG，除了直线堆叠，也支持分支与合并（Add、Concat、Multiply、Subtract、' +
      'Mean、Stack）；建出的模块可接到 Optimizer 与 TrainingLoop。',
    params: {
      layers: '层定义的 JSON 数组',
    },
  },
  Embedding: {
    description: '把整数索引对应到可训练权重矩阵 $W$ 的列',
    details:
      '底层是 nn.Embedding，即 $E[i] = W[i, :]$，这张表会跟着整张图一起训练。padding_idx 小于 0 ' +
      '代表不设 padding 列。要用 GloVe 这类预训练词向量请改用 LLM 分类下的 WordVector 节点。',
    params: {
      num_embeddings: '词汇表大小',
      embedding_dim: '每个嵌入向量的维度',
      padding_idx: '填充 token 的索引（-1 表示无）',
    },
  },

  TextInput: {
    description: '输入一段文本，输出给任何 STRING 输入端口',
    params: {
      value: '多行文本。可以拖动 textarea 右下角调整大小。',
    },
  },
  DecisionBoundary: {
    description: '把训练好的分类器 2D 决策区域上色，并叠上训练点',
    details:
      'model 要接 Classifier 节点的输出：节点会在涵盖 x_train 的密格上呼叫 predict()，而且只支持 2D 特征。' +
      'grid_steps 越大边界越平滑也越慢；show_support_vectors 只在 model 是 SVM 时有效。',
    params: {
      grid_steps: '每轴铺几格（越大边界越平滑、越慢）。',
      show_support_vectors: '标出支持向量（只有 SVM 的 model 带这个信息；其他分类器会自动忽略）。',
      title: '图标题。',
    },
    inputs: {
      model: 'Classifier 节点吐出的 model（训练好的分类器）。',
      x_train: '训练特征 [N, 2]（决定画布范围、叠点；只支持 2D）。',
      y_train: '训练标签（长度 N，给叠点上色）。',
    },
    outputs: {
      image: 'base64 编码的 PNG 决策边界图。',
    },
  },
  ScatterPlot2D: {
    description: '把 (N, 2) 的点画成散点图，依标签上色',
    details: '没有接 labels 时，所有点都画成同一个颜色。',
    params: {
      title: '图标题。',
    },
    inputs: {
      points: '2D 点，shape [N, 2]。',
      labels: '每点的类别标签（长度 N）；没接就全部画成同一色。',
    },
    outputs: {
      image: 'base64 编码的 PNG 散点图。',
    },
  },

  // ── LLM ──
  Tokenizer: {
    description: '把文本切成 token，并输出 ids 与字符位移',
    details:
      '不同家族用不同算法：BPE（GPT）、WordPiece（BERT）、SentencePiece（Llama、T5），' +
      '同一段文本会被切成不同的样子。cl100k_base、o200k_base、p50k_base 与 gpt2 来自 tiktoken，' +
      'BPE 表第一次加载后留在本机；其余三个从 HuggingFace 下载 tokenizer.json。',
    params: {
      family: 'Tokenizer 家族。tiktoken 完全离线可跑 cl100k/o200k/p50k/gpt2；其余会在第一次使用时从 HuggingFace 下载 tokenizer.json。',
      text: '要切分的文本。当没有 `text` 输入连接时使用此字段。',
      show_special_tokens: '是否输出 tokenizer 的特殊 token（BOS/EOS/CLS/SEP/...）。',
    },
  },
  WordVector: {
    description: '为每个输入单字查一条向量，并回报查到的字',
    details:
      '预训练向量会把语意相近的字放在一起，所以 $king - man + woman \\approx queen$。demo-16d ' +
      '是离线随附的 59 字手工词汇表，类比精确成立；glove-50d 是 word-vectors 软件包包里的 40 万字 GloVe 表，' +
      '只能近似；sentence-transformer 后端（sentence-embeddings 软件包包）把每个字丢进现代编码器，' +
      '单字结果更杂乱。',
    params: {
      backend: '向量来源。灰掉的选项需要先到软件包中心安装对应的软件包包；运行图的时候永远不会自动下载。',
      words: '以空白或逗号分隔的单字列表。当没有 `tokens` 输入连接时使用此字段。',
      normalize: '对每个向量做 L2 归一化。下游若要用点积算 cosine similarity，请打开此选项。',
      keep_oov: '对词汇表外的字输出零向量，而不是直接跳过。只对表格型后端（demo-16d、glove-50d）有意义；句子模型会为每个字都算出向量。',
    },
  },
  EmbeddingScatter: {
    description: '把 [N, D] 嵌入张量投影成 [N, 2] 座标',
    details: 'PCA 取变异数最大的方向，线性、结果固定、快。t-SNE 保留原空间中的邻近关系，群聚通常更紧，但每个种子的布局都不同。座标会缩放到 [-1, 1]。',
    params: {
      method: 'PCA：线性、确定性、快。t-SNE：非线性、保留局部邻域结构。',
      perplexity: '只在 t-SNE 使用 — 局部亲和模型的邻域大小。',
      seed: '随机种子（给 t-SNE）。同样的种子会得到一样的布局。',
    },
  },
  CosineSimilarity: {
    description: '每个 query 对 key 的相似度与 top-k',
    details:
      '输入若已是单位向量，结果就是内积；否则会先归一化。top-k 是每个 query 各自取。exclude_self_words ' +
      '会把指定的标签排除在 top-k 之外，做类比时才不会捞回输入的那几个字。',
    params: {
      top_k: '每个 query 要返回的最相似 key 数量。',
      exclude_self_words:
        '要从 top-k 排除的标签（以逗号分隔）。在类比示范中很有用：设成 "king,man,woman" 可以让 top-1 直接显示 queen。',
    },
  },
  PositionalEncoding: {
    description: '把位置信息加到嵌入上，并输出位置编码',
    details:
      'sinusoidal 就是 Vaswani et al. (2017) 的公式 $PE(pos, 2i) = \\sin(pos / ' +
      '10000^{2i/d})$，无状态、结果固定；learnable 返回的是种子决定的随机数样式，不是训练出来的。序列长度超过 ' +
      'max_len 会报错。',
    params: {
      mode: 'sinusoidal = Vaswani 公式；learnable = 种子可控的随机初始化。',
      max_len: '支持的最大序列长度。输入超过此值会直接报错。',
      seed: 'learnable 模式的随机种子。sinusoidal 会忽略此值。',
    },
  },
  AttentionMask: {
    description: '布林掩码 [seq, seq]，True 表示被挡',
    details:
      'causal 挡掉严格在未来的位置，也就是 GPT 式 decoder 的样式；padding 挡掉 token 等于 pad_token ' +
      '的整列。序列长度取自 tokens 列表，或 tensor 输入的第 0 维，所以 tensor 必须是序列在前' +
      '（[seq] 或 [seq, d]）；batch 在前的 [B, seq, d] 会得到 [B, B] 的掩码，请先取出单一序列。下游的注意力节点以 ' +
      'scores.masked_fill(mask, -inf) 使用它。',
    params: {
      mode: 'causal：挡掉严格未来的位置（decoder 风格）。padding：挡掉值与 pad_token 相同的字段。',
      pad_token: '视为填补的字符串符号，只在 padding 模式下使用。',
    },
  },
  AttentionHeatmap: {
    description: '原样转送注意力权重，或只取其中一个 head',
    details:
      '节点卡片会把权重画成热图。接受 [seq, seq]、[H, seq, seq] 或 [B, H, seq, seq]；' +
      'head_index 为 -1 时保留所有 head 并排显示，设为非负数则取出其中一个。labels 会原样转送，供座标轴标注。',
    params: {
      head_index: '若权重是 per-head 形式（[H,seq,seq] 或 [B,H,seq,seq]），可指定显示哪一个 head。-1 代表保留全部 head 并排显示。',
      colormap: '热图视觉化用的色阶（仅前端使用，后端会忽略）。',
    },
  },
  CausalLMModel: {
    description: 'GPT 式纯解码器：下个 token logits',
    details:
      '跟其他模型一样接到 Optimizer 与 TrainingLoop，损失函数用 LMCrossEntropyLoss。默认值会建出约 ' +
      '204M 参数的模型；把 d_model 与 n_layers 调小，笔电才训练得动。改动任何结构参数都会丢弃已保存的权重。',
    params: {
      vocab_size: '模型认得几种不同的 token。必须与喂进来的 tokenizer 一致 — 50257 是 GPT-2 的词汇量，257 是 LMTokenizer 的 byte 编码。',
      d_model: 'residual stream 的宽度：每个 token 穿过整个网络时所携带的向量大小。必须能被 n_heads 整除。',
      n_layers: '堆叠几层 transformer block。深度决定了模型能做几步推理，成本随层数线性增加。',
      n_heads: '每一层的宽度要切给几个 attention head。head 越多、同时追踪的关系越多，但每个 head 的子空间就越窄（宽度为 d_model / n_heads）。',
      d_ff: '每个 block 内部 MLP 的隐藏层宽度，惯例是 d_model 的 4 倍。模型有三分之二的参数住在这里。',
      max_seq_len: '模型有位置信息可用的最长序列长度（单位：token）。超过长度的批次会直接报错而不是截断；生成时会以这个大小滑动窗口。',
      tie_embeddings: '让输入的 embedding 与输出的 head 共用同一个矩阵。小模型的标准作法：可以省下 vocab_size x d_model 个参数，而且通常还会更好。',
      positional: '模型如何知道一个 token 在什么位置。learned = 每个位置一个训练出来的向量（GPT-2）；sinusoidal = 固定的 sin/cos 表（Vaswani et al.）；rope = 依位置旋转 query 与 key（Llama），对更长的文本外推得最好。',
      norm: '每个 sub-layer 前面的归一化层。rmsnorm 少了减平均与 bias — 稍微便宜一点，也是现代开源模型的选择。',
      activation: 'MLP 的非线性函数。gelu 是 transformer 的默认；silu（又叫 swish）是 Llama 的选择；relu 最便宜。',
      dropout: '训练时被归零的 activation 比例（0 = 关闭）。大语料预训练通常关着；在小数据集上微调时再调高。',
      gradient_checkpointing: '反向传播时重新计算每个 block，而不是把 activation 存下来：内存省很多，时间多花约 30%。当一个 batch 塞不进显卡时再打开。',
      init_std: '权重初始化所用常态分布的标准差。0.02 是 GPT-2 的值；写回 residual stream 的那几个投影层还会再除以 sqrt(2 x n_layers)。',
      seed: '权重初始化的随机种子。同样的种子会得到同样的起始模型，两次跑的差别就只有你改掉的部分。',
      n_kv_heads: 'Grouped-query attention 的 key/value 头数。0 = 与 n_heads 相同（标准多头注意力）；较少时一组 query 头共享一个 K/V 头（GQA），1 就是 multi-query attention。必须能整除 n_heads。',
      qk_norm: '在注意力点积前对每个头的 query 与 key 做 RMS 归一化 — 高学习率训练的标准稳定手段。',
      bias: '注意力与 MLP 投影层的 bias 项。关闭即 Llama 式无 bias 线性层；参数量会有可量测的变化。',
    },
  },
  LMCrossEntropyLoss: {
    description: '每个 token 位置的平均交叉熵',
    details:
      '它会把 (batch, seq_len, vocab_size) 的 logits 与 (batch, seq_len) 的 token ' +
      'ids 摊平对齐，所以 CausalLMModel 能直接接上 TrainingLoop 的 loss_fn。等于 ' +
      'ignore_index（默认 -100）的目标不计损失、也不产生梯度。',
    params: {
      ignore_index: '这个 target id 不会产生任何损失与梯度。可以用在 padding，或命令数据中属于提示（prompt）的那一半。-100 是各家工具共通的惯例。',
      label_smoothing: '把一小部分概率质量分给其他 token，让「答对但过度自信」也要付一点代价（0 = 关闭，0.1 是常见值）。',
    },
  },
  LMTokenizer: {
    description: '可重用 tokenizer：文本与 token 互转',
    details:
      '接到 LMTokenizedDataset 可把语料打包成训练块，接到生成节点则让它们使用与训练时相同的 token ids。gpt2 ' +
      '的 50257 个 token 是最小的 BPE 词汇表；cl100k_base 与 o200k_base 每个 token 塞得下更多文本，' +
      '但输出层要更宽。每种 BPE 编码只会下载一次对照表，之后就能离线使用。byte 使用 256 个 UTF-8 字节值加上' +
      '一个文本结束 id（共 257 个）。char 从 corpus 输入的文本创建词汇表：每个不同的字符一个 id，再加上文本结束与未知字符 id。',
    params: {
      encoding:
        '要使用哪一套词汇表。gpt2（50257 个 token）是最小的 BPE 词汇表；cl100k_base（GPT-3.5/4）与 o200k_base（GPT-4o）能用同样的 token 数塞进更多文本，但输出层也要宽得多。byte：257 个 id（256 个字节值 + 文本结束）。char：corpus 输入中每个字符一个 id，再加上文本结束与未知字符。',
    },
  },
  TextCorpusDataset: {
    description: '从 HuggingFace 或 .txt 加载文本行',
    details:
      '这些行没有标签，DataLoader 无法直接批次化：请把 dataset 接到 LMTokenizedDataset，由它切成预测下一个 ' +
      'token 的训练块。默认的 repo 是 roneneldan/TinyStories，约 200 万篇简单的童话故事。',
    params: {
      source: '文本的来源：HuggingFace Hub 上已发布的数据集，或这台机器上的 .txt 文件。',
      dataset_name:
        'HuggingFace Hub 的 repo id。TinyStories 大约有 200 万篇简单的儿童故事 — 小到训练得动，也浅到可以直接用肉眼判断输出好不好。',
      subset: '多配置（multi-config）数据集要用的配置名称，例如 wikitext-103-raw-v1（留空 = 该数据集的默认配置）。',
      split: '要加载哪一个 split：train/test/validation，或 HF 的切片语法（例如 train[:5000]）。',
      text_column: '存放文件文本的字段名称。惯例是 text；若填错，错误消息会列出实际有哪些字段。',
      cache_dir: '覆写 HuggingFace 下载缓存的位置（留空 = HF 默认，通常是 ~/.cache/huggingface）。',
      local_path:
        '要读取的文本文件。可以从下拉菜单挑选已上传的文件，或直接输入路径（绝对路径，或相对于后端工作目录；在项目模式下相对路径会相对于项目目录解析）。',
      split_lines:
        '把每一行当成一份独立文件，而不是把整个文件读成一份。每行一句／一笔的文件请打开；散文请关着，因为换段落并不代表换文件。',
      max_rows:
        '最多保留几份文件（0 = 全部）。Hub 来源会把它转成 split 切片，所以其余数据根本不会下载 — 这是在大语料上试跑整张图最快的方式。',
    },
  },
  LMTokenizedDataset: {
    description: '把文本行 tokenize 后切成固定长度的训练块',
    details:
      '文件间用 end-of-text token 串接，再把 token 流切成 (input_ids, labels) 配对，labels ' +
      '是 input_ids 往左位移一格，也就是预测下一个 token。输出接到 DataLoader。打包好的 token 存进磁盘缓存，' +
      '只有第一次要花时间 tokenize；这份缓存不会自动清除，要清请用 `cdui cache prune`。',
    params: {
      seq_len:
        '每个训练块有几个 token — 也就是模型学习时看到的上下文长度。不能超过模型的 max_seq_len。越长，attention 的内存成本以平方成长。',
      append_eos:
        '在每份文件后面加上 end-of-text token。建议保持打开：少了它，模型会学到一个故事会直接接到下一个故事，生成时也永远不会停。',
      max_tokens: '取到这么多 token 就停（0 = 整份语料）。这是让一个 epoch 能在一堂课内跑完最快的手段。',
      cache: '把打包好的 token 存到磁盘，语料与设置没变时就直接重用。若你正在原地编辑语料文件，请关掉。',
      cache_dir:
        '存放 token 缓存文件的子目录（留空 = 数据目录下的共用缓存）。语料、tokenizer、seq_len、append_eos、max_tokens 每换一种组合就多一个文件，每个 token 占 8 bytes — 一亿 token 的语料每个文件约 800 MB，而且不会自动删除。用 `cdui cache list` 看有哪些，用 `cdui cache prune` 清掉。',
    },
  },
  DataMixDataset: {
    description: '混合 2-6 个语料：依比例、依权重排序或依序串接',
    details:
      'ratio 让权重决定各语料在输出中的占比：输出 total_rows 列（0 = 各语料行数总和），依权重分配；' +
      '分到的行数多于语料本身时会重复列，少于时取种子化的子集，最后依种子打乱顺序。interleave 会把每个语料的每一行恰好用一次，' +
      '所以输出占比等于各语料的大小，权重只决定各语料在顺序中的分布（某个语料抽完后就不再被抽，其余权重重新归一化）。' +
      'concat 则是 corpus_1 全部跑完再接 corpus_2。混合只记录（来源, 行号）索引，逐行惰性读取。输入接 TextCorpusDataset ' +
      '的输出，结果喂给 LMTokenizedDataset。',
    params: {
      sources: '这颗节点有几个语料输入端口。',
      weights: '逗号分隔的权重，每个来源一个（会归一化；concat 不使用）。留空：平均权重。ratio：各来源在输出中的占比。interleave：只影响顺序；每一行都只用一次，所以输出占比等于各语料的大小。',
      mode: 'ratio：输出 total_rows 列，依权重分配，必要时重复或抽样，顺序由种子决定。interleave：每一行用一次，权重决定种子化顺序中的分布。concat：corpus_1 全部、再 corpus_2… — 有顺序的课程。',
      total_rows: '只用于 ratio 模式：输出的行数。0 = 各语料行数总和。',
      seed: '混合的种子（interleave 的顺序、ratio 抽哪些列与顺序）— 相同种子与输入会重现同一个混合。',
    },
  },
  PerplexityEvaluate: {
    description: '用没看过的文本评估模型：损失与 perplexity',
    details:
      'perplexity 就是 $\\exp(\\text{val\\_loss})$，大致可读成模型每一步在几个概率相当的 token 之间犹豫，' +
      '所以在 50257 个 token 的词汇表上乱猜就是 50257。这个平均是「每个 token」的，而且绑定这份数据集与这套 ' +
      'tokenizer，只有用同样方式量出来的数字才能互相比较。标签为 -100 的位置会跳过。',
    params: {
      batch_size: '一次计分几个块。它不会改变结果 — 平均是以 token 数加权，而不是以批次数加权 — 只影响速度与内存。',
      max_batches: '跑到这么多批次就停（0 = 整份数据集）。适合上课时快速估一下；实际量了多少可以看 `tokens` 输出。',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
      precision: '前向传播使用的混合精度。在 Ampere 之后的显卡上，bf16 大约可以省下一半的 activation 内存，长上下文往往得靠它才量得动；损失本身仍然以 fp32 累加。设备若无法支持所选精度，会退回 fp32 并在 log 中说明。',
    },
  },
  TextGenerate: {
    description: '用训练好的模型接续提示文本，逐 token 输出',
    details:
      'temperature、top_k、top_p 决定写出来的东西有多敢冒险：temperature 设 0 时每次都取概率最高的 ' +
      'token，调高则是拿连贯性换多样性。遇到 end-of-text token 或达到 max_new_tokens 就停。' +
      'tokenizer 必须跟训练时用的是同一个。',
    params: {
      prompt: '要接续的文本。当没有 `prompt` 输入连接时使用此字段。提示文本的风格越接近训练数据，小模型的表现越好。',
      max_new_tokens: '最多生成几个 token。每一个都要对「当前已经写出来的全部内容」重新跑一次前向传播，所以这是决定本节点要跑多久的旋钮。',
      temperature: '采样前先把分数除以这个值：小于 1 会让分布更尖锐，大于 1 会更平坦。0 = greedy，永远取单一最可能的 token，结果可重现但容易绕圈打转。',
      top_k: '只从分数最高的 k 个 token 中采样（0 = 关闭）。这是避免某个五万分之一的 token 把整句话带偏的手段。',
      top_p: 'Nucleus 采样：从概率最高的 token 开始累加，直到总和达到 p，就只从这些 token 采样（1 = 关闭）。与 top_k 不同的是这个切点会自动调整 — 模型有把握时就窄，没把握时就宽。',
      seed: '采样所用的随机种子。同样的种子加上同样的模型，在任何设备上都会得到同样的文本，所以比较两个 temperature 时，差异就只来自 temperature。',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
    },
  },
  TextEmbedding: {
    description: '用预训练的句子编码器把每段文本变成一条稠密向量',
    details:
      '意思相同的文本会得到方向相同的向量，cosine 接近 1 就是判准。需要软件包中心的 sentence-embeddings 软件包包；' +
      '四个模型都不大（2200 万到 1.18 亿参数），纯 CPU 也跑得动。texts（切块后的列表）与 text（单一字符串）只能接其中一个，' +
      '两个都接会报错。',
    params: {
      model: 'all-MiniLM-L6-v2：最小、英文。paraphrase-multilingual-MiniLM-L12-v2：支持 50 多种语言（含繁体中文），不需要前缀。bge-small-zh-v1.5：中文专用。multilingual-e5-small：检索效果最好，但需要 "query: " / "passage: " 前缀（见 prefix）。',
      text: '没有任何输入连接时使用的备用文本。',
      split_lines: '把文本输入的每一个非空白行当成一段独立的文本。若要让一整份多行文件变成一条向量，请关闭。',
      prefix: '编码前加在每段文本前面的字符串。multilingual-e5 训练时问题用 "query: "、文件用 "passage: "；其他模型会忽略它。',
      normalize: 'L2 归一化，让下游的点积等于 cosine similarity。',
      batch_size: '一次前向传播处理几段文本。只影响速度与内存。',
      max_seq_length: '每段文本的 token 上限（0 = 模型自己的默认：paraphrase-multilingual 128、all-MiniLM 256、bge/e5 512）。超过的部分会被截掉，切块时请把长度控制在范围内。',
      label_chars: 'labels 输出中每段文本保留的字符数。',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
    },
  },
  DocumentLoader: {
    description: '从文件夹或上传文件读入 .txt 与 .md，附上来源',
    details:
      '每份文件输出成 {text, source}，来源会一路带到 TextChunker 与最后的引用标注。内附的 ' +
      'data/samples/rag 文件夹放了五篇关于 CodefyUI 与机器学习基础的中英双语短文，RAG 示例不必设置就能跑。RAG ' +
      '链从这里开始：DocumentLoader → TextChunker → TextEmbedding → VectorStore。',
    params: {
      source: '文件来源：一个文件夹，或一个你上传的文件。',
      directory: '放 .txt/.md 文件的文件夹。相对路径先以后端工作目录解析，再以 CodefyUI 后端文件夹解析（所以内附示例在任何目录下都找得到）；项目模式下相对路径必须留在项目目录内。',
      recursive: '也读取子文件夹。',
      file: '你用旁边按钮上传的 .txt 文件。',
      max_docs: '最多保留这么多份文件，依文件名排序（0 = 全部）。',
    },
  },
  TextChunker: {
    description: '把文件切成有重叠的小块',
    details:
      'characters 以固定字数切窗，与语言无关，中文没有空格也适用；sentences 与 paragraphs 保留自然边界，' +
      '再把它们塞满到 chunk_size。chunk_overlap 只用于 characters，让被切断的句子在下一块里仍然完整。' +
      '每一块都会记下自己的来源；检索以块为单位而不是整份文件。',
    params: {
      strategy: 'characters：固定长度的字符窗口。sentences：以句号、问号、惊叹号切句再打包。paragraphs：以空行切段再打包。',
      chunk_size: '每一块的字符数（所有策略共用的上限）。',
      chunk_overlap: '相邻两块共享的字符数，让被切在中间的句子至少会完整出现在其中一块；必须小于 chunk_size。',
      min_chunk_chars: '最后一块若短于这个长度，就并进前一块。合并后的最后一块最多可能超过 chunk_size 达 min_chunk_chars - 1 个字符。',
    },
  },
  VectorStore: {
    description: '把各块的嵌入向量与文本打包成可搜索的索引',
    details:
      '索引就是一个 [N, D] 矩阵加上 N 段文本，默认度量是 cosine — 每行都保存为单位长度，所以搜索只是一次矩阵乘法。index ' +
      '接到 Retriever。它只存在内存里，重新运行时会从缓存的嵌入在几毫秒内重建。',
    params: {
      metric: 'cosine 忽略向量长度，是句子嵌入训练时所用的度量；dot 是原始内积，给长度本身有意义的嵌入用。',
      normalize: '把每行保存为单位长度（此时 cosine 等于 dot）。metric 为 dot 时忽略。',
    },
  },
  Retriever: {
    description: '从索引中取出与问题向量最相似的 top_k 块文本',
    details:
      '它用一次矩阵乘法为索引里的每一块评分，留下 top_k，再丢掉低于 min_score 的，最后把文本交给 PromptBuilder。' +
      '留意分数：最高分只有 0.3 左右，通常代表语料里没有答案。问题向量必须来自与索引相同的嵌入模型。',
    params: {
      top_k: '要捞回几块。',
      min_score: '低于这个分数的结果会被丢掉（cosine 的范围是 -1 到 1；dot 索引可用任意值）。0 表示全部保留；用 e5/MiniLM 时 0.3 到 0.5 是合理的门槛。',
    },
  },
  PromptBuilder: {
    description: '把捞回的文本块与问题填进提示词模板',
    details:
      '默认模板会要求模型只依据那段内容作答。模板必须包含 {context} 与 {question}；想写多行模板，把 TextInput ' +
      '接到 template 输入。number_contexts 会在每块文本前标上 [1]、[2]，接上 sources ' +
      '后会在括号里附上出处。',
    params: {
      template: '含 {context} 与 {question} 两个占位符的模板。连了 template 输入时以输入为准。',
      separator: '各块文本之间的分隔：blank_line 空一行、newline 换行、rule 一条分隔线。',
      number_contexts: '在每一块前面加上 [1]、[2]...，接了 sources 时也附上来源文件名。',
      max_context_chars: '把合并后的内容块截到这个字符数（0 = 不限制）。小型本机模型超过几千字就会明显变慢。',
    },
  },
  HFTextGenerate: {
    description: '用本机的命令微调模型回答提示词',
    details:
      '模型是 rag 软件包包里的 Qwen2.5-0.5B-Instruct（Apache-2.0，约 1 GB），对话模板会自动应用。' +
      '节点会逐个 token 回报进度；笔电 CPU 大约每秒几个 token，GPU 快很多。若要用画布上训练出来的模型接续文本，请改用 ' +
      'TextGenerate；这里加载的是预训练权重，听从命令作答。',
    params: {
      model: '要加载的模型。灰掉的选项需要先到软件包中心安装 rag 软件包包。',
      prompt: '当没有 `prompt` 输入连接时使用的提示词。',
      system_prompt: '放在使用者消息前面的系统命令。留空就用模型内置的默认系统提示。',
      max_new_tokens: '最多生成几个 token；决定本节点要跑多久。',
      temperature: '采样前先把分数除以这个值：0 = greedy（永远取最可能的 token，可重现）；越高越有变化。',
      top_p: 'Nucleus 采样：只从累积概率达到 p 的最可能 token 中采样（1 = 关闭）。',
      top_k: '只从分数最高的 k 个 token 中采样（0 = 关闭）。',
      seed: '采样的随机种子。同样的种子与模型会得到同样的答案。',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
      dtype: '权重精度。auto 在 CUDA 上用 bfloat16/float16、在 CPU 与 MPS 上用 float32。',
    },
  },
  LLMChat: {
    description: '把文本、图像或数组送给聊天 LLM，输出它的回复',
    details:
      '可用的供应商有 ChatGPT API、Codex、Claude API，以及本机 Ollama（走它的 OpenAI 兼容 /v1 端点）' +
      '。API 密钥只存在于本次工作阶段：保存时会被清掉，建议改用 OPENAI_API_KEY 或 ANTHROPIC_API_KEY ' +
      '环境变量。',
  },

  // ── Diffusion ──
  GaussianNoise: {
    description: '依指定形状采样独立同分布的高斯噪声',
    details:
      '$\\epsilon \\sim \\mathcal{N}(\\mu, \\sigma^2)$，由 mean、std 决定，seed ' +
      '相同就会得到相同的噪声。把张量接到 shape_ref 时，噪声会跟随该张量的形状与设备，shape 参数则不再使用。',
    params: {
      shape: '逗号分隔的维度，例：「1,3,32,32」。当 shape_ref 没接时才会用。',
      mean: '高斯分布的平均值，默认 0（标准常态）。',
      std: '标准差，默认 1（标准常态）。',
      seed: '随机种子；同样的种子会得到相同的噪声。',
    },
  },
  Lerp: {
    description: '以 alpha 混合两个张量',
    details: 'alpha 默认读参数，接上 alpha 输入时改用输入值，可以是标量或任何能广播的张量；输出形状由广播决定。',
    params: {
      alpha: '内插权重（0..1）。只在没接 alpha 输入时才会用此参数。',
    },
  },
  TimestepEmbedding: {
    description: '把时间步 $t$ 编码成条件向量',
    details:
      '先做 Vaswani 式的正弦频率编码（范围由 max_period 控制），再接 Linear→SiLU→Linear，这是 DDPM ' +
      '的标准配方。输出形状为 [B, embed_dim]；sin 与 cos 各占一半，所以 embed_dim 必须是偶数。',
    params: {
      embed_dim: '时间向量的维度，必须是偶数（sin/cos 各半）。',
      max_period: '频率组中最大的周期 — 控制能分辨多少个不同的时间步。',
      seed: '投影层初始化的随机种子。',
    },
  },
  Upsample: {
    description: '依倍率缩放空间维度，没有可学习权重',
    details:
      '缩放由 F.interpolate 完成：mode 可选 nearest、bilinear 或 area，scale_factor 默认 ' +
      '2.0，小于 1 时会改为缩小。前两轴是 batch 与 channel：[N, C, L]、[N, C, H, W] 或 ' +
      '[N, C, D, H, W]，bilinear 会沿每个空间轴混合（一轴时为 linear、三轴时为 trilinear）。' +
      '单张图像 (C, H, W) 要先加上 batch 轴（Unsqueeze dim 0），否则 channel 会被当成 batch。' +
      '若需要可学习的上采样核，请改用 ConvTranspose2d。',
    params: {
      mode: '插值方式。nearest=直接复制像素、bilinear=双线性平滑（1 或 3 个空间轴时为 linear 或 trilinear）、area=平均（适合做 downsample）。',
      scale_factor: '空间维度的缩放倍数。2.0 放大两倍、0.5 缩成一半。',
    },
  },
  DiffusionUNet: {
    description: '玩具版噪声预测 U-Net，输出与输入同形状的噪声',
    details:
      '先经过 stem 卷积，接着依 channel_mult 每层一个时间条件 ResBlock，下采样到瓶颈后再带着 skip ' +
      '连接上采样回来。输入的高与宽必须能被 2^(层数-1) 整除，num_groups 也必须整除每层的通道数。把 model 接给 ' +
      'DDPMSampler 即可跑反向扩散。',
    params: {
      in_channels: '噪声输入的通道数（RGB 为 3，常见 SD latent 为 4）。',
      base_channels: '经过 stem 后的通道数。每一层会以对应的 channel_mult 倍率相乘。',
      channel_mult: '每一层的通道倍率，以逗号分隔；长度决定深度（下行块数 + bottleneck）。',
      time_emb_dim: '时间步嵌入的维度，必须是偶数。',
      num_groups: '每个 ResBlock 内部 GroupNorm 的分组数，必须能整除所有层的通道数。',
      seed: '所有权重初始化的随机种子。',
    },
  },
  DDPMSampler: {
    description: '运行反向 DDPM 循环，将噪声张量去噪成图像',
    details:
      '每一步呼叫 `model(x_t, t)` 预测噪声，再应用 DDPM 更新公式；schedule 可选原始的 linear 或 ' +
      'cosine。整个循环在节点内部运行，图因此维持无环，每步加入的高斯噪声由 seed 决定。' +
      'DiffusionTrainingLoop 训练出的模型会带着训练时的排程；采样器会使用该排程，并在自身的排程参数不同时记录警告，列出这些参数。' +
      '默认值与 DiffusionTrainingLoop 相同。',
    params: {
      num_steps: '反向 diffusion 的步数。必须等于训练时的 num_timesteps；DiffusionTrainingLoop 训练出的模型会覆盖此值。',
      schedule: '噪声排程。linear 是原版 DDPM；cosine（Nichol & Dhariwal 2021）在接近数据的区域噪声增加得更慢。',
      beta_start: '线性排程的起始 variance。cosine 模式会忽略此值。',
      beta_end: '线性排程的结束 variance。cosine 模式会忽略此值。',
      seed: '采样时每一步加入的高斯噪声 z 所使用的种子。',
    },
  },
  DiffusionTrainingLoop: {
    description: '训练 U-Net 预测加入的杂讯（DDPM）',
    details:
      '每一步取一张干净图像、随机挑一个时间步加上杂讯，再用预测杂讯与实际杂讯的 MSE 更新权重，输出训练后的模型与每轮 loss。' +
      '这里设置的杂讯排程（schedule、num_timesteps、beta_start、beta_end）会记录在训练后的模型上，' +
      'DDPMSampler 会用它采样，并在自身参数不同时发出警告。',
    params: {
      epochs: '训练几轮。',
      batch_size: '每批几张图。',
      lr: '学习率（Adam）。',
      num_timesteps: '扩散总步数 T。要和采样的 DDPMSampler 的 num_steps 一致。',
      schedule: '杂讯排程。要和 DDPMSampler 一致。linear + beta_end=0.05 在小 T 下既能噪满又稳定。',
      beta_start: 'linear 排程起始 beta（要和 DDPMSampler 一致）。',
      beta_end: 'linear 排程结束 beta（要和 DDPMSampler 一致）。',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
      seed: '随机种子（决定批次顺序，以及每步挑的时间步与加的杂讯）。',
    },
    inputs: {
      model: '会去杂讯的 U-Net（如 DiffusionUNet），forward 吃 (x, t) 吐预测杂讯。',
      dataset: '干净图像数据集（如 SyntheticShapes），每条 (图像, 标签)，标签会被忽略。',
    },
    outputs: {
      model: '训练好的去杂讯模型。',
      losses: '每个 epoch 的平均训练 loss。',
    },
  },

  // ── VLA ──
  PushWorldEnv: {
    description: '2D 推物环境，命令指定 puck 与目标',
    details:
      '输出回合工厂给 PushWorldDemos 与 VLARollout 依种子创建回合，画面尺寸要与 VLAModel 的 ' +
      'image_size 一致。n_distractors 为 1 以上时会多出干扰 puck 与第二个目标，命令成为判断目标的唯一依据。以纯 ' +
      'torch 重现 PushT 的精神，不需安装模拟器。',
    params: {
      image_size: '渲染画面边长（像素，正方形）；96 对齐 PushT 惯例',
      n_distractors: '目标 puck 之外的干扰 puck 数；0 时语言只是装饰，≥1 时命令是唯一的目标线索',
      max_steps: '单回合步数上限；脚本专家平均约 23 步，VLARollout 评估时可另设预算',
    },
  },
  PushWorldDemos: {
    description: '运行脚本专家的回合，输出行为复制样本',
    details:
      '样本是 ((图像, 命令字节, 动作块), 动作块)：动作块也放在输入里，flow matching 才能在 forward ' +
      '内对它加噪。demo_noise 是 DART 式扰动：运行带噪动作、但记录专家动作，借此产生回复状态；holdout_episodes ' +
      '以不重叠的种子另收一份，demo_video 可接 VideoWrite。',
    params: {
      episodes: '训练回合数（每回合约 25 个样本；600 回合约 1.5 万样本、约 0.4 GB）',
      chunk: '每个样本的动作数（动作块长度 H，须与 VLAModel 的 chunk 一致）；超过回合结尾时重复最后一个动作',
      demo_noise: 'DART 扰动强度：每步以 1/2 概率对运行动作加 N(0, noise)，标注仍为专家动作；实测关掉会让闭环成功率崩溃（4% vs 24%）',
      holdout_episodes: '验证回合数（独立种子流，与训练集永不重叠；0 = 空）',
      video_episodes: '录进 demo_video 的回合数（0 = 不录）',
      seed: '基础种子；同种子同参数可完全重现数据集',
    },
  },

  VLAModel: {
    description: '迷你视觉-语言-动作策略：由图像与命令预测一段动作',
    details:
      'head_type 在 flow_matching（pi0/SmolVLA 路线：对动作块加噪、学习速度场、推理时 Euler 积分）与 ' +
      'regression（直接预测、用 MSE）之间切换，其余设置相同。配对的 loss_fn 由输出端口提供，与 model 一起接到 ' +
      'TrainingLoop。chunk、image_size 需与 demos 和 env 节点一致，默认约 3.2M 参数。',
    params: {
      head_type: 'flow_matching：pi0/SmolVLA 式速度场 + Euler 采样。regression：直接预测块、MSE。loss_fn 输出自动跟随此选择',
      d_model: '所有 token 流的宽度（须能被 n_heads 整除）',
      n_layers: '主干深度（作用在 [视觉; 文本] token 上）',
      n_heads: '注意力头数（主干与 expert 共用）',
      expert_layers: '动作 expert 深度（块 query 自注意 + 对主干交叉注意）',
      chunk: '每次预测的动作数（块视野 H）——须与 PushWorldDemos 的 chunk 一致',
      image_size: '输入画面边长——须与 PushWorldEnv 的 image_size 一致',
      vision_stem: 'conv：三层 stride-2 3x3 卷积。patchify：经典 ViT stem。1200 回合／45 epochs 预算下的控制 A/B 量到 patchify 领先（成功率 0.85 vs 0.45，同数据同 seed）——与 NeurIPS 2021 的 conv-stem 结论及本节点早先的混淆笔记相反；2400／110 完整预算当前只跑过 conv（0.97）。这颗旋钮存在的目的就是把这件事定案',
      patch_size: '仅 patchify stem：方形 patch 边长',
      action_dim: '动作向量宽度（PushWorld 为 2：dx, dy）',
      max_text_len: '命令长度（字节）——须与数据集编码一致（PushWorldDemos 用 48）',
      flow_steps: '仅 flow_matching：推理时的 Euler 积分步数（SmolVLA 用 10）。属运行期旋钮——修改不会丢弃已保存权重',
      flow_time_dist: '仅 flow_matching：训练采样流时间 t 的分布。beta 偏重杂讯较大的一端（pi0 式）。运行期旋钮——不影响已保存权重',
      dropout: '主干与 expert 全程的 dropout',
      seed: '权重初始化种子',
    },
  },
  VLARollout: {
    description: '闭环评估：成功率、平均步数与影片',
    details:
      '策略每次预测一个动作块，只运行其中 execute_k 步就重新规划，即所谓的后退视野（receding horizon）；把 ' +
      'execute_k 调到接近块长度，量到的就是开环的误差累积。instruction_mode=swapped 改用干扰 puck ' +
      '的颜色下命令，不看语言的策略成绩不会改变。frames 会记录回合画面，成功镶绿边、逾时镶红边。',
    params: {
      episodes: '评估回合数（种子流与训练数据不相交）',
      execute_k: '每个预测块运行几步后重新规划（后退视野）。同一策略实测：2 -> 46%、4 -> 34%、整块 8 -> 20%——往块长度调大即可研究 open-loop 误差累积',
      max_steps: '单回合步数预算（覆盖 env 设置）。学到的策略比脚本专家慢，预算太紧会把控制误差记成逾时',
      instruction_mode: 'normal：回合真实命令。swapped：改讲干扰 puck 的颜色——语言接地消融。只看画面的策略两者同分；读语言的策略在 swapped 下崩溃',
      record_episodes: '录进 frames 的前 N 个回合（0 = 不录）',
      seed: '评估种子（回合种子取自与 PushWorldDemos 默认不相交的偏移流；同一种子也固定 flow head 的采样噪声）',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
    },
  },
  VLAActionEval: {
    description: '在保留样本上比较预测动作与专家动作的均方误差',
    details:
      '请接 PushWorldDemos 的 holdout 输出；max_samples 限制样本数，seed 固定 flow head ' +
      '的采样噪声。这是开环量测，误差低但 VLARollout 成功率低时，通常代表误差累积。',
    params: {
      max_samples: '最多评估的样本数',
      batch_size: '推理批量大小',
      seed: '固定 flow head 的采样噪声让数字可重现（regression 不受影响）',
      device: '此节点的设备。auto 跟随这次运行的设备。送到 worker 且拿到多个设备的运行，会依列出的顺序把它们看成 cuda:0..N-1，所以可以用这个位置把节点固定在其中任一个。',
    },
  },

  // ── Plugins ──
  // The first-party packs that ship from this repo. Keyed by the QUALIFIED node
  // name the registry serves (`edu:Classifier`), which is what `tn` looks up;
  // a pack that is not installed simply never reaches these lines. A
  // third-party plugin has no way to add translations of its own yet, so its
  // nodes read in English whatever the locale.
  'deep:Edu-CrossAttention': {
    description: '多头注意力：query 关注 context',
    details:
      '$Q$ 取自 `query`，$K$、$V$ 取自 `context`。`query` 与 `context` 的序列长度不必相同，' +
      '所以输出形状跟随 `query`，权重则是长方形的 [H, Q_seq, K_seq]。可选的 [Q_seq, K_seq] ' +
      '布林掩码会挡住指定位置，True 代表挡住。',
  },
  'deep:Edu-MultiHeadAttention': {
    description: '多头自注意力，输出 [H, seq, seq] 权重',
    details:
      'embed_dim 会平分给 num_heads 个头，每个头各自做缩放点积注意力，再把串接后的结果经 $W_o$ 混合。`causal` ' +
      '会挡住每个位置右侧的内容，可选的 [seq, seq] 掩码与它以 OR 合并。',
  },
  'deep:Edu-Patchify': {
    description: '图像切成 P×P 块，输出 [B,N,C·P·P]',
    details:
      'H 与 W 都必须能被 patch_size 整除。第二个输出是块格点数 [grid_h, grid_w]；把 `flatten` ' +
      '关掉则每个块保留 [C, P, P] 形状，而不是压成一条向量。verbose 模式会逐步记录 unfold → permute → ' +
      'flatten 这条把图像变成 token 序列的过程。',
  },
  'deep:Edu-ResBlock': {
    description: '两段 GN→SiLU→Conv，加回 skip 路径',
    details:
      '扩散模型 U-Net 的基本组成单元。把 `TimestepEmbedding` 接到 `time_emb`，' +
      '两个卷积之间就会加入时间步投影；不接就是一般的 ResNet 块。GroupNorm 的 `groups` 必须同时整除 ' +
      'in_channels 与 out_channels；两者不同时，skip 路径会补一个 1×1 卷积。',
  },
  'deep:Edu-SelfAttention': {
    description: '单头自注意力，输出 [seq, seq] 注意力权重',
    details:
      'Q、K、V 由三个 Linear 投影而来，分数为 $QK^T/\\sqrt{d}$，对分数取 softmax 得到权重，输出则是权重乘上 ' +
      'V。分数在 softmax 前会先除以 `temperature`：小于 1 会让分布更尖锐，大于 1 更平坦。`causal` ' +
      '会挡住每个位置右侧的内容，可选的 [seq, seq] 掩码与它以 OR 合并。',
  },
  'edu:ActivationLayer': {
    description: '往正在组装的网络尾端加一个激活函数',
    details:
      '`function` 可选 relu、tanh、sigmoid、identity。identity 完全不加非线性，整叠 FFNLayer ' +
      '会塌回单一个线性映射。`model` 输入必须接上，这颗要放在 FFNLayer 后面。',
  },
  'edu:AdvancedClassifier': {
    description: '以 SVM、决策树或随机森林分类 x_query',
    details:
      '`kind` 可选 SVM（kernel 为 rbf、linear 或 poly）、Decision Tree（`max_depth`，0 ' +
      '代表不限）或 Random Forest（`n_estimators`），三者都来自 scikit-learn。`model` 输出可接到 ' +
      'DecisionBoundary，SVM 的 model 还带着支持向量座标。决策树与随机森林固定使用 random_state=0，' +
      '所以改变运行的 seed 不会改变它们。',
  },
  'edu:Classifier': {
    description: '以 KNN、线性或逻辑斯分类 x_query',
    details:
      '`kind` 可选 knn（`n_neighbors`）、logistic 或 linear，三者底层都是 scikit-learn。' +
      'linear 是对 one-hot 标签做最小二乘再取 argmax，所以它的 `probabilities` 是回归分数而不是概率。' +
      '`model` 输出可接到 DecisionBoundary。',
  },
  'edu:FFNLayer': {
    description: '往正在组装的网络尾端加一个全连接层',
    details:
      '每接一颗就往尾端加一个 `nn.Linear(in_features, out_features)`。输入维度会从上一层推得，' +
      '所以只有链上第一颗会用到 `in_features`。每层参数量 = out_features × in_features + ' +
      'out_features。跟 ActivationLayer 交错串成 MLP，链的尾端接 TrainAndEvaluate。',
  },
  'edu:FilterRows': {
    description: '只保留 2D 表格中指定字段通过比较的列',
    details:
      '用 `column_name` 选择列时需要连上 `columns` 输入，或改用 `column_index` 指定位置。除了筛选后的表，' +
      '还会输出布林的行掩码与通过的行数。verbose 模式会逐一记录取栏、与门槛比较、计数、索引四个步骤。',
  },
  'edu:SentenceEmbedding': {
    description: '把文本的语意编码成一条 (d,) 向量',
    details:
      '意思接近的句子，向量方向也接近。底层是 model2vec 静态嵌入：纯 CPU 的查表加平均，模型与结果都会在行程内缓存。`model` ' +
      '可选多语言模型（支持中文与跨语言比较）或更小的纯英文模型；第一次使用会下载权重。把两条向量接给 CosineSimilarity ' +
      '就能量两句话意思有多接近。',
  },
  'edu:SlidingWindow2D': {
    description: '把 kernel 在图像上滑动，每个位置做加权加总',
    details:
      '吃 (C, H, W) 图像，单通道 (H, W) 也接，每个通道应用同一个 kernel。`preset` 提供四个 3×3 ' +
      'kernel（模糊、边缘侦测、锐化、垂直边缘），或切到 Custom 自填 N×N 数字；padding=0 时边长各缩 k-1。运算是 ' +
      'cross-correlation，kernel 不会翻转。',
  },
  'edu:TrainAndEvaluate': {
    description: '训练堆好的网络，再预测 x_query 标签',
    details:
      '尾端会自动补上一个压到类别数的线性输出层，再以 cross-entropy 与 Adam 训练 `epochs` 轮、学习率为 `lr`。' +
      '除了 predictions，还会输出可接 DecisionBoundary 的 `model` 与每轮的 `losses`。',
  },
  'foundations:Edu-ColumnStats': {
    description: '每列的平均、标准差、最小值、最大值与行数',
    details:
      '标准差默认是母体标准差（除以 N）；勾选 unbiased 改成除以 N−1 的样本标准差（只有一行时为 NaN）。' +
      'float64 与整数表格以 float64 计算。打开「显示内部步骤」后，还会记录每个中间步骤：' +
      '栏总和、除以行数、平方差、开根号，检查器就能看到每个统计量是怎么算出来的。',
  },
  'foundations:Edu-FFN': {
    description: '两层线性层夹一个激活函数，另外输出隐藏层激活值',
    details:
      '权重由 seed 初始化，同一个 seed 得到同一组权重。默认维度很小：embed_dim 8、hidden_dim 16；实务上 ' +
      'hidden_dim 通常是 embed_dim 的 4 倍。',
  },
  'foundations:Edu-KNN': {
    description: '由最近的 k 个训练点多数决，输出预测标签',
    details:
      '距离对每个训练点逐一计算，成本随 N_train × N_query 成长；数据量大时改用有树状索引的 KNN 节点。度量可选 ' +
      'euclidean、manhattan 或 cosine（1 − cos），k 会被限制在训练集大小内。投票平手时，取平手标签中' +
      '最近一票所属的标签（scikit-learn 则取最小的标签）。另外会输出每条查询的前 k 个距离与邻居索引。',
  },
  'foundations:Edu-LinearRegression': {
    description: '以闭式解或梯度下降拟合 $y=Xw+b$',
    details:
      'closed_form 解正规方程 $w = (X^T X + \\lambda I)^{-1} X^T y$，字段共线时退回最小范数的最小二乘解；' +
      'gradient_descent 用 lr 跑 epochs 次迭代。两种解法都最小化 ' +
      '$\\lVert Xw + b - y \\rVert^2 + \\lambda \\lVert w \\rVert^2$（即 sklearn `Ridge(alpha=λ)`），' +
      'λ = regularization，只惩罚权重；梯度下降用的是同一损失除以行数，最小值点相同。',
  },
  'foundations:Edu-LogisticRegression': {
    description: '以梯度下降训练 softmax，输出标签与概率',
    details:
      '损失函数是各列交叉熵的平均加上 $\\lambda \\lVert W \\rVert^2$，λ = regularization，只惩罚权重、不含 bias；' +
      '两类时等同 sklearn `LogisticRegression(C=1/(λN))`。二元问题走同一条两列 softmax，等价于 sigmoid 形式。' +
      '预测标签是字符串；classes 输出对应 weights 的字段顺序，标签全是数字时依数值排序。',
  },
  'foundations:Edu-TokenEmbedding': {
    description: '以固定种子的向量表，把 token 列表转成向量',
    details:
      '输入可以是 tokens（字符串）或 token_ids（整数）。hash 用稳定哈希把任何 token 映到某一行；ordinal ' +
      '依首次出现顺序配号，并从 vocab 输出对照；vocab_size 至少要等于不重复 token 的数量。向量表随机、由 seed 固定且不会被训练；需要可学习的查表请用 Utility 的 ' +
      'Embedding 节点。',
  },
  'rl:Edu-PolicyGradient': {
    description: '一次 REINFORCE 步骤的损失与每个中间量',
    details:
      'probs = softmax(logits / temperature)，在实际采取的动作上取值再取 log，loss = ' +
      '-mean(log_probs · advantages)；baseline 设 mean 会减掉批次平均奖励，设 none ' +
      '则直接用原始奖励当优势。不会呼叫 backward()，那一步由 BackwardOnce 负责。',
  },
  'stats:Stats-ChartView': {
    description: '把计算图数据或表格画成长条、折线、散布或热图',
    details:
      'auto 沿用传入计算图原本的类型；表格有 row_labels 时画长条图，没有就画折线图。热图与其他类型之间不做转换，而是在图上加注，' +
      '不让整次运行失败。columns_filter 决定要画哪些字段：散布图取前两列，长条图取第一列。',
  },
  'stats:Stats-ConfusionMatrix': {
    description: '真实类别对预测类别的计数，另输出准确率与热图',
    details:
      '列是真实类别、栏是预测类别，与 sklearn 的 confusion_matrix 一致。normalize 可除以真实列（对角线即 ' +
      'recall）、预测栏（precision）或总数，0/0 一律当 0。两个输入都接受标签列表、1D 类别索引张量，或取每行 argmax ' +
      '的 2D 分数矩阵。accuracy 计入所有样本，包含不在 class_names 里的类别。',
  },
  'stats:Stats-Correlation': {
    description: 'Pearson 或 Spearman 相关矩阵',
    details:
      'drop_nan 打开时（同 pandas 默认），每一对只取两列都有值的列，一个缺失值不会缩短其他配对；关闭则让 NaN 传播。' +
      'Spearman 是对平均排名做 Pearson，同分共用排名。热图固定在 -1..1，不随数据伸缩；常数栏的结果是 NaN。' +
      '与 pandas 相同，打开 drop_nan 时 ±Inf 也会和 NaN 一起排除。',
  },
  'stats:Stats-Describe': {
    description: '每列的笔数、平均、标准差、最小值、百分位数与最大值',
    details:
      '列名与顺序沿用 pandas 的 describe()，std 是样本标准差（ddof=1）。NaN 视为缺失值，±Inf 则是有效值，含 ' +
      'inf 的字段平均也是 inf。axis 可改成逐行描述或把整张表当成一条序列；percentiles 只回报指定的那几个，' +
      '不会自动补上中位数。',
  },
  'stats:Stats-GroupByAggregate': {
    description: '每组一行，字段取平均、总和、计数、极值或标准差',
    details:
      '分组可接每行一个标签的 keys（例如 CSVReader 的 labels），或用 group_by 指定表格自己的字段；两者都有时以 ' +
      'group_by 为准，被分组的字段不再参与汇总。agg_overrides 以 column=agg 指定单独例外。NaN 照 ' +
      'pandas 跳过，count 算有值的笔数，每组行数看 counts 输出。分组键缺失值的列不属于任何组，笔数会写在记录中。',
  },
  'stats:Stats-Histogram': {
    description: '把张量分箱计数，另输出长条图',
    details:
      '每行是 bin_start、bin_end 与 count；打开 density 时第三栏改成概率密度，样本数不同的分布才能互相比较。' +
      'range_mode 设为 manual 可固定分箱范围，让连续几次运行对得起来。非有限值（NaN、±Inf）在分箱前剔除，数量从 ' +
      'dropped 输出；超出手动范围的值不列入计数，计算图与记录会注明笔数。',
  },
  'stats:Stats-Percentile': {
    description: '任意组百分位数，可取整个张量、逐列或逐行',
    details:
      'q 是以逗号分隔的 0-100 百分位数，会排序并去重。内插是线性，与 np.percentile、DataFrame.quantile ' +
      '相同，但 NaN 逐条序列跳过，行为接近 np.nanpercentile。axis 选 all 得到 1D 结果，选 columns 或 ' +
      'rows 则是 [q, series] 表格。',
  },
  'stats:Stats-TableView': {
    description: '把表格排版成对齐的文本，含字段名称与行标签',
    details:
      'max_rows 限制显示的行数，结尾会有一行交代少了几列；设为 0 则全部显示。precision 决定非整数的小数字数；' +
      '同一份文本也会从 text 输出端口传出。',
  },

  // ── Eval pack (plugin) ──
  'eval:Eval-BatchInference': {
    description: '分批让模型跑完评估集，输出预测表',
    details:
      'classification 取分类模型 logits 的 argmax，并用模型的 id2label 命名；vqa 对一张图像与一个问题做同样的事' +
      '（数据集需设置 `image_field`）；generation 由因果语言模型生成 max_new_tokens 个 token，可用贪婪解码，或以 `seed` ' +
      '为每条数据各自创建的本地随机数产生器抽样，抽样设置取自此节点，或在 generation_config=model 时取自模型自己的 ' +
      'generation_config。每行记录 id、input、' +
      'input_hash、raw_answer、归一化后的 answer、label、status（ok、error 或 cancelled）与 error。在批次之间按停止，' +
      '已完成的列维持 ok，其余标成 cancelled；某一笔出错只会把那一笔标成 error，其他照常完成。`label_map` 在归一化前' +
      '先改名原始答案（LABEL_0=negative）。表格的 meta 记录两边的 revision、实际生效的设置、seed 与数据集的 sha256。',
    params: {
      task: 'auto 沿用 Eval-HFModelLoader 记录的任务。',
      batch_size: '每批笔数；进度回报与停止检查都在批次之间。',
      normalize: '比较前如何归一化原始答案与标签。',
      label_map: '先改名原始答案，例如 LABEL_0=negative, LABEL_1=positive。',
      max_new_tokens: '每条要生成的 token 数（仅 generation）。',
      generation_config:
        'node：使用下方此节点的抽样设置。model：do_sample、temperature、top_p、top_k 与 repetition_penalty 取自模型的 generation_config（仅 generation）。',
      do_sample: '改用抽样而非贪婪解码（仅 generation）。',
      temperature: '抽样温度（generation 且打开 do_sample）。',
      top_p: 'nucleus 抽样的概率总量（generation 且打开 do_sample）。',
      repetition_penalty: '对已出现在提示或答案中的 token 施加惩罚，算法与 transformers 相同；1.0 为关闭（generation，贪婪或抽样皆适用）。',
      seed: '抽样用的种子；每条数据有自己的产生器。',
      max_length: '输入截断到这么多个 token（classification、vqa；vqa 的上限为模型的 max_position_embeddings）。',
      top_k: '每行保留几个排序后的标签，供 Eval-TopKAccuracy 使用（classification、vqa）。',
    },
    inputs: {
      model: '来自 Eval-HFModelLoader 的模型。',
      processor: '来自 Eval-HFProcessorLoader 的 tokenizer。',
      dataset: '来自 Eval-JSONLDataset 或 Eval-PromptTemplate 的评估数据集。',
    },
    outputs: {
      predictions: '预测表：每条一行，含状态与来源信息。',
      answers: 'ok 且有标签的列的归一化答案，依表格顺序。',
      labels: '同一批列的标签，与 `answers` 对齐。',
    },
  },
  'eval:Eval-BLEU': {
    description: '答案对标签的语料层级 BLEU',
    details:
      '0 到 100 的语料层级 BLEU，算法与 sacrebleu 的 corpus_bleu 相同，每条一个参考答案：所有计入列的 1 到 4-gram ' +
      '合并计算，再乘上长度惩罚并应用所选的平滑方法。答案与标签是 Eval-BatchInference 归一化后的版本；它的默认 ' +
      'normalize=strip_lower 会把两者转成小写，所以默认是不分大小写的 BLEU（sacrebleu 的 case:lc），' +
      'normalize=strip 或 none 则保留大小写（case:mixed）。tokenize 的 13a 是 sacrebleu 的默认；中文请用 zh 或 char。' +
      '跳过 error、cancelled 与没有标签的列。metrics 表格的 meta 记录 sacrebleu 的 signature 与 n-gram 计数。',
    params: {
      tokenize: '13a：sacrebleu 的默认。zh：把中文本逐字切开。char：每个字符一个 token。none：只依空白切分。',
      smooth_method: 'sacrebleu 对没有任何相符 n-gram 的阶数所用的平滑方法；默认为 exp。',
      metric_name: '记录成 run metric 时的名称；留空用指标本身的名称。A、B 两次运行请取不同名称。',
      step: '记录 run metric 时的 step。',
    },
    inputs: {
      predictions: '来自 Eval-BatchInference 的预测表。',
    },
    outputs: {
      value: '计入列上的指标值。',
      table: '一行的 [1, 3] 表格：指标值、计入行数、跳过行数。',
      columns: '`table` 的字段名称。',
      row_labels: '这一行量测的运行：model@revision。',
      metrics: '同一行的记录表，meta 记录产生此指标的节点。',
    },
  },
  'eval:Eval-CompareRuns': {
    description: '依 id 逐笔比较两张预测表的 A/B 差异',
    details:
      '以 `key_column` 对齐，绝不依列的位置。遇到重复的 key、两边 key 集合不同、同一个 key 的输入哈希不同（要刻意比较两种' +
      ' prompt 时请关闭 `require_same_input`），或同一个 key 的标签不同，都会拒绝并列出最先出问题的几笔。两边都有回答的' +
      '项目才会比较，其余仍留在差异表中并保留状态。输出逐笔差异、结果表（都对、只有 A 对、只有 B 对、都错，可接 ' +
      'Stats-ChartView）、一致率，以及 A 的答案对 B 的答案的一致性矩阵。',
    params: {
      key_column: '两张表对齐用的字段。',
      require_same_input: '同一笔在两次运行的输入哈希不同时拒绝比较。',
      max_rows: '记录中印出的差异行数，不一致的排在前面；0 代表全部。',
    },
    inputs: {
      table_a: 'A 运行的预测表。',
      table_b: 'B 运行的预测表。',
    },
    outputs: {
      diff: '逐笔记录表：id、answer_a、answer_b、label、agree、a_correct、b_correct 与两边状态。',
      diff_table: '[items, 3] 的 agree / a_correct / b_correct（1 或 0），未比较的为 NaN。',
      diff_columns: '`diff_table` 的字段名称。',
      diff_ids: '项目 id，即 `diff_table` 的行标签。',
      summary_table: '[4, 2] 都对、只有 A、只有 B、都错的笔数与比例。',
      summary_columns: '`summary_table` 的字段名称：count、share。',
      summary_rows: '`summary_table` 的行标签。',
      agreement: 'A 与 B 给出相同答案的比较项目比例。',
      summary: '一致率、各结果笔数、准确率与两次运行的来源信息。',
      chart: '一致性矩阵：列是 A 的答案、栏是 B 的答案。',
    },
  },
  'eval:Eval-ExactMatch': {
    description: 'ok 列中答案与标签完全相同的比例',
    details:
      '比较归一化后的答案与标签，等同 sklearn 的 accuracy_score。状态为 error 或 cancelled 的列、没有标签的列都会跳过，' +
      '并计入 `skipped`，不会被算成答错。数值也会以 `metric_name` 记录为 run metric。',
    params: {
      metric_name: '记录成 run metric 时的名称；留空用指标本身的名称。A、B 两次运行请取不同名称。',
      step: '记录 run metric 时的 step。',
    },
    inputs: {
      predictions: '来自 Eval-BatchInference 的预测表。',
    },
    outputs: {
      value: '计入列上的指标值。',
      table: '一行的 [1, 3] 表格：指标值、计入行数、跳过行数。',
      columns: '`table` 的字段名称。',
      row_labels: '这一行量测的运行：model@revision。',
      metrics: '同一行的记录表，meta 记录产生此指标的节点。',
    },
  },
  'eval:Eval-F1Score': {
    description: '答案对标签的 micro 或 macro F1',
    details:
      'macro 是在答案或标签中出现过的每个类别各自算 F1 再平均，少数类别和多数类别一样重要；micro 把所有判断合并计算，' +
      '单一标签分类时等于 exact match。没有任何真实或预测样本的类别记为 0，与 sklearn 的 f1_score 相同。' +
      '跳过 error、cancelled 与没有标签的列。',
    params: {
      average: 'macro：各类别 F1 的平均。micro：所有判断合并计算的 F1。',
      metric_name: '记录成 run metric 时的名称；留空用指标本身的名称。A、B 两次运行请取不同名称。',
      step: '记录 run metric 时的 step。',
    },
    inputs: {
      predictions: '来自 Eval-BatchInference 的预测表。',
    },
    outputs: {
      value: '计入列上的指标值。',
      table: '一行的 [1, 3] 表格：指标值、计入行数、跳过行数。',
      columns: '`table` 的字段名称。',
      row_labels: '这一行量测的运行：model@revision。',
      metrics: '同一行的记录表，meta 记录产生此指标的节点。',
    },
  },
  'eval:Eval-HFModelLoader': {
    description: 'Hugging Face 模型，锁定其 commit',
    details:
      '`revision`（分支、tag 或 commit，默认 main）会在加载前解析成 commit sha：能连上 Hub 时向 Hub 查询，否则使用缓存中' +
      '已有的快照，并记录来源。遵守 HF_HUB_OFFLINE=1：不会下载任何东西，未缓存的模型会直接报错。本机目录以其中文件的 ' +
      'sha256 作为识别。下载存放在 CodefyUI 自己位于使用者文件夹下的缓存。`task` 为 auto 时读取设置中的架构：' +
      '...ForSequenceClassification 为 classification，因果语言模型为 generation，ViltForQuestionAnswering 为 vqa' +
      '（针对一张图像与一个问题，从模型的答案词表中选出答案）。需要 transformers 软件包，安装此插件时会一并安装。',
    params: {
      model_id: 'Hugging Face Hub 的 id（org/name）或本机模型目录。',
      revision: '分支、tag 或 commit sha，加载前会解析成 commit sha。',
      task: 'classification（取标签的 argmax）、generation（因果语言模型）或 vqa（图像加问题）；auto 读取设置判断。',
      dtype: '权重要转成的精度；auto 保留 checkpoint 原本的精度。',
      device: 'auto 跟随这次运行的设备。',
    },
    outputs: {
      model: '加载后的模型，处于 eval 模式，并带着来源信息。',
      provenance: 'model_id、要求的与解析出的 revision、解析方式、task、dtype、device。',
    },
  },
  'eval:Eval-HFProcessorLoader': {
    description: '与模型同一 commit 的 tokenizer',
    details:
      '接上 Eval-HFModelLoader 的模型，并把 `model_id` 与 `revision` 留空：processor 就会从模型自己的 repository、' +
      '在模型解析出的同一个 commit 加载。填入其他 `model_id` 则改载那个 repository，以同样方式解析。若填入的 `revision` ' +
      '让模型自己的 repository 解析到另一个 commit，会被拒绝。`kind` 为 tokenizer 时加载 AutoTokenizer；auto 加载 ' +
      'AutoProcessor（图像与多模态 processor），vqa 模型需要后者。',
    params: {
      model_id: '留空则跟随接上的模型；否则填 Hub id 或本机目录。',
      revision: '留空则跟随接上模型的 commit（或 main）。',
      kind: 'tokenizer：AutoTokenizer。auto：AutoProcessor。',
    },
    inputs: {
      model: '来自 Eval-HFModelLoader 的模型，跟随它的 repository 与 commit。',
    },
    outputs: {
      processor: 'tokenizer 或 processor，带着来源信息。',
      provenance: 'processor id、要求的与解析出的 revision，以及解析方式。',
    },
  },
  'eval:Eval-JSONLDataset': {
    description: '把 JSONL 文件读成含 id 与内容哈希的评估集',
    details:
      '每行读一个 JSON 对象。`input_field` 是模型看到的文本，`label_field` 是预期答案（每行可有可无），`id_field` ' +
      '是稳定的项目 id；文件没有 id 时用 `line-N`。重复的 id、空白输入与格式错误的行都会被拒绝并指出行号。数据集带着自己的' +
      '识别（路径、文件的 sha256 与行数）进入由它产生的每一张预测表。以 `eval:` 开头的路径指向此插件内附的文件，例如 ' +
      '`eval:samples/sst2-mini-20.jsonl`。`image_field` 指定存放图像路径的字段（相对于 JSONL 文件所在的文件夹），' +
      '供 VQA 使用；每张图像的哈希都会加入该项目的识别。',
    params: {
      path: 'JSONL 文件。可选上传的文件、相对于后端工作目录的路径，或用 `eval:samples/...` 指向此插件内附的文件。',
      input_field: '存放模型输入文本的字段。',
      label_field: '存放预期答案的字段；没有这个字段的列就没有标签。',
      id_field: '存放稳定项目 id 的字段；缺少时用 line-N。',
      image_field: '存放图像路径的字段，相对于 JSONL 文件所在的文件夹（VQA）。留空则不读图像。',
      limit: '只用前 N 笔；0 代表全部。',
    },
    outputs: {
      dataset: '评估数据集：含 id、input、label 的项目，以及文件的识别信息。',
      labels: '每条项目的标签，依文件顺序（没有标签的为 None）。',
    },
  },
  'eval:Eval-PromptTemplate': {
    description: '用文本模板改写每条评估项目的输入',
    details:
      '`{input}` 是项目当前的输入；`{name}` 是原始 JSONL 记录的该字段。要输出大括号本身请写 `{{` 与 `}}`。' +
      '应用后的文本取代原本的输入，模板的文本与 sha256 也会加入数据集的识别。用到标签字段的模板会被拒绝：那等于把答案给模型看。',
    params: {
      template: '模板文本。{input} 是项目的输入；{字段} 是记录中的任一列位。',
    },
    inputs: {
      dataset: '来自 Eval-JSONLDataset 的评估数据集。',
    },
    outputs: {
      dataset: '同样的项目，输入换成应用模板后的文本。',
    },
  },
  'eval:Eval-ROUGE-L': {
    description: '答案对标签的平均 ROUGE-L',
    details:
      'ROUGE-L 以答案与标签 token 的最长共同子序列为每一行评分，算法与 rouge-score 的 RougeScorer([\'rougeL\']) ' +
      '不做词干化时相同，结果是计入列的平均（0 到 1）。tokenize 的 rouge 是 rouge-score 的 tokenizer：转小写，a-z 与 ' +
      '0-9 以外的字符都当作分隔，因此没有 ASCII 字母或数字的文本（例如中文）没有任何 token，得分为 0；这类文本请用 char。' +
      '两边任一边没有 token 的列得 0。跳过 error、cancelled 与没有标签的列。',
    params: {
      measure: 'fmeasure、precision（答案中落在 LCS 的比例）或 recall（标签中落在 LCS 的比例）。',
      tokenize: 'rouge：rouge-score 的 tokenizer（仅 ASCII）。char：逐字符。whitespace：依空白切分。',
      metric_name: '记录成 run metric 时的名称；留空用指标本身的名称。A、B 两次运行请取不同名称。',
      step: '记录 run metric 时的 step。',
    },
    inputs: {
      predictions: '来自 Eval-BatchInference 的预测表。',
    },
    outputs: {
      value: '计入列上的指标值。',
      table: '一行的 [1, 3] 表格：指标值、计入行数、跳过行数。',
      columns: '`table` 的字段名称。',
      row_labels: '这一行量测的运行：model@revision。',
      metrics: '同一行的记录表，meta 记录产生此指标的节点。',
    },
  },
  'eval:Eval-TopKAccuracy': {
    description: 'ok 列中标签落在前 k 个答案内的比例',
    details:
      '读取 Eval-BatchInference 在 classification 模式下存在 `topk` 栏的排序候选（最多五个，最可能的在前）。没有候选的列' +
      '（generation 的列）会跳过，不算答错。k = 1 时等于 exact match。分数没有平手时与 sklearn 的 top_k_accuracy_score 一致。',
    params: {
      k: '标签可以落在前几个答案之内。',
      metric_name: '记录成 run metric 时的名称；留空用指标本身的名称。A、B 两次运行请取不同名称。',
      step: '记录 run metric 时的 step。',
    },
    inputs: {
      predictions: '来自 Eval-BatchInference 的预测表。',
    },
    outputs: {
      value: '计入列上的指标值。',
      table: '一行的 [1, 3] 表格：指标值、计入行数、跳过行数。',
      columns: '`table` 的字段名称。',
      row_labels: '这一行量测的运行：model@revision。',
      metrics: '同一行的记录表，meta 记录产生此指标的节点。',
    },
  },

  // ── Custom ──
  AddScalar: {
    description: '将标量值加到张量上（自定义节点示例）',
    params: {
      value: '要加的标量值',
    },
  },
};

export default zhCN;
