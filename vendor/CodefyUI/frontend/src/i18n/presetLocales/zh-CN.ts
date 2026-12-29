/**
 * Simplified Chinese for the presets the backend ships (#684), keyed by
 * `preset_name`.
 *
 * Only the description is translated. The name is the preset's handle -- the
 * palette, a saved graph and the Presets tab all key on it -- so it reads the
 * same in both locales, as node names do. A preset with no entry here, one a
 * user saved or a plugin ships, shows its own description.
 */
const zhCN: Record<string, { description?: string }> = {
  'LSTM Sequence': {
    description: 'LSTM 层后接一个激活函数。适合文本分类、时间序列等序列建模任务。',
  },
  'Simple CNN Classifier': {
    description:
      '基本的 CNN 分类器：Conv2d -> ReLU -> MaxPool2d -> Conv2d -> ReLU -> MaxPool2d。适合 MNIST 这类图像分类任务。',
  },
  'Training Pipeline': {
    description:
      '完整的训练流程：Dataset -> DataLoader -> Loss -> Optimizer -> TrainingLoop。接上模型即可开始训练。',
  },
};

export default zhCN;
