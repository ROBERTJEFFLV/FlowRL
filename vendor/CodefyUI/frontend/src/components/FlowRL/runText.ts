import { useI18n } from '../../i18n';

// Presentation only. Callers pass known backend fields or enum values, never
// user labels, input names, action IDs or script-defined diagnostics.
const options: Record<string, string> = {
  auto: '自动识别', explicit: '显式计算图', legacy: '旧版 PPO',
  preview: '预览', train: '训练', eval: '评估',
  strict: '严格恢复', transfer_preview: '迁移预览', transfer: '迁移匹配权重',
  summary: '摘要', full: '完整诊断', off: '关闭',
  collect: '采样', evaluate: '评估', bootstrap: '自举估值', learn: '学习',
  update: '更新', check: '检查', forward: '前向计算',
  Window: '原始窗口', Crop: '裁剪', Resize: '缩放', Grayscale: '灰度转换',
  Normalize: '归一化', Tensor: '张量',
};

const fields: Record<string, string> = {
  requested_device: '请求的设备', device: '实际设备', torch: 'PyTorch 版本',
  torchvision: 'torchvision 版本', cuda_runtime: 'CUDA 运行时版本',
  cuda_available: 'CUDA 可用', gpu_count: '可见 GPU 数量', gpu_name: 'GPU 型号',
  cuda_smoke: 'CUDA 计算与反向传播测试通过', compute_capability: '计算能力',
  cudnn_conv_fp32: 'cuDNN 卷积精度', precision: '训练精度',
  parameter_devices: '参数所在设备', loss_buffer_devices: '损失缓冲区所在设备',
  observation_device: '观测所在设备', image_device: '图像所在设备',
  gradient_devices: '梯度所在设备', loss_device: '损失所在设备',
  key: '字段', shape: '形状', dtype: '数据类型', backend: '环境后端',
  env_id: '环境标识', num_envs: '并行环境数', env_index: '环境编号',
  step: '步数', episode: '回合', time_s: '时间（秒）', reference_s: '参考时间（秒）',
  sent_ns: '发送时间（ns）', received_ns: '接收时间（ns）',
  observation: '当前观测', next_observation: '下一步观测', action: '动作',
  target: '目标值', actual: '实际值', value: '状态价值', log_prob: '动作对数概率',
  env_reward: '环境原始奖励', reward: '最终奖励', tracking: '跟踪值',
  terminated: '自然终止', truncated: '截断', done: '回合结束',
  frames: '帧数', episodes: '回合数', mean_return: '平均回报', actions: '动作列表',
};

function describe(table: Record<string, string>, raw: string) {
  return Object.prototype.hasOwnProperty.call(table, raw) ? table[raw] + '（' + raw + '）' : raw;
}
const option = (value: string) => describe(options, value);
const field = (value: string) => describe(fields, value);
const unchanged = (value: string) => value;
export function useRunOption() {
  return useI18n(s => s.locale === 'zh-CN' ? option : unchanged);
}
export function useReportField() {
  return useI18n(s => s.locale === 'zh-CN' ? field : unchanged);
}

// Keep the backend message intact for searching and reproducing failures.
const hints: [RegExp, string][] = [
  [/CUDA out of memory/i, '显存不足。请检查可用显存、并行环境数和批次大小。'],
  [/CUDA profile requires/, '当前 Python 环境的 PyTorch、torchvision 或 CUDA 版本与项目要求不符。'],
  [/CUDA is unavailable|CUDA device .* is out of range/, '请核对 NVIDIA 驱动、可见 GPU 数量和请求的设备编号。'],
  [/CUDA probe failed/, 'CUDA 计算测试未通过，请检查所选设备和运行环境。'],
  [/device mismatch|same device|FlowRL 要求 cuda/, '请核对画布、运行节点和参数所在设备是否一致。'],
  [/Invalid FlowRL device/, '设备应为 cpu、cuda 或 cuda 加设备编号，例如 cuda:0。'],
  [/mat1 and mat2 shapes cannot be multiplied/, '矩阵维度不匹配。请检查上游输出宽度和当前层的输入宽度。'],
  [/FileNotFoundError|No such file or directory/, '未找到文件，请核对参数中的路径。'],
  [/Failed to fetch|NetworkError|Load failed/, '无法连接本机后端，请检查服务和网络。'],
];

export function runProblem(value: unknown) {
  const message = value instanceof Error ? value.message : String(value);
  if (useI18n.getState().locale !== 'zh-CN') return message;
  const hint = value instanceof SyntaxError ? '无法解析 JSON，请检查内容是否完整。'
    : hints.find(([pattern]) => pattern.test(message))?.[1];
  return hint && !message.includes(hint) ? hint + '\n' + message : message;
}
