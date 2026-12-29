import { useRunOption } from './runText';
import { AgentCheck } from "./AgentCheck";
import { useUIStore } from '../../store/uiStore';
import { useState } from 'react';
import ui from './RunSetup.module.css';
import type { TabState } from '../../store/tabStore';
import { useTabStore } from '../../store/tabStore';
import { subgraphIdOf } from '../../utils/subgraph';
import styles from '../NodeDetailModal/NodeDetailModal.module.css';

type Scene = Pick<TabState, 'nodes' | 'edges'> & Partial<Pick<TabState, 'readOnly' | 'graphDevice'>>;
export function upstream({nodes,edges}: Scene, id: string, input: string) {
  const connection = edges.find((edge) => edge.target === id && edge.targetHandle === input);
  return connection && nodes.find((n) => n.id === connection.source);
}

export function environmentName(scene: Scene, id: string) {
  const node = upstream(scene, id, 'env');
  if (!node) return '未连接环境';
  const { backend, env_id } = node.data.params;
  return backend === 'window' ? '外部窗口 · 执行前检查授权与焦点'
    : [backend, env_id || node.data.label].join(' · ');
}

export function RunSetup({ scene, id }: { scene: Scene; id: string }) {
  const describe = useRunOption();
  const device = useUIStore(s => s.globalDevice);
  const settings = scene.nodes.find((n) => n.id === id)?.data.params;
  const env = upstream(scene, id, 'env')?.data.params;
  const path = new Set([id]);
  for (const target of path) {
    for (const e of scene.edges) {
      if (e.target === target && e.targetHandle !== 'load_from') path.add(e.source);
    }
  }
  const connected = scene.nodes.filter((node) => path.has(node.id));
  const sample = connected.find((n) => n.data.type === 'RLSample')?.data.params;
  const optimizers = connected.filter((n) => n.data.type === 'RLOptimize');
  const memories = connected.filter((n) => ['RLGRU', 'RLLSTM', 'RLDelay'].includes(n.data.type));
  let duration = '';
  if (env?.backend === 'window') {
    try {
      const w = JSON.parse(env.window);
      duration = w.timing === 'sync'
        ? w.frames_per_action + ' 帧，约 ' + Math.round(w.frames_per_action * 1000 / w.fps) + ' ms'
        : w.hold_ms + ' ms';
    } catch { duration = '窗口配置需检查'; }
  }
  const count = Number(env?.num_envs);
  const fixed = Boolean(settings?.fixed_batch);
  const linked = fixed && scene.edges.some((e) => e.target === id && e.targetHandle === 'load_from');
  const selected = settings?.compare_policy ? 'compare' : settings?.forward_only ? 'forward'
    : settings?.backward_only ? 'backward' : 'sandbox';
  const conflict = Boolean(settings?.backward_only && (settings?.forward_only || settings?.compare_policy));
  const update = (strategy: string) => useTabStore.getState().updateNodeParams(id, {
    compare_policy: strategy === 'compare', forward_only: strategy === 'forward',
    backward_only: strategy === 'backward',
  });
  const choices = [
    ['compare', '只读对比', '允许策略变化，只看旧样本上的概率和损失。'],
    ['forward', '仅前向', '检查前向数值，不求梯度。'],
    ['backward', '仅反向', '计算梯度，不更新参数。'],
    ['sandbox', '沙盒训练', '在独立目录更新参数并保存新的检查点。'],
  ];
  const issue = linked ? '固定批运行前请先断开 load_from 连线，否则上游训练节点可能先执行并连接模拟器。'
    : !fixed && selected !== 'sandbox' ? '请选择 fixed_batch 文件，或清除离线开关。'
    : conflict ? '检查模式冲突，请重新选择一个模式。'
    : fixed && (settings?.checkpoint || settings?.mode !== 'train' || settings?.restore_mode && settings.restore_mode !== 'strict')
      ? '固定批需要 train、strict 和空 checkpoint。'
    : fixed && sample && Number(sample.updates) !== 1 ? '请将 RLSample 的 updates 改为 1。' : '';
  return (
    <div className={styles.presetBlock + ' ' + ui.setup}>
      <div className={ui.head}>
        <b>{linked ? '固定批 · 上游检查点冲突' : fixed ? '固定批 · 本节点不连接模拟器' : environmentName(scene,id)}</b>
        <span>{settings?.device || scene.graphDevice || device || '默认设备'}</span>
      </div>
      <div>{describe(settings?.engine || 'auto')} · {describe(settings?.mode || 'preview')} · {describe(settings?.restore_mode || 'strict')}</div>
      {settings?.audit && <div>诊断级别 {describe(settings.audit)}</div>}
      {fixed && <>
        <div className={ui.modes} role="group" aria-label="固定批执行方式">
          {choices.map(([key,label,help]) => <button type="button" disabled={scene.readOnly || linked}
            key={key} title={help} aria-pressed={!conflict && key === selected}
            onClick={() => update(key)}>{label}</button>)}
        </div>
        {!conflict && <div aria-live="polite">{choices.find(([key]) => key === selected)?.[2]}</div>}
      </>}
      {issue && <div role="alert" className={ui.warning}>{issue}
        {!fixed && <button type="button" className={styles.presetConfigureBtn} disabled={scene.readOnly}
          onClick={() => update('sandbox')}>清除离线开关</button>}</div>}
      {sample && settings?.trace_graph !== false && settings?.audit !== 'full' &&
        <small>需要查看每条连接的梯度？将 audit 设为 full，并执行反向计算。</small>}
      {sample && settings?.mode === 'train' && !fixed && count > 0 && (
        <div>训练采样 {count} 环境 × {sample.steps} 步 = {count * sample.steps} 条/批，共 {sample.updates} 批</div>
      )}
      {!fixed && settings?.mode === 'eval' && <div>评估步数上限 {settings.eval_steps}，不更新参数。</div>}
      {settings?.mode === 'train' && optimizers.map((n) => <div key={n.id}>{n.data.label} 每批 {n.data.params.repeats} 次{fixed && selected !== 'sandbox' ? '检查' : '优化'}</div>)}
      {memories.map(({id: key, data: {label, type, params}}) => (
        <div key={key}>{label} · {type === 'RLDelay' ? '单步延迟 h' : type === 'RLLSTM' ? 'LSTM 状态 h、c' : 'GRU 状态 h'}
          {' · '}BPTT {params.bptt || '整段'} · 子序列 {params.sequence || '整段'}</div>
      ))}
      {!fixed && <div>{duration && '预期动作保持 ' + duration + ' · '}折扣按决策步，实时模式按经过时间折算</div>}
      {settings?.checkpoint && <div>检查点 {settings.checkpoint}</div>}
      <AgentCheck />
    </div>
  );
}

export function MemorySetup({ scene, id }: { scene: TabState; id: string }) {
  const [problem, warn] = useState('');
  const node = scene.nodes.find((n) => n.id === id)!;
  const { type, params, label } = node.data;
  const lstm = type === 'RLLSTM';
  const formula = upstream(scene,id,'cell');
  const state = (name: string) => {
    const src = upstream(scene,id,name+'_in');
    return src ? src.data.label + ' · ' + (src.data.params.initial ?? '见来源') : params.initial;
  };
  if (type === 'RLDelay') return (
    <div className={styles.presetBlock + ' ' + ui.setup}>
      <b>单步延迟 · 状态宽度 {params.hidden}</b>
      <div>初态 h = {state('h')} · y 读取上一步状态，h_out 写入本步结果。</div>
      <div>{formula ? 'cell 使用无参数函数 fn(x_t, h_in)。' : '默认写入 x，输入宽度须与状态宽度相同。'}</div>
    </div>
  );
  const wrap = () => {
    const store = useTabStore.getState();
    store.selectNodeExclusively(null);
    store.selectNodeExclusively(id);
    const result = store.collapseSelectionToSubgraph(label + ' Block', true);
    if (!result.ok) warn('无法创建子图 · ' + result.reason);
    else store.enterSubgraph(result.instanceId);
  };
  return (
    <div className={styles.presetBlock + ' ' + ui.setup}>
      <b>{type.slice(2)}Cell × {params.layers} · 隐藏宽度 {params.hidden}</b>
      <div>初态 h = {state('h')}{lstm && ' · c = ' + state('c')}</div>
      <div>参数{params.freeze ? '冻结' : '可训练'} · {upstream(scene,id,'share')?.data.label || '独立权重'}</div>
      <details>
        <summary>逐层结构</summary>
        {Array.from({length: Math.min(64, Number(params.layers))}, (_, i) =>
          <div key={i}>第 {i+1} 层 · {i ? params.hidden : 'x'} → {type.slice(2)}Cell → {params.hidden}</div>)}
        {params.layers > 64 && <small>仅列前 64 层</small>}
      </details>
      <div>{lstm ? 'h_in 与 c_in 可分别接 RLState。可用 RLLSTMFields 连接 cell 与 cell_c，或接返回 (h, c) 的门函数。' :
        'cell 可接由 RLGRUFields 与基础算子组成的门公式子图。'}</div>
      {formula && subgraphIdOf(formula.data.type) && (
        <button className={styles.presetConfigureBtn} onClick={() => {
          const store = useTabStore.getState();
          store.closeNodeDetail();
          store.enterSubgraph(formula.id);
        }}>进入 Cell 子图</button>
      )}
      <button className={styles.presetConfigureBtn} onClick={wrap} disabled={scene.readOnly}>封装并进入子图</button>
      <small>可选状态和模型共享请先连好，或进入后在子图内添加。封装会改变实例路径，旧检查点可能不兼容。进入后可分支或堆叠其他节点。</small>
      {problem && <div role="alert">{problem}</div>}
    </div>
  );
}
