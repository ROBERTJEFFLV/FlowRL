import { useState } from 'react';
import type { TabState } from '../../store/tabStore';
import { useTabStore } from '../../store/tabStore';
import { subgraphIdOf } from '../../utils/subgraph';
import styles from '../NodeDetailModal/NodeDetailModal.module.css';

type Scene = Pick<TabState, 'nodes' | 'edges'>;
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
  const settings = scene.nodes.find((n) => n.id === id)?.data.params;
  const env = upstream(scene, id, 'env')?.data.params;
  const path = new Set([id]);
  for (const target of path) {
    for (const e of scene.edges) if (e.target === target) path.add(e.source);
  }
  const connected = scene.nodes.filter((node) => path.has(node.id));
  const sample = connected.find((n) => n.data.type === 'RLSample')?.data.params;
  const optimizers = connected.filter((n) => n.data.type === 'RLOptimize');
  const memories = connected.filter((n) => ['RLGRU', 'RLLSTM'].includes(n.data.type));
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
  return (
    <div className={styles.presetBlock}>
      <b>{settings?.fixed_batch ? '固定批 · 零在线采集' : environmentName(scene,id)}</b>
      <div>{settings?.engine || 'auto'} · {settings?.mode} · {settings?.restore_mode || 'strict'}</div>
      {sample && !settings?.fixed_batch && count > 0 && (
        <div>训练采样 {count} 环境 × {sample.steps} 步 = {count * sample.steps} 条/批，共 {sample.updates} 批</div>
      )}
      {optimizers.map((n) => <div key={n.id}>{n.data.label} 每批 {n.data.params.repeats} 次优化</div>)}
      {memories.map((n) => <div key={n.id}>{n.data.label} · BPTT {n.data.params.bptt || '整段'} · 子序列 {n.data.params.sequence || '整段'}</div>)}
      <div>{duration && '预期动作保持 ' + duration + ' · '}折扣按决策步，实时模式按经过时间折算</div>
      {settings?.checkpoint && <div>检查点 {settings.checkpoint}</div>}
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
  const wrap = () => {
    const store = useTabStore.getState();
    store.selectNodeExclusively(null);
    store.selectNodeExclusively(id);
    const result = store.collapseSelectionToSubgraph(label + ' Block', true);
    if (!result.ok) warn('无法创建子图 · ' + result.reason);
    else store.enterSubgraph(result.instanceId);
  };
  return (
    <div className={styles.presetBlock}>
      <b>{type.slice(2)}Cell × {params.layers} · 隐藏宽度 {params.hidden}</b>
      <div>初态 h = {state('h')}{lstm && ' · c = ' + state('c')}</div>
      <div>参数{params.freeze ? '冻结' : '可训练'} · {upstream(scene,id,'share')?.data.label || '独立权重'}</div>
      <details>
        <summary>逐层结构</summary>
        {Array.from({length: Math.min(64, Number(params.layers))}, (_, i) =>
          <div key={i}>第 {i+1} 层 · {i ? params.hidden : 'x'} → {type.slice(2)}Cell → {params.hidden}</div>)}
        {params.layers > 64 && <small>仅列前 64 层</small>}
      </details>
      <div>{lstm ? 'h_in 与 c_in 可分别接 RLState，暂不支持逐门编辑。' :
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
