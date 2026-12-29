import { useMemo } from 'react';
import type { Edge } from '@xyflow/react';
import type { AppNode } from '../../types';
import { useTabStore } from '../../store/tabStore';
import type { GraphSpec } from '../LayersEditor/graphSerialization';
import { groupArchitecture } from './architecture';
import css from './NodeInternals.module.css';

interface Props {
  node: AppNode;
  nodes: AppNode[];
  edges: Edge[];
  readOnly: boolean;
  onSource: (section: string) => void;
}

// Read the persisted graph directly. graphToFlow creates fresh editable nodes
// and can synthesize an empty graph when the original JSON was unreadable.
function readSpec(raw: unknown): GraphSpec | undefined {
  if (typeof raw !== 'string') return;
  try {
    const spec = JSON.parse(raw);
    if (spec?.version === 2 && Array.isArray(spec.nodes) && Array.isArray(spec.edges)
      && spec.nodes.every((n: GraphSpec['nodes'][number]) =>
        typeof n?.id === 'string' && typeof n.type === 'string')
      && spec.edges.every((e: GraphSpec['edges'][number]) =>
        typeof e?.source === 'string' && typeof e.target === 'string')) return spec;
  } catch { /* An unfinished project may have an invalid layers field. */ }
}

function endpoint(id: string, handle?: string | null) {
  return handle ? id + '.' + handle : id;
}

// Fixed branches from CanvasLearner.model. Leave dynamic input dimensions
// symbolic and never use width for the actor and critic output sizes.
function layerDescription(params: AppNode['data']['params']) {
  const width = params?.width ?? 16;
  switch (params?.kind ?? 'dense') {
    case 'dense': return 'Linear(…, ' + width + ') → Tanh';
    case 'cnn': return 'Conv2d(…, ' + width + ', 3, 2, 1) → ReLU → AdaptiveAvgPool2d(1) → Flatten';
    case 'actor': return 'Linear(…, self.head.width)';
    case 'critic': return 'Linear(…, 1)';
    case 'linear': return 'Linear(…, ' + width + ')';
    default: return '未知层类型';
  }
}

const helpers = new Map([
  ['RLGAE', 'gae'], ['RLReturn', 'elapsed_discount'], ['RLClip', 'CanvasLearner.clip'],
  ['RLLoop', 'unroll'], ['RLLoopFields', 'unroll'], ['RLSoftUpdate', 'CanvasLearner.update'],
  ['RLOptimize', 'CanvasLearner.optimize'], ['RLSample', 'CanvasLearner.decide'],
  ['RLPendulum', 'Dynamics.__call__'], ['RLGRU', 'Frame.gate_formula'], ['RLLSTM', 'Frame.gate_formula'],
]);

export function NodeInternals({ node, nodes, edges, readOnly, onSource }: Props) {
  const layers = useTabStore(s => s.openLayersModal);
  const detail = useTabStore(s => s.openNodeDetail);
  const refs = useMemo(() => groupArchitecture(nodes, edges).models.filter(m =>
    m.owner === node.id || m.aliases.includes(node.id) || m.calls.includes(node.id) ||
    m.definition === node.id), [nodes, edges, node.id]);
  const definition = nodes.find(n => n.id === refs[0]?.definition) ?? node;
  const type = node.data.type;
  const kind = definition.data.type;
  const params = definition.data.params;
  const spec = useMemo(() => kind === 'SequentialModel' ? readSpec(params?.layers) : undefined,
    [kind, params?.layers]);
  const script = kind === 'PythonScript';
  const model = ['RLLayer', 'RLCall', 'RLNetwork', 'RLTarget'].includes(type);
  const helper = helpers.get(type);
  return <section aria-label="内部结构" className={css.panel}>
    {refs.map(ref => <div key={ref.owner} className={css.ref}>
      <div>模型定义 · {ref.definition}</div>
      <div>权重 · {ref.owner}{ref.targetOf && '（独立副本，来源 ' + ref.targetOf + '）'}</div>
      {ref.aliases.length > 0 && <div>共享引用 · {ref.aliases.join('、')}</div>}
      <div>调用点 · {ref.calls.join('、') || '暂无'}</div>
    </div>)}
    {kind === 'SequentialModel' ? <>
      {spec ? <div className={css.graph} tabIndex={0}>
        <strong>层 · {spec.nodes.length}</strong>
        {spec.nodes.map((n, i) => <div key={i}><b>{n.id} · {n.type}</b>
          {n.params && <code>{JSON.stringify(n.params)}</code>}
          {n.ports && <code>{JSON.stringify(n.ports)}</code>}
        </div>)}
        <strong>连接 · {spec.edges.length}</strong>
        {spec.edges.map((e, i) => <code key={i}>
          {endpoint(e.source, e.sourceHandle)} → {endpoint(e.target, e.targetHandle)}
        </code>)}
      </div> : <span>无法读取 v2 层图，请检查模型定义。</span>}
      <button type="button" disabled={readOnly} onClick={() => layers(definition.id)}>打开层编辑器</button>
    </> : kind === 'RLLayer' ? <>
      <button type="button" onClick={() => onSource('CanvasLearner.model')}>
        <code>{layerDescription(params)}</code>查看模型实现
      </button>
      {definition.id !== node.id && <button type="button" disabled={readOnly}
        onClick={() => detail(definition.id)}>编辑定义参数 · {definition.id}</button>}
    </> : script ? <>
      <strong>项目脚本 · {definition.id}</strong>
      {typeof params?.code === 'string' && params.code.trim()
        ? <pre tabIndex={0}>{params.code}</pre> : <span>暂无项目脚本。</span>}
    </> : model && <span>{kind === 'RLNetwork' || kind === 'RLCall' || kind === 'RLTarget'
      ? '未连接可识别的模型定义。' : '动态模型，请查阅定义节点的实现。'}</span>}
    {type !== 'PythonScript' && <>
      <button type="button" onClick={() => onSource(model && type === 'RLNetwork'
        ? 'CanvasLearner._network_owner' : type === 'RLTarget' ? 'CanvasLearner.model'
        : type.startsWith('RL') ? 'Frame.compute' : 'execute')}>查看调用实现 · {type}</button>
      {helper && <button type="button" onClick={() => onSource(helper)}>{helper}</button>}
    </>}
  </section>;
}
