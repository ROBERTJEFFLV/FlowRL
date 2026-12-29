import { useState } from 'react';
import type { Edge } from '@xyflow/react';
import { NodeFormula } from './NodeFormula';
import { NodeInternals } from './NodeInternals';
import type { AppNode } from '../../types';
import { useTabStore } from '../../store/tabStore';
import { NodeSource } from './NodeSource';
import styles from './ArchitectureInspector.module.css';

// Only these enumerations influence source lookup. Never send the project's
// params, script text, file names or labels to this endpoint.
const variants = new Map([
  ['RLLayer', 'kind'], ['RLMath', 'op'], ['RLDetach', 'mode'],
  ['RLJoin', 'axis'], ['RLOptimize', 'optimizer'],
]);

export function ArchitectureInspector({ node, nodes, edges, readOnly }: {
  node: AppNode; nodes: AppNode[]; edges: Edge[]; readOnly: boolean;
}) {
  const [internal, showInternals] = useState(false);
  const [section, setSection] = useState<string>();
  function showSource(name: string) {
    setSection(name);
    showInternals(false);
  }
  const detail = useTabStore(s => s.openNodeDetail);
  const type = node.data.definition?.node_name || node.data.type;
  const field = variants.get(type);
  const choice = field ? node.data.params?.[field] : undefined;
  const options = node.data.definition?.params?.find(p => p.name === field)?.options;
  const variant = typeof choice === 'string' && options?.includes(choice) ? choice : undefined;
  if (!type || node.data.isPreset || node.type === 'subgraphNode') return null;

  return <div className={styles.inspector}>
    <div className={styles.actions}>
      <button type="button" aria-pressed={internal} onClick={() => showInternals(!internal)}>
        {internal ? '查看源码' : '内部结构'}
      </button>
      <button type="button" onClick={() => detail(node.id)}>
        {type === 'PythonScript' ? '打开项目脚本编辑器' : '参数与调试'}
      </button>
    </div>
    <NodeFormula node={node} nodes={nodes} edges={edges} />
    {internal
      ? <NodeInternals {...{ node, nodes, edges, readOnly }} onSource={showSource} />
      : <NodeSource nodeType={type} variant={variant} section={section} />}
  </div>;
}
