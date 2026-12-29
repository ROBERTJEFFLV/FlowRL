import { useMemo, useState, type CSSProperties } from 'react';
import type { AppNode } from '../../types';
import type { Architecture } from './architecture';
import { moduleColor, moduleTitle } from './ModuleOverview';
import styles from './ModuleBoundary.module.css';

interface BoundaryProps {
  graph: Architecture;
  nodes: AppNode[];
  moduleId: string;
  onJump: (moduleId: string, nodeId: string) => void;
}

/** Read-only references outside the ReactFlow node and edge collections. */
export function ModuleBoundary({ graph, nodes, moduleId, onJump }: BoundaryProps) {
  const names = useMemo(() => {
    const labels = new Map(nodes.map(n => [n.id, n.data.label || n.data.type || n.id]));
    const counts = new Map<string, number>();
    for (const name of labels.values()) counts.set(name, (counts.get(name) ?? 0) + 1);
    for (const [id, name] of labels) {
      if (counts.get(name)! > 1) labels.set(id, name + ' · ' + id.slice(0, 8));
    }
    return labels;
  }, [nodes]);
  const current = graph.modules.find(m => m.id === moduleId);
  if (!current) return null;
  return <>{(['incoming', 'outgoing'] as const).map(direction => {
    const indices = current[direction];
    return indices.length > 0 && <BoundarySide key={moduleId + direction}
      {...{ graph, names, direction, indices, onJump }} />;
  })}</>;
}

function BoundarySide({ graph, names, direction, indices, onJump }: Pick<BoundaryProps, 'graph' | 'onJump'> & {
  names: Map<string, string>;
  direction: 'incoming' | 'outgoing';
  indices: number[];
}) {
  const [expanded, setExpanded] = useState(true);
  const incoming = direction === 'incoming';
  const title = incoming ? '外部来源' : '下游去向';
  const endpoint = (id: string, port?: string | null) =>
    (names.get(id) || id) + (port ? '.' + port : '');
  return (
    <aside aria-label={title} className={`${styles.side} ${styles[direction]} nodrag nopan nowheel`}
      onMouseDown={e => e.stopPropagation()}>
      <button type="button" className={styles.heading} aria-expanded={expanded}
        onClick={() => setExpanded(value => !value)}>
        {title} · {indices.length}<span aria-hidden>{expanded ? '−' : '+'}</span>
      </button>
      {expanded && <div className={styles.list}>
        {indices.map(i => {
          const edge = graph.edges[i];
          const peer = incoming ? edge.source : edge.target;
          const group = graph.moduleByNode[peer];
          const from = endpoint(edge.source, edge.sourceHandle);
          const to = endpoint(edge.target, edge.targetHandle);
          const label = moduleTitle(group);
          return (
            <button key={i} type="button" className={styles.edge}
              data-edge-id={edge.id}
              style={{ '--peer': moduleColor(group) } as CSSProperties}
              aria-label={`跳转到${label}，${from} → ${to}`}
              title={`${from} (${edge.source}) → ${to} (${edge.target})`}
              onClick={() => onJump(group, peer)}>
              <strong>{label}</strong>
              <span>{from}</span>
              <span>→ {to}</span>
            </button>
          );
        })}
      </div>}
    </aside>
  );
}
