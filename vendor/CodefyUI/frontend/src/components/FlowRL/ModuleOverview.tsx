import { useId, useState, type CSSProperties } from 'react';
import type { AppNode } from '../../types';
import type { Architecture, ModuleLink, ModuleRole } from './architecture';
import ui from './ModuleOverview.module.css';

const roles: Record<ModuleRole, [string, string]> = {
  input: ['观测', 'data'], frontend: ['特征前端', 'rnn'], fusion: ['融合', 'llm'],
  actor: ['Actor 策略', 'cnn'], critic: ['Critic 价值', 'classical'], sampling: ['采样', 'normalization'],
  rollout: ['可微展开', 'tensorops'], loss: ['损失', 'diffusion'], update: ['更新', 'training'],
  run: ['运行', 'io'], other: ['其他', 'utility'],
};
export const moduleTitle = (id: string): string =>
  id.startsWith('user:') ? id.slice(5) : roles[id as ModuleRole]?.[0] ?? id;
export const moduleColor = (id: string): string =>
  `var(--cat-${roles[id as ModuleRole]?.[1] ?? 'transformer'})`;

const WIDTH = 760, CARD = 112, HEIGHT = 76;
type Point = { x: number; y: number; row: number; col: number };

function layout(graph: Architecture) {
  const pending = new Set(graph.modules.map(m => m.id));
  const points = new Map<string, Point>();
  function place(row: number, columns: string[][]) {
    const slots = columns.map(col => col.filter(id => pending.has(id))).filter(col => col.length);
    slots.forEach((col, i) => col.forEach((id, j) => {
      const x = slots.length === 1 ? WIDTH / 2 : 72 + i * (WIDTH - 144) / (slots.length - 1);
      const y = row ? 298 + 128 * (row - 1) : 106 + (j - (col.length - 1) / 2) * 100;
      points.set(id, { x, y, row, col: i });
      pending.delete(id);
    }));
  }
  place(0, [['input'], ['frontend'], ['fusion'], ['actor', 'critic'], ['sampling']]);
  place(1, [['rollout'], ['loss'], ['update'], ['run']]);
  let row = 2;
  while (pending.size) place(row++, [...pending].slice(0, 5).map(id => [id]));
  return { points, height: 392 + 128 * (row - 2) };
}

// Keep long links out of the middle of a card. Lane changes are drawn dashed;
// as with the other links, their arrow follows the real source → target.
function route(a: Point, b: Point, i: number) {
  const sign = Math.sign(b.x - a.x);
  const middle = (a.x + b.x) / 2;
  if (a.row === b.row && a.col === b.col) {
    const dy = Math.sign(b.y - a.y);
    return { d: `M${a.x},${a.y + dy * HEIGHT / 2} V${b.y - dy * (HEIGHT / 2 + 3)}`,
      x: middle, y: (a.y + b.y) / 2 };
  }
  if (a.row === b.row && Math.abs(a.col - b.col) === 1) {
    const start = a.x + sign * CARD / 2, end = b.x - sign * (CARD / 2 + 3);
    return { d: `M${start},${a.y} C${middle},${a.y} ${middle},${b.y} ${end},${b.y}`,
      x: middle, y: (a.y + b.y) / 2 };
  }
  const lane = (i % 5 - 2) * 9;
  const via = a.row === b.row ? (a.row ? a.y + 59 : 220)
    : 224 + Math.min(a.row, b.row) * 128;
  const y = via + lane;
  const start = a.y === 56 ? a.x - CARD / 2 - 12 : a.x + lane;
  const end = b.y === 56 ? b.x + CARD / 2 + 12 : b.x - lane;
  const from = a.y === 56 ? `M${a.x - CARD / 2},${a.y} H${start}`
    : `M${start},${a.y + Math.sign(y - a.y) * HEIGHT / 2}`;
  const to = b.y === 56 ? `V${b.y} H${b.x + CARD / 2 + 3}`
    : `V${b.y + Math.sign(y - b.y) * (HEIGHT / 2 + 3)}`;
  // Offset counters along the wire, so parallel feedback lanes with the
  // same midpoint still have distinct click targets on small screens.
  const offset = Math.min(78, Math.max(0, Math.abs(end - start) / 2 - 12)) * lane / 18;
  return { d: `${from} V${y} H${end} ${to}`, x: (start + end) / 2 + offset, y };
}

interface Props {
  graph: Architecture;
  nodes: AppNode[];
  onOpen: (id: string) => void;
}
const stop = (e: { stopPropagation(): void }) => e.stopPropagation();
const linkTitle = (l: ModuleLink) => moduleTitle(l.source) + ' → ' + moduleTitle(l.target);

export function ModuleOverview({ graph, nodes, onOpen }: Props) {
  const [selection, select] = useState<ModuleLink | 'all' | null>(null);
  const active = graph.links.find(l => selection && selection !== 'all' &&
    l.source === selection.source && l.target === selection.target);
  const arrow = useId();
  const labels = new Map(nodes.map(n => [n.id, n.data?.label || n.data?.type || n.type || n.id]));
  const { points, height } = layout(graph);
  const pos = (x: number, y: number) => ({ left: 100 * x / WIDTH + '%', top: 100 * y / height + '%' });
  const routes = graph.links.map((l, i) => {
    const a = points.get(l.source)!, b = points.get(l.target)!;
    return { ...route(a, b, i), l, across: a.row !== b.row || b.x <= a.x };
  });
  const details = selection === 'all' ? graph.links : active ? [active] : [];
  return <section className={`${ui.overview} nodrag nopan nowheel`} aria-label="网络架构总览"
    onPointerDown={stop} onMouseDown={stop} onClick={stop} onDoubleClick={stop}
    onContextMenu={e => { e.preventDefault(); stop(e); }}
    onKeyDown={e => { if (e.key === 'Escape' && details.length) { select(null); stop(e); } }}>
    <header className={ui.legend}>
      <strong>{nodes.length} 节点 · {graph.modules.length} 模块</strong>
      <span>实线 同行　┄ 跨行或反馈</span>
      <button disabled={!graph.links.length} onClick={() => select('all')}>全部跨模块连线 ›</button>
    </header>
    <div className={ui.scroll}>
      <div className={ui.map} style={{ aspectRatio: WIDTH / height }}>
        <svg viewBox={`0 0 ${WIDTH} ${height}`} className={ui.wires} aria-hidden="true">
          <defs><marker id={arrow} markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0 0L6 3L0 6Z" fill="var(--text-muted)" />
          </marker></defs>
          {routes.map(({ d, l, across }) =>
            <g key={linkTitle(l) + l.edges[0]} className={ui.wire}
              data-selected={active === l} onClick={() => select(l)}>
              <title>{linkTitle(l)}</title>
              <path d={d} stroke="transparent" strokeWidth={13} />
              <path d={d} strokeDasharray={across ? '5 4' : undefined} markerEnd={`url(#${arrow})`} />
            </g>)}
        </svg>
        {routes.map(({ x, y, l }) =>
          <button className={ui.count} style={pos(x, y)} key={l.edges[0]}
            title={linkTitle(l)} aria-label={`${linkTitle(l)}，${l.edges.length} 条连线`}
            aria-expanded={active === l} onClick={() => select(active === l ? null : l)}>
            {l.edges.length}
          </button>)}
        {graph.modules.map(m => {
          const p = points.get(m.id)!;
          const title = moduleTitle(m.id);
          return <button key={m.id} className={ui.card} title={title} aria-label={`进入${title}`}
            style={{ ...pos(p.x, p.y), '--hue': moduleColor(m.id), width: CARD / WIDTH * 100 + '%',
              height: HEIGHT / height * 100 + '%' } as CSSProperties} onClick={() => onOpen(m.id)}>
            <strong>{title}</strong>
            <span>{m.nodes.length} 节点</span>
            <span>入 {m.incoming.length}　出 {m.outgoing.length}</span>
          </button>;
        })}
      </div>
    </div>
    {details.length > 0 && <aside aria-label="跨模块连线详情" className={ui.details}>
      <header>
        <strong>{active ? linkTitle(active) : '全部跨模块连线'}</strong>
        <button autoFocus onClick={() => select(null)}>关闭</button>
      </header>
      {details.map(l => <div className={ui.group} key={l.edges[0]}>
        <button onClick={() => onOpen(l.source)}>{moduleTitle(l.source)}</button> →{' '}
        <button onClick={() => onOpen(l.target)}>{moduleTitle(l.target)}</button>
        {l.edges.map(i => {
          const e = graph.edges[i];
          return <div key={i} className={ui.edge}>
            <span>{labels.get(e.source)} → {labels.get(e.target)}</span>
            <code>{e.source}.{e.sourceHandle ?? '∅'} → {e.target}.{e.targetHandle ?? '∅'}</code>
            <small>边 {i} · {e.id ?? '无 ID'}</small>
          </div>;
        })}
      </div>)}
    </aside>}
  </section>;
}

// The standalone SVG uses exactly the same card geometry and wire routing.
export { layout as overviewLayout, route as overviewRoute, WIDTH, CARD, HEIGHT };
