import { create } from 'zustand';
import { useEffect, useRef, type CSSProperties } from 'react';
import { useReactFlow } from '@xyflow/react';
import { useTabStore } from '../../store/tabStore';
import { runVersion } from '../../utils/flowrlRun';
import ui from './RunResults.module.css';

type Row = { source: string; target: string; norm?: number | null; state?: string | null };
type Line = { id: string; source: string; target: string; sourceHandle?: string | null; targetHandle?: string | null };
type Ink = { label: string; style: CSSProperties };
type GradientMap = { name: string; lines: Map<string, Ink>; total: number };
export const useGradientMap = create<GradientMap>(() => ({ name: '', lines: new Map(), total: 0 }));
let stop: (() => void) | undefined;

function clear() {
  stop?.();
  stop = undefined;
  useGradientMap.setState({ name: '', lines: new Map(), total: 0 });
}

// Only overlay unambiguous measured edges, never infer a value from neighbouring
// nodes. A port pair can occur multiple times inside a recurrent or shared call.
export function measuredLines(edges: Line[], rows: Row[]) {
  const key = (a: string, b: string) => JSON.stringify([a, b]);
  const single = new Map<string, Row | null>();
  let peak = 0;
  for (const r of rows) {
    const k = key(r.source, r.target);
    single.set(k, single.has(k) ? null : r);
    if (Number.isFinite(r.norm)) peak = Math.max(peak, r.norm!);
  }
  const lines = new Map<string, Ink>();
  for (const edge of edges) {
    const row = single.get(key(edge.source + '.' + edge.sourceHandle, edge.target + '.' + edge.targetHandle));
    if (!row) continue;
    const n = row.norm;
    const style: CSSProperties = { strokeWidth: 2 };
    if (row.state === '无路径') {
      style.stroke = 'var(--status-warning)';
      style.strokeDasharray = '9 5';
    } else if (row.state === '无需梯度') {
      style.stroke = 'var(--text-muted)';
    } else if (n === 0) {
      style.stroke = 'var(--status-warning)';
      style.strokeDasharray = '2 4';
    } else if (n != null && Number.isFinite(n) && n > 0) {
      style.stroke = 'var(--status-success)';
      style.strokeWidth = 2 + 4 * Math.sqrt(n / peak);
    } else continue;
    const label = (row.state ?? '梯度') + (n == null ? '' : ' · L₂ ' + Number(n.toPrecision(5)));
    lines.set(edge.id, {label, style});
  }
  return lines;
}

export function paintGradients(rows: Row[], name: string) {
  clear();
  const state = useTabStore.getState();
  const tab = state.tabs.find(t => t.id === state.activeTabId);
  if (!tab?.flowrlSubmitted || tab.flowrlSubmitted !== runVersion(state.getSerializedGraph())) return false;
  const lines = measuredLines(tab.edges, rows);
  if (!lines.size) return false;
  useGradientMap.setState({ name, lines, total: rows.length });
  stop = useTabStore.subscribe((next, prev) => {
    if (next.tabs === prev.tabs && next.activeTabId === prev.activeTabId) return;
    const current = next.tabs.find(t => t.id === next.activeTabId);
    if (!current || current.id !== tab.id || current.lastRunId !== tab.lastRunId ||
        current.flowrlSubmitted !== tab.flowrlSubmitted ||
        current.flowrlSubmitted !== runVersion(next.getSerializedGraph())) clear();
  });
  return true;
}

export function GradientLegend() {
  const view = useGradientMap();
  const legend = useRef<HTMLDivElement>(null);
  const { fitView } = useReactFlow();
  useEffect(() => {
    if (!view.lines.size) return;
    const id = requestAnimationFrame(() => {
      const height = legend.current?.offsetHeight ?? 50;
      void fitView({
        padding: { top: `${height + 24}px`, bottom: 0.08, left: 0.08, right: 0.08 },
        duration: 150,
      });
    });
    return () => cancelAnimationFrame(id);
  }, [view.lines, fitView]);
  if (!view.lines.size) return null;
  return <div ref={legend} className={ui.legend} role="region" aria-label="画布梯度图例">
    <b>{view.name} · {view.lines.size}/{view.total} 条</b>
    <span>实线越粗，梯度越大</span><span>虚线 无路径</span><span>点线 零梯度</span>
    <span>灰线 无需梯度</span>
    <button type="button" onClick={clear}>退出梯度图</button>
  </div>;
}
