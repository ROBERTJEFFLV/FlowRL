import { create } from 'zustand';
import type { Edge, Viewport, XYPosition } from '@xyflow/react';
import type { AppNode } from '../../types';
import { groupArchitecture } from './architecture';

type Positions = ReadonlyMap<string, XYPosition>;
const views = new Map<string, Map<string, Viewport>>();
export function rememberLayer(tab: string, layer: string, viewport: Viewport) {
  if (!views.has(tab)) views.set(tab, new Map());
  views.get(tab)!.set(layer, viewport);
}
export function layerViewport(tab: string, layer: string) {
  return views.get(tab)?.get(layer);
}

// Preserve identities of unmoved cards when dragging a different one.
const moved = new WeakMap<AppNode, AppNode>();
function atPosition(node: AppNode, position?: XYPosition) {
  if (!position || position === node.position) return node;
  let projection = moved.get(node);
  if (!projection || projection.position !== position) {
    projection = { ...node, position };
    moved.set(node, projection);
  }
  return projection;
}

// Navigation is not graph data. In particular it never enters the undo stack,
// project JSON or autosave. Subgraph navigation belongs to the native store.
export const useArchitectureView = create<{
  layers: Map<string, string>;
  positions: Map<string, Map<string, Positions>>;
  place: (tab: string, layer: string, points: Positions) => void;
  open: (tab: string, layer: string) => void;
  forget: (tab: string) => void;
}>(set => ({
  layers: new Map(), positions: new Map(),
  place: (tab, layer, points) => set(s => {
    if (!points.size || layer === 'overview' || layer === 'all') return s;
    const levels = new Map(s.positions.get(tab));
    const next = new Map(levels.get(layer));
    for (const [id, point] of points) next.set(id, point);
    levels.set(layer, next);
    return { positions: new Map(s.positions).set(tab, levels) };
  }),
  open: (tab, layer) => set(s => ({ layers: new Map(s.layers).set(tab, layer) })),
  forget: tab => set(s => {
    views.delete(tab);
    if (!s.layers.has(tab) && !s.positions.has(tab)) return s;
    const positions = new Map(s.positions);
    positions.delete(tab);
    const layers = new Map(s.layers);
    layers.delete(tab);
    return { layers, positions };
  }),
}));

export function projectLayer(nodes: AppNode[], edges: Edge[], requested?: string, nested = false,
  positions?: Positions, graph = groupArchitecture(nodes, edges)) {

  const available = !nested && nodes.length > 0;
  const isRL = nodes.some(n => /^(FlowRL|RL)/.test(n.data?.type) || n.data?.flowrlModule);
  const layer = !available ? 'all' : requested === 'all' || requested === 'overview' ||
    graph.modules.some(m => m.id === requested) ? requested! : isRL ? 'overview' : 'all';
  const inside = layer !== 'all' && layer !== 'overview';
  const here = (id: string) => graph.moduleByNode[id] === layer;
  return {
    layer, inside, graph, available,
    nodes: layer === 'all' ? nodes : nodes.filter(n => here(n.id)).map(n => atPosition(n, positions?.get(n.id))),
    edges: layer === 'all' ? edges : edges.filter(e => here(e.source) && here(e.target)),
  };
}
