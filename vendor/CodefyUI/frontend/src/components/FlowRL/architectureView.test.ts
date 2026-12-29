import { expect, it } from 'vitest';
import { projectLayer, useArchitectureView, rememberLayer, layerViewport } from './architectureView';
import type { AppNode } from '../../types';

const nodes: AppNode[] = ['RLInput', 'RLLayer', 'RLSample', 'RLLoop'].map((type, i) => ({
  id: String(i), position: { x: i * 100, y: 0 },
  data: { label: type, type, params: i === 1 ? {kind: 'actor'} : {} },
}));
const edges = [{id: 'e', source: '1', sourceHandle: 'out', target: '2', targetHandle: 'actor'}];

it('native empty and subgraph levels are editable and layer switches do not mutate tabs', () => {
  expect(projectLayer([], []).layer).toBe('all');
  const before = JSON.stringify([nodes, edges]);
  expect(projectLayer(nodes, edges).layer).toBe('overview');
  expect(projectLayer(nodes, edges, 'actor', true).nodes).toBe(nodes);
  const { open, forget } = useArchitectureView.getState();
  open('a', 'actor'); open('b', 'all');
  const view = (id: string) => projectLayer(nodes, edges, useArchitectureView.getState().layers.get(id));
  expect(view('a').nodes).toEqual([nodes[1]]);
  expect(view('a').edges).toHaveLength(0);
  expect(view('b').edges).toBe(edges);
  expect(view('a').graph.edges[0]).toBe(edges[0]);
  forget('a'); forget('b');
  expect(JSON.stringify([nodes, edges])).toBe(before);
});

it('isolates layer transforms and reuses every unmoved card', () => {
  const ui = useArchitectureView.getState;
  const actors = Array.from({length: 300}, (_, i) => ({...nodes[1], id: String(i)}));
  const view = () => projectLayer(actors, [], 'actor', false, ui().positions.get('a')?.get('actor'));
  const point = { x: 678, y: -9 };
  ui().place('a', 'actor', new Map([['6',point]]));
  const first = view().nodes;
  ui().place('a', 'actor', new Map([['9',point]]));
  const second = view().nodes;
  expect(second.filter((n,i) => first[i] !== n)).toHaveLength(1);
  expect(first[6].position).toEqual(point);
  expect(actors[6].position).not.toEqual(point);
  expect(ui().positions.get('a')?.has('critic')).toBe(false);
  expect(ui().positions.has('b')).toBe(false);
  rememberLayer('a', 'actor', { ...point, zoom: .65 });
  expect(layerViewport('a', 'actor')?.zoom).toBe(.65);
  expect(layerViewport('a', 'critic')).toBeUndefined();
  expect(layerViewport('b', 'actor')).toBeUndefined();
  ui().forget('a');
  expect(layerViewport('a', 'actor')).toBeUndefined();
  expect(ui().positions.has('a')).toBe(false);
});
