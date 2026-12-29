import { beforeEach, expect, it, vi } from 'vitest';
import { useUIStore } from './uiStore';
import * as workspace from '../utils/workspaceLock';
import { useArchitectureView } from '../components/FlowRL/architectureView';
import { resolveSerializedNodes } from '../utils';
import { useTabStore } from './tabStore';

const store = useTabStore.getState;
const tab = () => store().getActiveTab();
const graph = () => store().getSerializedGraph();
const step = () => store().addNode({
  node_name: 'RLDetach', category: 'FlowRL', description: '', inputs: [], outputs: [], params: [],
}, { x: 4, y: 7 });
const layer = (name: string) => useArchitectureView.getState().open(tab().id, name);

beforeEach(() => {
  store().addTab('test');
  store().loadGraphDocument({
    nodes: resolveSerializedNodes([
      { id: 'a', type: 'RLLayer', data: { params: { kind: 'actor' } } },
      { id: 'b', type: 'RLLayer', data: { params: { kind: 'critic' } } },
    ], [], []), edges: [], boundFile: null,
  });
});

it('commits a display group once, round-trips JSON through native loading and removes it on auto', () => {
  const before = tab().revision;
  expect(store().setNodeModule('a', 'user:导航')).toBe(true);
  expect(tab().revision).toBe(before + 1);
  expect(tab().dirtyNodeIds.has('a')).toBe(true);
  expect(store().setNodeModule('a', 'user:导航')).toBe(false);
  expect(tab().undoStack).toHaveLength(1);
  const saved = JSON.parse(JSON.stringify(graph()));
  expect(saved.nodes[0].data).toEqual({ params: { kind: 'actor' }, flowrlModule: 'user:导航' });
  store().undo();
  expect(tab().nodes[0].data).not.toHaveProperty('flowrlModule');
  store().redo();
  store().loadGraphDocument({
    ...saved, nodes: resolveSerializedNodes(saved.nodes, [], []), boundFile: null,
  });
  expect(tab().nodes[0].data.flowrlModule).toBe('user:导航');
  expect(store().setNodeModule('a', 'auto')).toBe(true);
  expect(graph().nodes[0].data).not.toHaveProperty('flowrlModule');
  expect(tab().nodes[0].data).not.toHaveProperty('flowrlModule');
});

it('inherits a chosen layer during drop and paste, including undo and tab isolation', () => {
  layer('actor');
  step();
  expect(tab().nodes[2].data.flowrlModule).toBe('actor');
  store().selectNodeExclusively(tab().nodes[2].id);
  store().copySelectedNodes();
  layer('critic');
  store().pasteNodes();
  expect(tab().nodes[3].data.flowrlModule).toBe('critic');
  expect(tab().nodes[2].data.flowrlModule).toBe('actor');
  store().undo();
  expect(tab().nodes).toHaveLength(3);
  store().addTab('other');
  step();
  expect(tab().nodes[0].data).not.toHaveProperty('flowrlModule');
  store().pasteNodes();
  expect(tab().nodes[1].data.flowrlModule).toBe('actor');
});

it('declines invalid or missing assignments, read-only and running tabs without taking an undo frame', () => {
  const before = tab().revision;
  for (const bad of ['user:', 'user: ', 'user:a\nb', 'not-a-role', 'user:' + '长'.repeat(49)]) {
    expect(store().setNodeModule('a', bad)).toBe(false);
  }
  expect(store().setNodeModule('unknown', 'actor')).toBe(false);
  store().setTabReadOnly(true);
  expect(store().setNodeModule('b', 'actor')).toBe(false);
  step();
  store().setTabReadOnly(false);
  store().setTabStatus(tab().id, 'running');
  expect(store().setNodeModule('b', 'actor')).toBe(false);
  step();
  expect(tab().undoStack).toHaveLength(0);
  expect(tab().revision).toBe(before);
});

it('round-trips each serialized node kind and discards malformed module hints', () => {
  const raw = ['Start', 'note', 'preset:agent', 'subgraph:block', 'Unknown'].map((type, i) =>
    ({ id: String(i), type, data: { flowrlModule: 'user:共享' } }));
  store().loadGraphDocument({ nodes: resolveSerializedNodes(raw, [], []), edges: [], boundFile: null });
  const saved = graph();
  expect(saved.nodes.map(n => n.data.flowrlModule)).toEqual(raw.map(n => n.data.flowrlModule));
  raw[0].data.flowrlModule = 'auto';
  expect(resolveSerializedNodes(raw, [], [])[0].data).not.toHaveProperty('flowrlModule');
});

it('limits layout and clipboard selection to one module, without editing the document', () => {
  const id = tab().id;
  layer('actor');
  step();
  const last = tab().nodes[2].id;
  store().setEdges([{ source: 'a', target: last, id: 'internal' }, { source: 'b', target: last, sourceHandle: 'model', id: 'outer' }]);
  store().selectNodeExclusively('b');
  store().copySelectedNodes();
  expect(store().clipboard?.nodes.some(n => n.id === 'b')).toBeFalsy();
  const original = tab();
  const saved = graph();
  store().applyLayout('all');
  const points = useArchitectureView.getState().positions.get(id)?.get('actor');
  expect([...points!.keys()]).toEqual(['a', last]);
  expect(points!.get(last)!.x).toBeGreaterThan(points!.get('a')!.x);
  expect(useUIStore.getState().layoutFitRequests[id]).toBeDefined();
  expect(tab()).toBe(original);
  expect(graph()).toEqual(saved);
  layer('overview');
  store().applyLayout('all');
  expect(tab()).toBe(original);
  layer('all');
  store().applyLayout('all');
  expect(tab().undoStack.length).toBe(original.undoStack.length + 1);
});

it('forgets only the replaced, cleared or closed document across two tabs', () => {
  const view = useArchitectureView.getState;
  const first = tab().id;
  const doc = { nodes: tab().nodes, edges: tab().edges, boundFile: null };
  layer('actor');
  store().applyLayout('all');
  const second = store().createTab();
  store().loadGraphDocument(doc);
  layer('critic');
  store().applyLayout('all');
  expect(view().positions.get(first)?.has('critic')).toBe(false);
  expect(view().positions.get(second)?.has('critic')).toBe(true);
  store().loadGraphDocumentInto(first, doc);
  expect(view().positions.has(first)).toBe(false);
  expect(view().layers.get(second)).toBe('critic');
  store().clear();
  expect(view().positions.has(second)).toBe(false);
  expect(view().layers.has(second)).toBe(false);
  expect(useUIStore.getState().layoutFitRequests[second]).toBeUndefined();
  store().setActiveTab(first);
  layer('actor');
  store().applyLayout('all');
  store().removeTab(first);
  expect(view().positions.has(first)).toBe(false);
  expect(view().layers.has(first)).toBe(false);
});

it('keeps locked, read-only and running tabs unchanged in both layout modes', () => {
  const lock = vi.spyOn(workspace, 'getWorkspaceLock').mockReturnValue({
    canWrite: () => false,
  } as ReturnType<typeof workspace.getWorkspaceLock>);
  const apply = () => {
    const before = tab();
    for (const name of ['all', 'actor']) {
      layer(name);
      store().applyLayout('all');
    }
    expect(tab()).toBe(before);
    expect(useArchitectureView.getState().positions.has(before.id)).toBe(false);
  };
  try { apply(); } finally { lock.mockRestore(); }
  store().setTabReadOnly(true);
  apply();
  store().setTabReadOnly(false);
  store().setTabStatus(tab().id, 'running');
  apply();
});
