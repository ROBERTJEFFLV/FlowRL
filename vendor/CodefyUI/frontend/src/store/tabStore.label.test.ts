/**
 * `data.label` survives serialization (#342).
 *
 * The deserializer has always read it (`utils/index.ts:505`,
 * `label: raw.data?.label ?? nodeType`) and the serializer never wrote it, so
 * a node renamed in the editor lost its name on save and `getGraph()` never
 * showed it. That asymmetry is what #342's round-trip criterion runs into.
 *
 * The other half of the fix is the one that keeps it cheap: a node nobody has
 * renamed serializes byte-identically to before, so this does not rewrite
 * every graph file in the repository.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { useTabStore } from './tabStore';
import { useNodeDefStore } from './nodeDefStore';
import { resolveSerializedNodes } from '../utils';
import type { NodeDefinition } from '../types';

vi.mock('./tabPersistence', () => ({
  readSnapshot: vi.fn(async () => null),
  writeSnapshot: vi.fn(async () => {}),
}));

const store = () => useTabStore.getState();

const DEF: NodeDefinition = {
  node_name: 'Dataset', category: 'data', description: '',
  inputs: [], outputs: [], params: [],
};

beforeEach(() => {
  useTabStore.setState({ tabs: [], activeTabId: null as unknown as string, clipboard: null });
  store().addTab('test');
  useNodeDefStore.setState({ definitions: [DEF], presets: [] } as never);
});

describe('label serialization', () => {
  it('omits label on a node nobody renamed', () => {
    store().addNode(DEF, { x: 0, y: 0 });
    const [node] = store().getSerializedGraph().nodes;
    expect(node.data.label).toBeUndefined();
    expect(Object.keys(node.data)).toEqual(['params']);
  });

  it('emits label once the node is renamed', () => {
    store().addNode(DEF, { x: 0, y: 0 });
    const id = store().getActiveTab().nodes[0].id;
    store().renameNode(id, 'Training set');
    const [node] = store().getSerializedGraph().nodes;
    expect(node.data.label).toBe('Training set');
  });

  it('round-trips: rename, serialize, resolve, still named', () => {
    store().addNode(DEF, { x: 0, y: 0 });
    const id = store().getActiveTab().nodes[0].id;
    store().renameNode(id, 'Training set');
    const serialized = store().getSerializedGraph();
    const resolved = resolveSerializedNodes(serialized.nodes, [DEF], []);
    expect(resolved[0].data.label).toBe('Training set');
  });

  it('a note carries no label field of its own', () => {
    store().addNote('text', { x: 0, y: 0 });
    const [note] = store().getSerializedGraph().nodes;
    expect(note.type).toBe('note');
    expect(note.data.label).toBeUndefined();
  });
});

/**
 * Start was the one node class the reader ignored a saved label on (review I1).
 *
 * `resolveSerializedNodes` has a dedicated Start branch, and it hardcoded
 * `label: 'Start'` instead of reading `raw.data?.label`. So a renamed Start --
 * by the canvas context menu, or by an agent's `set_node_meta`, which both
 * write the same `data.label` -- serialized its new name, came back as 'Start'
 * on the next load, and lost the key entirely on the save after that. The
 * rename reported success at every step and reverted anyway.
 */
describe('label serialization — the Start node', () => {
  const START: NodeDefinition = {
    node_name: 'Start', category: 'Control', description: '',
    inputs: [],
    outputs: [{ name: 'trigger', data_type: 'TRIGGER', description: '', optional: false }],
    params: [],
  };

  it('round-trips a renamed Start', () => {
    store().addNode(START, { x: 0, y: 0 });
    const id = store().getActiveTab().nodes[0].id;
    store().renameNode(id, 'Entry');

    const serialized = store().getSerializedGraph();
    expect(serialized.nodes[0].type).toBe('Start');
    expect(serialized.nodes[0].data.label).toBe('Entry');

    const resolved = resolveSerializedNodes(serialized.nodes, [START], []);
    expect(resolved[0].data.label).toBe('Entry');
  });

  it('falls back to Start when the file carries no label', () => {
    store().addNode(START, { x: 0, y: 0 });
    const serialized = store().getSerializedGraph();
    expect(serialized.nodes[0].data.label).toBeUndefined();

    const resolved = resolveSerializedNodes(serialized.nodes, [START], []);
    expect(resolved[0].data.label).toBe('Start');
    // The rest of the Start branch is untouched by the fix.
    expect(resolved[0].type).toBe('start');
    expect(resolved[0].data.type).toBe('Start');
  });
});

/**
 * The name has to survive being collapsed into a block, too (#400).
 *
 * Collapse is the one place where losing it is PERMANENT: the renamed node
 * leaves the canvas and the definition becomes the only record of it, so a
 * name dropped by `serializeInnerNode` cannot be recovered by any later edit.
 * The whole round trip is exercised here rather than in the pure unit tests
 * because it takes both halves -- the inner serializer writing the key and
 * `resolveSerializedNodes` reading it back on entry -- for the user to see
 * their own name again.
 */
describe('label serialization — a node collapsed into a block', () => {
  it('keeps a renamed node named through collapse, save and re-entry', () => {
    store().addNode(DEF, { x: 0, y: 0 });
    store().addNode(DEF, { x: 200, y: 0 });
    const [first, second] = store().getActiveTab().nodes;
    store().renameNode(first.id, 'Training set');
    store().setNodes(
      store().getActiveTab().nodes.map((n) => ({ ...n, selected: true })),
    );
    expect(store().collapseSelectionToSubgraph('Block').ok).toBe(true);

    // The saved FILE carries the key -- and only for the renamed node.
    const serialized = store().getSerializedGraph();
    const inner = serialized.subgraphs[0].nodes as any[];
    expect(inner.find((n) => n.id === first.id).data.label).toBe('Training set');
    expect(inner.find((n) => n.id === second.id).data).not.toHaveProperty('label');

    // ...and the name is on screen again when the user opens the block.
    const instance = store()
      .getActiveTab()
      .nodes.find((n) => String(n.data.type).startsWith('subgraph:'))!;
    expect(store().enterSubgraph(instance.id)).toBe(true);
    const opened = store().getActiveTab().nodes;
    expect(opened.find((n) => n.id === first.id)!.data.label).toBe('Training set');
    expect(opened.find((n) => n.id === second.id)!.data.label).toBe('Dataset');
  });
});

it('keeps per-instance aliases across shared edits, nesting and reload', () => {
  store().addNode(DEF, { x: 0, y: 0 });
  store().addNode(DEF, { x: 200, y: 0 });
  const selectAll = () => store().setNodes(store().getActiveTab().nodes.map(n => ({ ...n, selected: true })));
  selectAll();
  expect(store().collapseSelectionToSubgraph('Cell').ok).toBe(true);
  const first = store().getActiveTab().nodes[0];
  store().duplicateNode(first.id);
  store().renameNode(first.id, 'Encoder');
  const graph = store().getSerializedGraph();
  expect(graph.nodes.map(n => n.data.label)).toEqual(['Encoder', undefined]);
  const restored = resolveSerializedNodes(graph.nodes, [DEF], [], graph.subgraphs);
  expect(restored.map(n => n.data.label)).toEqual(['Encoder', 'Cell']);
  store().setNodes(restored);
  expect(store().enterSubgraph(first.id)).toBe(true);
  store().renameNode(store().getActiveTab().nodes[0].id, 'Shared input');
  store().exitSubgraph();
  expect(store().getActiveTab().nodes.map(n => n.data.label)).toEqual(['Encoder', 'Cell']);
  selectAll();
  expect(store().collapseSelectionToSubgraph('Outer').ok).toBe(true);
  expect(store().enterSubgraph(store().getActiveTab().nodes[0].id)).toBe(true);
  expect(store().getActiveTab().nodes.map(n => n.data.label)).toEqual(['Encoder', 'Cell']);
});

it('warns when removing a boundary node from a shared instance', async () => {
  const { useToastStore } = await import('./toastStore');
  store().addNode(DEF, { x: 0, y: 0 });
  const first = store().getActiveTab().nodes[0];
  store().setNodes([{...first, selected: true}]);
  const result = store().collapseSelectionToSubgraph('Cell', true);
  if (!result.ok) throw Error(result.reason);
  const block = store().getActiveTab().subgraphs[0];
  store().setSubgraphs([{...block, interface: {...block.interface,
    outputs: [{innerNode:first.id,innerPort:'out',port:'y',data_type:'ANY'}]}}]);
  store().duplicateNode(result.instanceId);
  store().renameNode(result.instanceId, 'Decoder');
  expect(store().enterSubgraph(result.instanceId)).toBe(true);
  store().deleteNode(first.id);
  const message = useToastStore.getState().toasts.slice(-1)[0]?.message;
  expect(message).toContain('Decoder');
  expect(message).toContain('Cell');
  expect(message).toContain('y');
});
