import { readFileSync } from 'node:fs';
import { beforeEach, expect, it } from 'vitest';
import type { NodeDefinition } from '../types';
import { useNodeDefStore } from '../store/nodeDefStore';
import { useTabStore } from '../store/tabStore';
import { resolveSerializedNodes } from '../utils';
import { MODULE_ROLES } from '../components/FlowRL/architecture';
import { buildPluginAPI } from './api';
import { applyGraphOps, type GraphOp } from './ops';

const fixtures: { roles: string[]; valid: string[]; invalid: unknown[] } =
  JSON.parse(readFileSync('../../../tests/fixtures/module_roles.json', 'utf8'));
const definition: NodeDefinition = {
  node_name: 'RLDetach', category: 'FlowRL', description: '', params: [],
  inputs: [{ name: 'x', data_type: 'TENSOR', description: '', optional: false }],
  outputs: [{ name: 'out', data_type: 'TENSOR', description: '', optional: false }],
};
const defs = [definition];
const store = useTabStore.getState;
const tab = () => store().getActiveTab();
const apply = (operations: GraphOp[]) => buildPluginAPI('flowrl-designer', () => document.createElement('div'))
  .workspace.applyOperations({ tabId: tab().id, expectedRevision: tab().revision, atomic: true, operations });
const assign = (node_id: string, module: string): GraphOp => ({ op: 'set_module', node_id, module });
const connect = (source: string, target: string): GraphOp =>
  ({ op: 'connect', source, target, source_handle: 'out', target_handle: 'x' });

beforeEach(() => {
  useTabStore.setState({ tabs: [], activeTabId: '', clipboard: null });
  store().addTab('module');
  useNodeDefStore.setState({ definitions: defs });
});

it('accepts the shared role fixtures and rejects invalid module data without mutation', () => {
  expect(MODULE_ROLES).toEqual(fixtures.roles);
  const graph = { nodes: resolveSerializedNodes([{ id: 'a', type: 'RLDetach' }], defs, []), edges: [], segmentGroups: [] };
  Object.freeze(graph.nodes[0].data);
  for (const module of fixtures.valid) {
    const result = applyGraphOps(graph, defs, [assign('a', module)]);
    expect(result.nodes[0].data.flowrlModule).toBe(module);
    expect(result.dirtyIds).toEqual([]);
  }
  for (const module of fixtures.invalid) {
    const result = applyGraphOps(graph, defs, [assign('a', module as string)]);
    expect(result.results[0].ok).toBe(false);
    expect(result.nodes[0]).toBe(graph.nodes[0]);
    expect(result.mutated).toBe(false);
  }
});

it('resolves repeated references to the real id and undoes grouped wiring in one step', () => {
  const old = tab();
  const result = apply([
    { op: 'add_node', node_type: 'RLDetach', ref: 'a' },
    { op: 'add_node', node_type: 'RLDetach', ref: '__proto__' },
    assign('a', 'actor'), assign('a', 'user:共享'), assign('__proto__', 'critic'), connect('a', '__proto__'),
  ]);
  expect(result.committed).toBe(true);
  expect(result.revision).toBe(old.revision + 1);
  expect(tab().undoStack).toHaveLength(1);
  expect(result.results[3].node_id).toBe(result.refs.a);
  expect(tab().edges[0]).toMatchObject({ source: result.refs.a, target: result.refs['__proto__'] });
  expect(tab().nodes.map(n => n.data.flowrlModule)).toEqual(['user:共享', 'critic']);
  expect(store().getSerializedGraph().nodes[0].data.flowrlModule).toBe('user:共享');
  store().undo();
  expect(tab().nodes).toEqual(old.nodes);
  expect(tab().edges).toEqual(old.edges);
});

it('groups an opaque node without exposing parameters or creating usable ports', () => {
  const params = { width: 7 };
  store().loadGraphDocument({ nodes: resolveSerializedNodes([
    { id: 'old', type: 'Unknown', data: { params } }, { id: 'known', type: 'RLDetach' },
  ], defs, []), edges: [], boundFile: null });
  const before = tab().nodes[0].data;
  expect(apply([assign('old', 'actor')]).committed).toBe(true);
  expect(tab().nodes[0].data.params).toBe(before.params);
  expect(tab().nodes[0].data.definition).toBe(before.definition);
  const grouped = tab();
  expect(apply([assign('old', 'actor')]).committed).toBe(false);
  for (const invalid of [connect('old', 'known'), connect('known', 'old'), assign('gone', 'input'),
    { op: 'set_params', node_id: 'old', params: { width: 9 } } as const]) {
    expect(apply([assign('old', 'auto'), invalid]).committed).toBe(false);
    expect(tab()).toBe(grouped);
  }
  expect(apply([assign('old', 'auto')]).committed).toBe(true);
  expect(tab().nodes[0].data).not.toHaveProperty('flowrlModule');
  expect(store().getSerializedGraph().nodes[0].data).not.toHaveProperty('flowrlModule');
});

it('discards failed batches and refuses module writes during execution or read-only mode', () => {
  const create: GraphOp = { op: 'add_node', node_type: 'RLDetach', ref: 'new' };
  expect(apply([create, assign('new', 'user: ')]).committed).toBe(false);
  store().setTabReadOnly(true);
  expect(apply([create, assign('new', 'input')]).conflict).toBe('read_only');
  store().setTabReadOnly(false);
  store().setTabStatus(tab().id, 'running');
  expect(apply([create, assign('new', 'input')]).conflict).toBe('read_only');
  expect(tab().nodes).toEqual([]);
  expect(tab().undoStack).toEqual([]);
});
