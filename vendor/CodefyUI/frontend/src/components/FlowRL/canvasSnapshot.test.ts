import { readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import type { NodeDefinition } from '../../types';
import { useTabStore, type TabState } from '../../store/tabStore';
import { resolveSerializedNodes } from '../../utils';
import { groupArchitecture, MODULE_ROLES } from './architecture';
import { canvasSnapshot, scriptSources } from './canvasSnapshot';

function definition(node_name: string, input: string[] = [], output: string[] = []): NodeDefinition {
  const port = (name: string) => ({name, data_type: 'ANY', description: 'PRIVATE', optional: false});
  return {node_name, inputs: [...new Set(input)].map(port), outputs: [...new Set(output)].map(port), params: [],
    category: 'FlowRL', description: 'PRIVATE'};
}

function tabOf(nodes: unknown[], edges: TabState['edges'], definitions: NodeDefinition[]): TabState {
  return { ...useTabStore.getState().getActiveTab(), revision: 5, savedRevision: 5,
    savedFile: '/PRIVATE/saved.json', currentGraphFile: '/PRIVATE/saved.json',
    nodes: resolveSerializedNodes(nodes, definitions, []), edges };
}

it.each([
  ['docs/ActorLab.json', 13, 18],
  ['examples/round2/P0.json', 11, 14],
] as const)('matches the visible modules and real edge indices of %s', (file, count, links) => {
  const raw: {nodes: {id: string; type: string}[]; edges: TabState['edges']} =
    JSON.parse(readFileSync('../../../' + file, 'utf8'));
  // Only the ports used by this fixture need a registry entry.
  const definitions = [...new Set(raw.nodes.map(n => n.type))].map(type => {
    const ids = new Set(raw.nodes.filter(n => n.type === type).map(n => n.id));
    return definition(type,
      raw.edges.filter(e => ids.has(e.target) && e.targetHandle !== '__trigger').map(e => e.targetHandle!),
      raw.edges.filter(e => ids.has(e.source) && e.sourceHandle !== 'trigger').map(e => e.sourceHandle!));
  });
  const tab = tabOf(raw.nodes, raw.edges, definitions);
  const before = JSON.stringify(tab);
  const snapshot = canvasSnapshot(tab, definitions);
  expect(snapshot).toMatchObject({revision: 5, saved_revision: 5, unsaved: false, module_roles: MODULE_ROLES});
  expect(snapshot.nodes).toHaveLength(count);
  expect(snapshot.edges).toHaveLength(links);
  expect(snapshot.edges).toEqual(raw.edges.map(({id, source, target, sourceHandle, targetHandle}) =>
    ({id, source, target, sourceHandle, targetHandle})));
  const grouped = groupArchitecture(tab.nodes, tab.edges);
  expect(snapshot.modules).toEqual(grouped.modules);
  for (const node of snapshot.nodes) {
    expect(node.module).toBe(grouped.moduleByNode[node.id]);
    expect(node.module_override).toBeNull();
  }
  expect(JSON.stringify(tab)).toBe(before);
  expect(JSON.stringify(snapshot)).not.toContain('PRIVATE');
});

it('uses live dynamic ports and includes the unsaved edit, without params or cached definitions', () => {
  const definitions = [definition('Split', ['tensor'], ['PRIVATE']), definition('RLLayer', ['x'])];
  const tab = tabOf([
    {id: 'a', type: 'Split', data: {params: {chunks: 3, secret: 'PRIVATE'}, label: 'PRIVATE'}},
    {id: 'b', type: 'RLLayer', data: {params: {kind: 'actor'}, flowrlModule: 'user:共享前端'}},
  ], [{id: 'ab', source: 'a', target: 'b', sourceHandle: 'chunk_2', targetHandle: 'x',
    label: 'PRIVATE', data: {code: 'PRIVATE'}}], definitions);
  const result = canvasSnapshot({...tab, revision: 6}, definitions);
  expect(result).toMatchObject({revision: 6, saved_revision: 5, unsaved: true});
  expect(result.nodes[0].outputs).toEqual([0, 1, 2].map(i => ({name: 'chunk_' + i, data_type: 'TENSOR'})));
  expect(result.edges[0]).toMatchObject({sourceHandle: 'chunk_2', targetHandle: 'x'});
  expect(result.nodes[1]).toMatchObject({module: 'user:共享前端', module_override: 'user:共享前端'});
  expect(JSON.stringify(result)).not.toContain('PRIVATE');
  expect(canvasSnapshot({...tab, currentGraphFile: null}, definitions).unsaved).toBe(true);
  expect(canvasSnapshot({...tab, savedRevision: undefined}, definitions).saved_revision).toBeNull();
});

it.each(['pack:PythonScript', 'pack:RLFunction', 'Unknown'])('hides both port lists and the handles of %s', type => {
  const known = definition('RLLayer', ['x'], ['out']);
  const cached = definition(type, ['PRIVATE_IN'], ['PRIVATE_OUT']);
  const tab = tabOf([
    {id:'normal', type:'RLLayer'},
    {id:'opaque', type, data:{params:{code:'PRIVATE', token:'PRIVATE'}, label:'PRIVATE'}},
  ], [
    {id:'one', source:'normal', sourceHandle:'out', target:'opaque', targetHandle:'PRIVATE_IN'},
    {id:'two', source:'opaque', sourceHandle:'PRIVATE_OUT', target:'normal', targetHandle:'x'},
    {id:'stale', source:'normal', sourceHandle:'PRIVATE', target:'opaque', targetHandle:'__trigger'},
  ], [known, cached]);
  const snapshot = canvasSnapshot(tab, type === 'Unknown' ? [known] : [known, cached]);
  expect(snapshot.nodes[1]).toMatchObject({type, inputs:[], outputs:[]});
  expect(snapshot.edges.map(e => [e.sourceHandle, e.targetHandle])).toEqual([['out', null], [null, 'x'], [null, null]]);
  expect(JSON.stringify(snapshot)).not.toContain('PRIVATE');
});

it('refuses nested editing and unsafe identifiers without echoing their contents', () => {
  const tab = tabOf([{id:'a', type:'Unknown'}], [], []);
  expect(() => canvasSnapshot({...tab, subgraphStack: [{}] as TabState['subgraphStack']}, [])).toThrow(/顶层/);
  for (const value of ['user:/PRIVATE/key', 'user:token=PRIVATE']) {
    tab.nodes[0].data.flowrlModule = value;
    expect(() => canvasSnapshot(tab, [])).toThrow(/敏感/);
  }
  delete tab.nodes[0].data.flowrlModule;
  tab.nodes[0].id = '/PRIVATE/unsafe';
  expect(() => canvasSnapshot(tab, [])).toThrow(/标识/);
});

it('shares only allowlisted finite numeric values on registered nodes', () => {
  const definitions = ['RLSum', 'RLLayer', 'Unknown', 'PythonScript', 'RLFunction'].map(k => definition(k));
  const params = { a: -0.25, b: 0, c: true, d: '0.5', width: 16, token: 987654, freeze: false };
  const tab = tabOf(definitions.map(d => ({id: d.node_name, type: d.node_name, data: { params }})), [], definitions);
  const snapshot = canvasSnapshot(tab, definitions);
  expect(snapshot.nodes[0].fields).toEqual({ a: -0.25, b: 0 });
  expect(snapshot.nodes[1].fields).toEqual({ width: 16 });
  for (const node of snapshot.nodes.slice(2)) expect(node).not.toHaveProperty('fields');
  expect(JSON.stringify(snapshot)).not.toContain('987654');
  expect(canvasSnapshot(tab, []).nodes[0]).not.toHaveProperty('fields');
  tab.nodes[0].data.params = { a: NaN, b: Infinity };
  expect(canvasSnapshot(tab, definitions).nodes[0]).not.toHaveProperty('fields');
});

it('publishes built-in dynamic script ports without code, and only extracts existing code separately', () => {
  const definitions = [
    definition('PythonScript'), definition('RLFunction', ['fn', 'a', 'b', 'PRIVATE'], ['out', 'second','PRIVATE']),
    definition('plugin:PythonScript'),
  ];
  const tab = tabOf([
    {id:'script', type:'PythonScript', data:{params:{
      input_ports:2, output_ports:8, input_types:'TENSOR,SCALAR', output_types:'ANY', code:'PRIVATE',
    }}},
    {id:'fn', type:'RLFunction', data:{params:{code:'NEVER'}}},
    {id:'plugin', type:'plugin:PythonScript',data:{params:{code:'NEVER'}}},
  ],[{id:'link',source:'script',sourceHandle:'out8',target:'fn',targetHandle:'fn'}],definitions);
  const result = canvasSnapshot(tab,definitions);
  expect(result.nodes[0].inputs).toEqual([{name:'in1',data_type:'TENSOR'},{name:'in2',data_type:'SCALAR'}]);
  expect(result.nodes[0].outputs).toHaveLength(8);
  expect(result.nodes[1].inputs.map(p => p.name)).toEqual(['fn','a','b']);
  expect(result.nodes[1].outputs.map(p => p.name)).toEqual(['out','second']);
  expect(result.edges).toEqual(tab.edges);
  expect(JSON.stringify(result)).not.toMatch(/PRIVATE|NEVER/);
  expect(scriptSources(tab,definitions)).toEqual({script:'PRIVATE'});
  expect(scriptSources(tab,[])).toEqual({});
});

it('publishes only whole, registered reward declarations and keeps a missing legacy array empty', () => {
  const defs = [definition('FlowRLReward', ['signal'], ['reward_fn'])];
  const item = {name: '净空.margin', source: 'next/lidar/clearance', weight: -0.25, index: null,
    op: 'tanh', subtract: 'state/min', offset: 0, scale: 2};
  const read = (raw: unknown, registered = true) => {
    const tab = tabOf([{id:'r', type:'FlowRLReward', data: {params: {
      reward_terms: raw, reward_context: true, formula: 'PRIVATE', base_weight: 0.5,
    }}}], [], defs);
    return canvasSnapshot(tab, registered ? defs : []).nodes[0];
  };
  for (const raw of [[item], JSON.stringify([item])]) {
    const node = read(raw);
    expect(node).toMatchObject({reward_terms: [item], fields: {base_weight: 0.5}});
    expect(JSON.stringify(node)).not.toMatch(/reward_context|PRIVATE|formula/);
  }
  expect(read(undefined).reward_terms).toEqual([]);
  expect(read([item], false)).not.toHaveProperty('reward_terms');
  for (const raw of ['[', '[{"name":"x","source":"env_reward","weight":4,"weight":1}]',
    '[{"name":"x","source":"env_reward","weight":1,"index":1.0}]',
    [item, item], [{...item, source: 'next/../../PRIVATE'}], [{...item, subtract:'info/password'}],
    [{...item, name:'ghp_12345678'}], [{...item, scale: 0}], [{...item, extra:'PRIVATE'}],
    [{...item, index: -1}], [{...item, weight: Infinity}], [{...item, op:'eval'}]]) {
    const node = read(raw);
    expect(node).not.toHaveProperty('reward_terms');
    expect(JSON.stringify(node)).not.toMatch(/PRIVATE|password|ghp_/);
  }
});
