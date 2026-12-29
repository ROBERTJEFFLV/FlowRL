import { readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { groupArchitecture } from './architecture';

function node(id: string, type: string, kind?: string, flowrlModule?: string) {
  return { id, type, data: { params: kind ? { kind } : {}, flowrlModule } };
}

function wire(id: string, source: string, sourceHandle: string, target: string, targetHandle: string) {
  return { id, source, sourceHandle, target, targetHandle };
}

function freeze(value: unknown) {
  if (!value || typeof value !== 'object' || Object.isFrozen(value)) return;
  for (const item of Object.values(value)) freeze(item);
  Object.freeze(value);
}

// Every projection must preserve each real endpoint, including its original port and edge index.
function check(nodes: ReturnType<typeof node>[], edges: ReturnType<typeof wire>[]) {
  const before = JSON.stringify([nodes, edges]);
  freeze(nodes);
  freeze(edges);
  const result = groupArchitecture(nodes, edges);
  expect(JSON.stringify([nodes, edges])).toEqual(before);
  const { modules, links, moduleByNode } = result;
  expect(modules.flatMap(m => m.nodes).sort()).toEqual(nodes.map(n => n.id).sort());
  expect(new Set(modules.map(m => m.id)).size).toBe(modules.length);
  const cross = edges.map((e, i) => ({ i, from: moduleByNode[e.source], to: moduleByNode[e.target] }))
    .filter(({ from, to }) => from !== to);
  for (const m of modules) {
    for (const id of m.nodes) expect(moduleByNode[id]).toBe(m.id);
    expect([...m.incoming].sort()).toEqual(cross.filter(x => x.to === m.id).map(x => x.i).sort());
    expect([...m.outgoing].sort()).toEqual(cross.filter(x => x.from === m.id).map(x => x.i).sort());
  }
  expect(links.flatMap(l => l.edges).sort()).toEqual(cross.map(x => x.i).sort());
  expect(new Set(links.map(l => JSON.stringify([l.source, l.target]))).size).toBe(links.length);
  for (const link of links) {
    for (const i of link.edges) {
      expect(moduleByNode[edges[i].source]).toBe(link.source);
      expect(moduleByNode[edges[i].target]).toBe(link.target);
    }
  }
  return result;
}

it('reads the actual ActorLab export, with one actor shared between sampling and an unrolled call', () => {
  const { nodes, edges } = JSON.parse(readFileSync('../../../docs/ActorLab.json', 'utf8'));
  expect([nodes.length, edges.length]).toEqual([13, 18]);
  const { moduleByNode, modules, models } = check(nodes, edges);
  const id = (type: string) => nodes.find((n: { type: string }) => n.type === type).id;
  for (const [type, role] of Object.entries({
    RLInput: 'input', RLLayer: 'actor', RLSample: 'sampling', RLLoop: 'rollout',
    RLCall: 'rollout', RLMath: 'loss', RLOptimize: 'update', FlowRLRun: 'run',
  })) expect(moduleByNode[id(type)]).toBe(role);
  expect(modules.some(m => m.id === 'critic')).toBe(false);
  const actor = models.find(m => m.owner === id('RLLayer'))!;
  expect(actor.definition).toBe(id('RLLayer'));
  expect([...actor.calls].sort()).toEqual([id('RLLayer'), id('RLCall')].sort());
});

it('keeps feature sharing separate from the heads and uses ports even when labels are misleading', () => {
  const nodes = [
    node('0', 'RLInput'), node('1', 'RLLayer', 'dense'), node('2', 'RLLayer', 'linear'),
    node('3', 'RLLayer', 'linear'), node('4', 'RLSample'),
  ];
  const edges = [
    wire('a', '0', 'vector', '1', 'x'), wire('b', '1', 'out', '2', 'x'),
    wire('c', '1', 'out', '3', 'x'), wire('d', '2', 'out', '4', 'critic'),
    wire('e', '3', 'out', '4', 'actor'),
  ];
  const roles = check(nodes, edges).moduleByNode;
  expect(roles).toMatchObject({ '1': 'frontend', '2': 'critic', '3': 'actor' });
  const renamed = nodes.map(n => ({
    ...n, type: 'customNode', data: { ...n.data, type: n.type, label: n.id === '2' ? 'Actor' : '价值' },
  }));
  expect(check(renamed, [...edges].reverse()).moduleByNode).toEqual(roles);
});

it('distinguishes model definition, shared network aliases, call sites and separate target weights', () => {
  const nodes = [
    node('def', 'SequentialModel'), node('net', 'RLNetwork'), node('alias', 'RLNetwork'),
    node('a', 'RLCall'), node('b', 'RLCall'), node('copy', 'RLTarget'), node('c', 'RLCall'),
  ];
  const edges = [
    wire('1', 'def', 'model', 'net', 'network'), wire('2', 'def', 'model', 'alias', 'network'),
    wire('3', 'net', 'model', 'a', 'model'), wire('4', 'alias', 'model', 'b', 'model'),
    wire('5', 'net', 'model', 'copy', 'model'), wire('6', 'copy', 'model', 'c', 'model'),
  ];
  const { models } = check(nodes, edges);
  expect(models).toHaveLength(2);
  const online = models.find(m => !m.targetOf)!;
  expect(online.definition).toBe('def');
  expect(new Set([online.owner, ...online.aliases])).toEqual(new Set(['net', 'alias']));
  expect([...online.calls].sort()).toEqual(['a', 'b']);
  expect(models.find(m => m.owner === 'copy')).toMatchObject({ targetOf: online.owner, calls: ['c'] });
});

it('aggregates parallel connections without losing edge IDs, direction or handles', () => {
  const edges = [wire('one', 'obs', 'vector', 'join', 'a'), wire('two', 'obs', 'goal', 'join', 'b')];
  const { links } = check([node('obs', 'RLInput'), node('join', 'RLJoin')], edges);
  expect(links).toHaveLength(1);
  expect(links[0]).toMatchObject({ source: 'input', target: 'fusion' });
  expect(links[0].edges.map(i => edges[i])).toEqual(edges);
});

it('handles feedback, retains opaque nodes, merges explicit groups and honors role overrides', () => {
  const nodes = [
    node('x', 'RLMath', undefined, 'user:反馈'), node('y', 'RLDelay'),
    node('z', 'UnknownExtension', undefined, 'user:反馈'), node('a', 'RLLayer', 'actor', 'critic'),
    node('opaque', 'UnknownExtension'),
  ];
  const edges = [wire('1', 'x', 'out', 'y', 'x'), wire('2', 'y', 'y', 'x', 'a')];
  const { moduleByNode } = check(nodes, edges);
  expect(moduleByNode).toMatchObject({ x: 'user:反馈', z: 'user:反馈', a: 'critic', opaque: 'other' });
  expect(check([], []).modules).toEqual([]);
});

it('keeps the optional environment snapshot node on the input branch', () => {
  const graph = check(
    [node('env','FlowRLEnv'),node('data','FlowRLEnvData'),node('run','FlowRLRun')],
    [wire('first','env','env','data','env'),wire('second','data','env','run','env')],
  );
  expect(graph.moduleByNode.data).toBe('input');
});
