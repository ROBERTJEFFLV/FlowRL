import { expect, it } from 'vitest';
import type { AppNode } from '../types';
import { architectureSvg, codeSvg } from './exportArchitecture';
import { graphToSvg } from './exportDiagram';

const moduleNode = (id: string, module: string): AppNode => ({
  id, data: { type: 'RLLayer', label: id, params: { token: 'secret' }, flowrlModule: module },
  position: { x: 0, y: 0 },
});
const nodes = [
  moduleNode('sensor', 'input'), moduleNode('head', 'actor'), moduleNode('scale', 'actor'),
  moduleNode('critic-node', 'critic'), moduleNode('sample', 'sampling'),
  moduleNode('side', 'user:<Other & group>'),
];
const edges = [
  ['sensor', 'head'], ['sensor', 'scale'], ['head', 'scale'], ['scale', 'sample'], ['sensor', 'critic-node'],
].map(([source, target], i) => ({
  id: String(i), source, target, sourceHandle: 'out', targetHandle: 'x',
}));
function read(svg: string) {
  const doc = new DOMParser().parseFromString(svg, 'image/svg+xml');
  expect(doc.querySelector('parsererror')).toBeNull();
  expect(svg).not.toContain('secret');
  return doc;
}

it('exports a titled network overview at module granularity with parallel wires aggregated', () => {
  const doc = read(architectureSvg(nodes, edges));
  expect(doc.querySelector('title')?.textContent).toContain('网络架构总览');
  expect(doc.querySelectorAll('path[marker-end]')).toHaveLength(3);
  expect(doc.documentElement.textContent).toContain('Actor 策略');
  expect(doc.documentElement.textContent).toContain('<Other & group>');
  expect(doc.documentElement.textContent).not.toContain('critic-node');
});

it('renders only the module and the endpoints of all its boundary wires, leaving the native graph intact', () => {
  const before = JSON.stringify({ nodes, edges });
  const positions = new Map([['scale', { x: 1200, y: 4 }]]);
  const doc = read(architectureSvg(nodes, edges, 'actor', false, positions));
  expect(doc.querySelector('title')?.textContent).toContain('Actor 策略');
  expect(doc.documentElement.textContent).toContain('观测 / sensor.out  →  Actor 策略 / head.x');
  expect(doc.documentElement.textContent).toContain('观测 / sensor.out  →  Actor 策略 / scale.x');
  expect(doc.documentElement.textContent).toContain('Actor 策略 / scale.out  →  采样 / sample.x');
  expect(doc.documentElement.textContent).not.toContain('critic-node');
  expect(doc.querySelectorAll('path[marker-end]')).toHaveLength(1);
  expect(Number(doc.documentElement.getAttribute('width'))).toBeGreaterThan(1200);
  expect(JSON.stringify({ nodes, edges })).toBe(before);
});

it('keeps native all-node and nested exports identical to the original standalone diagram', () => {
  const native = graphToSvg(nodes, edges);
  expect(architectureSvg(nodes, edges, 'all')).toBe(native);
  expect(architectureSvg(nodes, edges, 'actor', true)).toBe(native);
});

it('exports a specific real section only, preserving indentation, line numbers and XML-sensitive text', () => {
  const svg = codeSvg('RLMath', {
    title: 'Frame.compute', path: 'flowrl/canvas.py', line: 81,
    code: 'if x < 3:\n    return "<script>&"',
  });
  const doc = read(svg);
  expect(doc.querySelector('title')?.textContent).toContain('代码块 · RLMath · Frame.compute');
  expect(doc.documentElement.textContent).toContain('flowrl/canvas.py:81');
  expect(doc.documentElement.textContent).toContain('82    return "<script>&"');
  expect(doc.querySelector('script')).toBeNull();
});
