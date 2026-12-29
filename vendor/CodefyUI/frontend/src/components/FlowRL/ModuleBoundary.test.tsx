import { fireEvent, render, screen, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { AppNode } from '../../types';
import { groupArchitecture } from './architecture';
import { ModuleBoundary } from './ModuleBoundary';
import { moduleColor } from './ModuleOverview';

const nodes: AppNode[] = [
  ['input', 'RLInput', '传感器'], ['join', 'RLJoin', '合并'],
  ['head', 'RLLayer', '输出头'], ['sample', 'RLSample', '采样器'],
].map(([id, type, label]) => ({
  id, position: { x: 0, y: 0 }, data: { type, label, params: {} },
}));
const edges = [
  { id: 'a', source: 'input', sourceHandle: 'vector', target: 'join', targetHandle: 'a' },
  { id: 'b', source: 'input', sourceHandle: 'goal', target: 'join', targetHandle: 'b' },
  { id: 'c', source: 'join', sourceHandle: 'out', target: 'head', targetHandle: 'x' },
  { id: 'd', source: 'head', sourceHandle: 'out', target: 'sample', targetHandle: 'actor' },
];
const graph = groupArchitecture(nodes, edges);

it('renders both actual ports per wire, including parallel edges, and jumps to the external endpoint', () => {
  const before = JSON.stringify({ graph, nodes, edges });
  const onJump = vi.fn();
  const { container } = render(<ModuleBoundary {...{ graph, nodes, onJump }} moduleId="fusion" />);
  const left = within(screen.getByRole('complementary', { name: '外部来源' }));
  const right = within(screen.getByRole('complementary', { name: '下游去向' }));
  const vector = left.getByRole('button', { name: /传感器.vector → 合并.a/ });
  const goal = left.getByRole('button', { name: /传感器.goal → 合并.b/ });
  const actor = right.getByRole('button', { name: /合并.out → 输出头.x/ });
  expect([vector, goal, actor].map(b => b.dataset.edgeId)).toEqual(['a', 'b', 'c']);
  expect(vector.style.getPropertyValue('--peer')).toBe(moduleColor('input'));
  expect(actor.style.getPropertyValue('--peer')).toBe(moduleColor('actor'));
  fireEvent.click(goal);
  fireEvent.click(actor);
  expect(onJump.mock.calls).toEqual([['input', 'input'], ['actor', 'head']]);
  expect(container.querySelector('.react-flow__node, .react-flow__handle')).toBeNull();
  expect(JSON.stringify({ graph, nodes, edges })).toBe(before);
});

it('collapses sides independently and drops stale cards when the module changes', () => {
  const onJump = vi.fn();
  const props = { graph, nodes, onJump };
  const { rerender } = render(<ModuleBoundary {...props} moduleId="fusion" />);
  const toggle = screen.getByRole('button', { name: /外部来源/ });
  fireEvent.click(toggle);
  expect(toggle.getAttribute('aria-expanded')).toBe('false');
  expect(screen.queryByText('传感器.vector')).toBeNull();
  expect(screen.getByText('合并.out')).toBeTruthy();
  rerender(<ModuleBoundary {...props} moduleId="input" />);
  expect(screen.queryByRole('complementary', { name: '外部来源' })).toBeNull();
  expect(screen.queryByText('合并.out')).toBeNull();
  rerender(<ModuleBoundary {...props} moduleId="missing" />);
  expect(screen.queryByRole('complementary')).toBeNull();
  expect(onJump).not.toHaveBeenCalled();
});

it('can jump to two distinct nodes with identical labels without treating them as one endpoint', () => {
  const duplicate = { ...nodes[0], id: 'another' };
  const twinNodes = [...nodes, duplicate];
  const twinEdges = edges.map(e => e.id === 'b' ? { ...e, source: duplicate.id } : e);
  const onJump = vi.fn();
  render(<ModuleBoundary graph={groupArchitecture(twinNodes, twinEdges)}
    nodes={twinNodes} moduleId="fusion" onJump={onJump} />);
  fireEvent.click(screen.getByRole('button', { name: /传感器 · another.goal/ }));
  expect(onJump.mock.calls).toEqual([['input', 'another']]);
});
