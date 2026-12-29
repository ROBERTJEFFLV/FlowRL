import { fireEvent, render, screen, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { AppNode } from '../../types';
import { groupArchitecture } from './architecture';
import { ModuleOverview } from './ModuleOverview';

const node = (id: string, type: string, flowrlModule?: string): AppNode => ({
  id, data: { label: id, type, params: {}, flowrlModule }, position: { x: 0, y: 0 },
});
const nodes = [node('obs', 'RLInput'), node('join', 'RLJoin'), node('x', 'Extra', 'user:相机'),
  node('z', 'Opaque'), node('sampler', 'RLSample'), node('opt', 'RLOptimize')];
const edges = [
  { id: 'wire-0', source: 'obs', sourceHandle: 'vector', target: 'join', targetHandle: 'a' },
  { id: 'wire-1', source: 'obs', sourceHandle: 'goal', target: 'join', targetHandle: 'b' },
  { id: 'feedback', source: 'opt', sourceHandle: 'step', target: 'x', targetHandle: 'tick' },
];

it('inspects the original parallel wires and opens an endpoint without touching the tab', () => {
  const open = vi.fn(), parent = vi.fn();
  const before = JSON.stringify([nodes, edges]);
  render(<div onClick={parent}>
    <ModuleOverview nodes={nodes} graph={groupArchitecture(nodes, edges)} onOpen={open} />
  </div>);
  fireEvent.click(screen.getByRole('button', { name: '观测 → 融合，2 条连线' }));
  const panel = within(screen.getByRole('complementary'));
  expect(panel.getByText('obs.vector → join.a')).toBeInTheDocument();
  expect(panel.getByText('obs.goal → join.b')).toBeInTheDocument();
  expect(panel.getByText(/wire-0/)).toBeInTheDocument();
  expect(panel.getByText(/wire-1/)).toBeInTheDocument();
  fireEvent.click(panel.getByRole('button', { name: '融合' }));
  expect(open).toHaveBeenCalledWith('fusion');
  expect(parent).not.toHaveBeenCalled();
  expect(JSON.stringify([nodes, edges])).toBe(before);
});

it('opens dashed links and custom or opaque groups', () => {
  const open = vi.fn();
  const { container } = render(<ModuleOverview graph={groupArchitecture(nodes, edges)} nodes={nodes} onOpen={open} />);
  fireEvent.click(container.querySelector('path[stroke-dasharray]')!);
  expect(screen.getByText(/feedback/)).toBeInTheDocument();
  fireEvent.keyDown(screen.getByRole('button', { name: '关闭' }), { key: 'Escape' });
  expect(screen.queryByRole('complementary')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: '进入其他' }));
  fireEvent.click(screen.getByRole('button', { name: '进入相机' }));
  expect(open.mock.calls).toEqual([['other'], ['user:相机']]);
});
