import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { AppNode } from '../../types';
import { NodeInternals } from './NodeInternals';

const actions = vi.hoisted(() => ({ openLayersModal: vi.fn(), openNodeDetail: vi.fn() }));
vi.mock('../../store/tabStore', () => ({ useTabStore: (fn: (s: typeof actions) => unknown) => fn(actions) }));

function make(id: string, type: string, params = {}): AppNode {
  return { id, type: 'baseNode', position: { x: 0, y: 0 }, data: {
    type, label: '相同', params,
    definition: { node_name: type, inputs: [], outputs: [], category: 'test', description: '', params: [] },
  } };
}
const model = (source: string, target: string) =>
  ({ id: target, source, target, sourceHandle: 'model', targetHandle: 'model' });

it('reads exact v2 ports through shared calls and opens only the real layer editor', () => {
  const layers = JSON.stringify({ version: 2, nodes: [
    { id: 'X', type: 'Input' }, { id: 'F', type: 'Linear', params: { out_features: 40 } },
  ], edges: [{ id: 'e', source: 'X', sourceHandle: 'x0', target: 'F', targetHandle: 'in' }] });
  const nodes = [make('seq', 'SequentialModel', { layers }), make('net', 'RLNetwork'),
    make('a', 'RLCall'), make('b', 'RLCall')];
  const props = { node: nodes[2], nodes, onSource: vi.fn(), edges: [
    { id: 'def', source: 'seq', target: 'net', targetHandle: 'network' }, model('net', 'a'), model('net', 'b'),
  ] };
  const view = render(<NodeInternals {...props} readOnly />);
  expect(screen.getByText('调用点 · a、b')).toBeTruthy();
  expect(screen.getByText('F · Linear')).toBeTruthy();
  expect(screen.getByText('{"out_features":40}')).toBeTruthy();
  expect(screen.getByText('X.x0 → F.in')).toBeTruthy();
  fireEvent.click(screen.getByText('打开层编辑器'));
  expect(actions.openLayersModal).not.toHaveBeenCalled();
  view.rerender(<NodeInternals {...props} readOnly={false} />);
  fireEvent.click(screen.getByText('打开层编辑器'));
  expect(actions.openLayersModal.mock.calls).toEqual([['seq']]);
});

it('follows target copy, updates width, and preserves fixed head semantics', () => {
  const nodes = [make('base', 'RLLayer', { kind: 'dense', width: 32 }), make('copy', 'RLTarget'), make('c', 'RLCall')];
  const props = { nodes, node: nodes[2], readOnly: false, onSource: vi.fn(),
    edges: [model('base', 'copy'), model('copy', 'c')] };
  const view = render(<NodeInternals {...props} />);
  expect(screen.getByText(/独立副本，来源 base/)).toBeTruthy();
  fireEvent.click(screen.getByText('Linear(…, 32) → Tanh'));
  expect(props.onSource).toHaveBeenCalledWith('CanvasLearner.model');
  fireEvent.click(screen.getByText(/编辑定义参数/));
  expect(actions.openNodeDetail).toHaveBeenCalledWith('base');
  view.rerender(<NodeInternals {...props} nodes={[make('base', 'RLLayer', { kind: 'critic', width: 32 }), ...nodes.slice(1)]} />);
  expect(screen.getByText('Linear(…, 1)')).toBeTruthy();
});

it('renders the local script literally and never infers layers from it or invalid JSON', () => {
  const code = '<b>Linear</b>';
  const node = make('script', 'PythonScript', { code });
  const props = { node, nodes: [node], edges: [], readOnly: true, onSource: vi.fn() };
  const view = render(<NodeInternals {...props} />);
  expect(screen.getByText(code).tagName).toBe('PRE');
  expect(screen.queryByRole('button')).toBeNull();
  const invalid = make('bad', 'SequentialModel', { layers: '{"version":2,"nodes":[null],"edges":[]}' });
  view.rerender(<NodeInternals {...props} node={invalid} nodes={[invalid]} />);
  expect(screen.getByText(/无法读取 v2/)).toBeTruthy();
  expect(screen.queryByText(code)).toBeNull();
});
