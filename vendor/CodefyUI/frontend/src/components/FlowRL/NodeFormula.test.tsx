import { render, waitFor } from '@testing-library/react';
import { expect, it } from 'vitest';
import type { AppNode } from '../../types';
import { useTabStore } from '../../store/tabStore';
import { NodeFormula, nodeFormula, registerNodeFormula, type FormulaContext } from './NodeFormula';

const node = (id: string, type: string, params: Record<string, unknown> = {}): AppNode => ({
  id, position: { x: 0, y: 0 }, data: { label: id, type, params },
});
function fixture(type: string, ports: string[], params: Record<string, unknown> = {}): FormulaContext {
  const current = node('selected', type, params);
  const inputs = ports.map(k => node(k, ['target', 'second'].includes(k) ? 'RLTarget' : type === 'RLSum' ? 'RLClip' : 'RLInput'));
  return { node: current, nodes: [current, ...inputs], edges: ports.map(k => ({
    id: 'e-' + k, source: k, sourceHandle: ({ a: 'policy', b: 'value', c: 'entropy', target: 'model', second: 'model' } as Record<string, string>)[k] ?? k,
    target: current.id, targetHandle: k,
  })) };
}

it('updates a real input coefficient, removes its disconnected term and restores it from the original graph', async () => {
  const { nodes, edges } = fixture('RLSum', ['a', 'b', 'c'], { b: 0.08 });
  const store = useTabStore.getState;
  store().addTab('formula');
  store().loadGraphDocument({ nodes, edges, boundFile: null });
  function current() {
    const tab = store().getActiveTab();
    return <NodeFormula node={tab.nodes[0]} nodes={tab.nodes} edges={tab.edges} />;
  }
  const { container, rerender, getByLabelText } = render(current());
  await waitFor(() => expect(container.querySelector('.katex')).toBeTruthy());
  const source = () => getByLabelText('执行公式').querySelector('annotation')!.textContent;
  expect(source()).toContain('0.08');
  store().updateNodeParams('selected', { b: 0.16 });
  rerender(current());
  expect(source()).toContain('0.16');
  store().onEdgesChange([{ type: 'remove', id: 'e-b' }]);
  rerender(current());
  expect(source()).not.toMatch(/value|0\.16/);
  store().undo();
  rerender(current());
  expect(source()).toContain('0.16');
  store().undo();
  rerender(current());
  expect(source()).toContain('0.08');
});

it('preserves negative and zero coefficients without interpreting user strings as TeX', () => {
  const context = fixture('RLSum', ['a', 'b', 'd'], { a: -2, b: 0, d: 1e-7 });
  context.nodes[3].data.label = '$injected$';
  context.nodes[3].data.type = 'PythonScript';
  const line = nodeFormula(context)!.lines[0];
  expect(line).toContain('L=-2');
  expect(line).toContain('+0\\,L_{\\rm value}');
  expect(line).toContain('10^{-7}\\,x_{d}');
  expect(line).not.toContain('injected');
  context.node.data.bypassed = true;
  expect(nodeFormula(context)!.lines).toHaveLength(0);
  expect(nodeFormula(fixture('PythonScript', []))).toBeNull();
});

it('distinguishes terminal bootstrapping from trace ends and respects connected ports', () => {
  const gae = nodeFormula(fixture('RLGAE', ['batch'], { lam: 0.6, gamma: 0.9 }))!;
  expect(gae.lines.join(' ')).toMatch(/0\.9.+0\.6.+terminated.+D_t/);
  expect(gae.note).toContain('done');
  const td = nodeFormula(fixture('RLReturn', ['reward', 'next', 'terminated']))!;
  expect(td.lines[0]).toContain('stopgrad');
  expect(td.lines[0]).not.toContain('done');
  expect(nodeFormula(fixture('RLReturn', ['reward', 'next', 'done']))!.lines).toEqual([]);
  const soft = nodeFormula(fixture('RLSoftUpdate', ['previous', 'target'], { tau: 0 }))!;
  expect(soft.lines.join('')).not.toContain('second');
  expect(soft.note).toContain('保持不变');
});

it('renders all built-in expressions with the lazy KaTeX implementation', async () => {
  const examples = [
    fixture('RLSum', ['a', 'b']), fixture('RLGAE', ['batch']),
    fixture('RLClip', ['batch'], { clip: 0.13 }),
    fixture('RLReturn', ['reward', 'next', 'terminated']),
    fixture('RLDetach', ['x'], { mode: 'scale', factor: -0.2 }),
    fixture('RLSoftUpdate', ['previous', 'target', 'second']),
  ];
  const { container } = render(<>{examples.map(c => <NodeFormula key={c.node.data.type} {...c} />)}</>);
  const count = examples.reduce((n, c) => n + nodeFormula(c)!.lines.length, 0);
  await waitFor(() => expect(container.querySelectorAll('.katex')).toHaveLength(count));
  expect(container.textContent).toContain('0.13');
  expect(container.textContent).toContain('-0.2');
});

it('keeps malformed extension math readable, then unregisters the trusted provider', async () => {
  const context = fixture('ControlledExtension', []);
  const dispose = registerNodeFormula(context.node.data.type, () => ({ lines: ['\\invalidMacro'] }));
  try {
    const { container, rerender } = render(<NodeFormula {...context} />);
    await waitFor(() => expect(container.textContent).toContain('ParseError'));
    expect(container.textContent).toContain('invalidMacro');
    dispose();
    rerender(<NodeFormula {...context} />);
    expect(container).toBeEmptyDOMElement();
  } finally { dispose(); }
});
