import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { AppNode } from '../../types';
import { groupArchitecture } from './architecture';
import { ModuleConnections } from './ModuleConnections';

function setup() {
  const nodes: AppNode[] = ['source', 'sink', 'other'].map(id => ({
    id, type: 'baseNode', position: { x: 0, y: 0 },
    data: {
      label: '同名', type: 'PythonScript',
      params: { output_ports: 2, input_ports: 3 },
      definition: { node_name: 'PythonScript', inputs: [], outputs: [], category: 'test', description: '', params: [] },
      flowrlModule: id === 'source' ? 'user:特征' : 'actor',
    },
  }));
  const edges = ['a', 'b'].map((id, i) => ({
    id, source: 'other', target: 'sink', sourceHandle: 'out1', targetHandle: 'in' + (i + 2),
  }));
  const props = {
    nodes, edges, graph: groupArchitecture(nodes, edges), readOnly: false,
    moduleId: 'actor', onConnect: vi.fn(), onAssign: vi.fn(), onRemove: vi.fn(), isValid: vi.fn(() => true),
  };
  const view = render(<ModuleConnections {...props} />);
  click('接线与分组');
  return { ...view, props };
}

const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const select = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });

function connect() {
  select('来源节点', 'source');
  select('输出端口', 'out2');
  select('目标节点', 'sink');
  select('输入端口', 'in3');
}

it('uses actual dynamic handles and sends precisely one connection request to the confirmation path', () => {
  const { props } = setup();
  connect();
  expect(screen.getByText(/已占用.*other.out1.*sink.in3/)).toBeTruthy();
  click('连接');
  expect(props.onConnect.mock.calls).toEqual([[
    { source: 'source', target: 'sink', sourceHandle: 'out2', targetHandle: 'in3' },
  ]]);
  expect(props.onRemove).not.toHaveBeenCalled();
  expect(screen.queryByRole('dialog')).toBeNull();
});

it('rejects invalid or stale ports and only removes the explicitly chosen parallel edge', () => {
  const { props, rerender } = setup();
  props.isValid.mockReturnValue(false);
  connect();
  click('连接');
  expect(props.onConnect).not.toHaveBeenCalled();
  props.isValid.mockReturnValue(true);
  const nodes = props.nodes.map(n => ({ ...n, data: { ...n.data, params: { output_ports: 1 } } }));
  rerender(<ModuleConnections {...props} nodes={nodes} />);
  click('连接');
  expect(props.onConnect).not.toHaveBeenCalled();
  click('删除选中连线');
  expect(props.onRemove).not.toHaveBeenCalled();
  select('已有连线', 'b');
  click('删除选中连线');
  expect(props.onRemove.mock.calls).toEqual([['b']]);
});

it('keeps explicit names distinct from inference, rejects invalid names and honors locking while open', () => {
  const { props, rerender } = setup();
  select('分组节点', 'source');
  expect((screen.getByLabelText('自定义名称') as HTMLInputElement).value).toBe('特征');
  select('模块归属', 'auto');
  click('应用分组');
  click('接线与分组');
  select('分组节点', 'sink');
  select('模块归属', 'user');
  for (const bad of ['', ' 有空格', '长'.repeat(49)]) {
    select('自定义名称', bad);
    click('应用分组');
  }
  select('自定义名称', '特征');
  click('应用分组');
  expect(props.onAssign.mock.calls).toEqual([['source', 'auto'], ['sink', 'user:特征']]);
  click('接线与分组');
  rerender(<ModuleConnections {...props} readOnly />);
  click('接线与分组');
  expect(screen.queryByRole('dialog')).toBeNull();
});
