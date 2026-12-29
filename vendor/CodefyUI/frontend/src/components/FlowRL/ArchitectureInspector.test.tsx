import { act, cleanup, render, screen, fireEvent } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { useTabStore } from '../../store/tabStore';
import { resolveSerializedNodes } from '../../utils';
import { NodeConfigPanel } from '../ConfigPanel/NodeConfigPanel';

vi.mock('./NodeSource', () => ({NodeSource: ({ nodeType }: {nodeType: string}) => <pre>{nodeType}</pre>}));
const store = useTabStore.getState;
const before = store();
afterEach(() => { cleanup(); useTabStore.setState(before); });

it('reflects live wiring, param transactions and undo on the selected node without saving a second graph', () => {
  store().addTab('weights');
  const features = resolveSerializedNodes([
    {id:'clip', type:'RLClip', data:{params:{}}},
    {id:'sum', type:'RLSum', data:{params:{a:1, b:.08, c:.01}}},
  ], [], []);
  const edges = ['a','b'].map((port, i) => ({
    id:port, source:'clip', sourceHandle:i ? 'value' : 'policy', target:'sum',targetHandle:port,
  }));
  store().loadGraphDocument({nodes:features, edges, boundFile:null});
  store().setSelectedNodeId('sum');
  const formula = () => screen.getByLabelText('执行公式').textContent!;
  render(<NodeConfigPanel/>);
  expect(formula()).toContain('0.08');
  act(() => store().updateNodeParams('sum', {b: .16}));
  expect(formula()).toContain('0.16');
  const tab = store().getActiveTab();
  act(() => {
    store().pushUndoSnapshotFor(tab.id);
    store().commitDocument(tab.id, {nodes:tab.nodes, edges:edges.slice(0,1),
      segmentGroups:tab.segmentGroups, dirtyIds:['sum']});
  });
  expect(formula()).not.toContain('0.16');
  act(() => store().undo());
  expect(formula()).toContain('0.16');
  const revision = store().getActiveTab().revision;
  fireEvent.click(screen.getByText('内部结构'));
  fireEvent.click(screen.getByText('查看源码'));
  expect(store().getActiveTab().revision).toBe(revision);
});
