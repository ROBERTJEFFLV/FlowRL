import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { QuickNodeSearch } from '../components/Canvas/QuickNodeSearch';
import { NodesTab } from '../components/Sidebar/NodesTab';
import { useNodeDefStore } from '../store/nodeDefStore';
import { useTabStore } from '../store/tabStore';
import { useUIStore } from '../store/uiStore';
import type { NodeDefinition } from '../types';
import { useI18n } from './index';
import cn from './nodeLocales/zh-CN';
import { formatNodeName, nodeAliases } from './nodeNames';

const original = { node_name: 'RLSum', category: 'FlowRL', description: 'Weighted sum',
  inputs: [], outputs: [], params: [] } satisfies NodeDefinition;
const pos = { x: 20, y: 22 };
beforeEach(() => {
  useI18n.setState({ locale: 'zh-CN' });
  useUIStore.setState({ beginnerMode: false, paletteHintSeen: true });
  useNodeDefStore.setState({ definitions: [original], categorized: { FlowRL: [original] },
    presets: [], loading: false, error: null });
});

it('covers all shipped node translation identifiers and preserves custom labels and providers', () => {
  const operators = 'RLAction RLCall RLClip RLContract RLCrop RLDelay RLDetach RLFunction RLGAE RLGRU RLGRUFields RLImagine RLInput RLJoin RLLSTM RLLSTMFields RLLayer RLLoop RLLoopFields RLMath RLNetwork RLOptimize RLParameters RLPendulum RLProbability RLReplay RLReturn RLSample RLSoftUpdate RLState RLSum RLTarget FlowRLAuxLoss FlowRLEnv FlowRLEnvData FlowRLPPO FlowRLReward FlowRLRun FlowRLTarget FlowRLTracking';
  for (const id of [...Object.keys(cn), ...operators.split(' ')]) {
    expect(formatNodeName(id, id, 'zh-CN'), id).toMatch(/\p{Script=Han}/u);
    expect(formatNodeName(id, '自定义 / My node', 'zh-CN')).toBe('自定义 / My node');
    expect(formatNodeName(id, id, 'zh-TW')).toBe(id);
    expect(formatNodeName(id, id, 'en')).toBe(id);
  }
  expect(nodeAliases('myplugin:RLSum')).toEqual([]);
  expect(formatNodeName('unknown', 'unknown', 'zh-CN')).toBe('unknown');
});

it('puts a matching alias ahead of descriptions before the quick-search limit; inserting keeps the real type', () => {
  const others = Array.from({ length: 22 }, (_, i) => ({ ...original, node_name: 'A' + i, description: '损失求和' }));
  useNodeDefStore.setState({ definitions: [...others, original] });
  const addNode = vi.fn();
  useTabStore.setState({ addNode });
  render(<QuickNodeSearch screenPos={pos} flowPos={pos} onClose={vi.fn()} />);
  const query = screen.getByRole('textbox');
  for (const value of ['损失求和', '加权求和', 'rlsum']) {
    fireEvent.change(query, { target: { value } });
    expect(screen.getAllByRole('button')[0]).toHaveTextContent('加权求和');
  }
  fireEvent.click(screen.getByTitle('RLSum'));
  expect(addNode).toHaveBeenCalledWith(original, pos);
});

it('keeps the original type for a palette drag from either language query', () => {
  render(<NodesTab />);
  for (const value of ['损失加权', 'RLSum']) {
    fireEvent.change(screen.getByRole('textbox'), { target: { value } });
    const transfer = { setData: vi.fn() };
    fireEvent.dragStart(screen.getByText('加权求和'), { dataTransfer: transfer });
    expect(transfer.setData).toHaveBeenCalledWith('application/codefyui-node', 'RLSum');
  }
});
