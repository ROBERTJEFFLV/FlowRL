import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { AppNode, NodeDefinition } from '../types';
import { useTabStore } from '../store/tabStore';
import { NodeParamList } from '../components/shared/NodeParamList';
import { DocsTab } from '../components/NodeDetailModal/DocsTab';
import { useI18n } from './index';
import { optionLabel, parameterHelp, parameterLabel } from './parameterLabels';

const originalLocale = useI18n.getState().locale;
const definition: NodeDefinition = {
  node_name: 'RLLayer', description: 'A layer', category: 'FlowRL', inputs: [],
  outputs: [{ name: 'model', data_type: 'MODEL', description: '', optional: false }],
  params: [{ name: 'kind', description: 'Layer type', param_type: 'select', default: 'dense',
    options: ['dense', 'actor', 'critic'], min_value: null, max_value: null }],
};

beforeEach(() => { useI18n.setState({ locale: 'zh-CN' }); });
afterEach(() => {
  cleanup();
  useI18n.setState({ locale: originalLocale });
  vi.restoreAllMocks();
});

it('shows bilingual options, commits the executable key and value, and switches back immediately', async () => {
  const change = vi.spyOn(useTabStore.getState(), 'updateNodeParams').mockImplementation(() => {});
  const params = Object.freeze({ kind: 'dense' });
  render(<NodeParamList definition={definition} nodeId="actor-id" params={params} />);
  const control = await screen.findByRole('combobox', { name: '网络层类型（kind）' });
  expect(screen.getByRole('option', { name: '策略输出层（actor）' })).toHaveProperty('value', 'actor');
  fireEvent.change(control, { target: { value: 'actor' } });
  expect(change.mock.calls).toEqual([['actor-id', { kind: 'actor' }]]);
  for (const locale of ['en', 'zh-TW'] as const) {
    act(() => { useI18n.setState({ locale }); });
    expect(screen.getByRole('option', { name: 'actor' })).toBeTruthy();
  }
});

it('documents the same options without translating a port or changing a stored definition', async () => {
  vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline'));
  const node: AppNode = { id: 'a', position: { x: 0, y: 0 },
    data: { type: 'RLLayer', label: '飞行器', params: {}, definition } };
  render(<DocsTab node={node} />);
  expect(await screen.findByText('网络层类型（kind）')).toBeTruthy();
  expect(screen.getByText(/价值输出层（critic）/)).toBeTruthy();
  expect(screen.getByText('model')).toBeTruthy();
  expect(definition.params[0].options).toEqual(['dense', 'actor', 'critic']);
});

it('separates clipping semantics, keeps formula symbols and ignores user-defined options', () => {
  expect(parameterLabel('RLOptimize', 'clip')).toContain('梯度范数');
  expect(parameterLabel('RLClip', 'clip')).toContain('PPO');
  expect(parameterHelp('RLSum', 'b', '')).toContain('端口 b');
  expect(optionLabel('MyPlugin', 'mode', 'train')).toBe('train');
  expect(parameterLabel('RLLayer', '__proto__')).toBe('__proto__');
});

it('keeps user tab titles, including English and Traditional Chinese, verbatim', () => {
  const store = useTabStore.getState();
  const titles = ['Tab 1', '分頁 2', '我的策略'];
  const ids = titles.map(title => store.createTab({ title }));
  const id = store.createTab();
  try {
    expect(store.getTab(id)?.name).toMatch(/^标签页 \d+$/);
    expect(ids.map(id => store.getTab(id)?.name)).toEqual(titles);
  } finally {
    for (const tab of [id, ...ids]) store.removeTab(tab);
  }
});

it('localizes each signal declaration while preserving machine-readable identifiers', () => {
  for (const key of ['shape','quantity','unit','frame','gradient','provides','requires']) {
    expect(parameterLabel('RLContract',key)).toContain('（' + key + '）');
  }
  expect(optionLabel('RLContract','gradient','required')).toBe('要求可微（required）');
  expect(optionLabel('RLContract','gradient','detached')).toBe('梯度已切断（detached）');
});

it('describes the per-reward permission without changing its saved key', () => {
  expect(parameterLabel('FlowRLReward', 'reward_context'))
    .toBe('允许公式脚本读取扩展环境字段（reward_context）');
});
