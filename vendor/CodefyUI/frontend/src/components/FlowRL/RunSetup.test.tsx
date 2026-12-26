import type { ComponentProps } from 'react';
import { expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MemorySetup, RunSetup } from './RunSetup';

function project() {
  return {
    nodes: [
      {id: 'run', data: {type: 'FlowRLRun', params: {mode: 'train', fixed_batch: 'batch.pt', compare_policy: true}}},
      {id: 'delay', data: {type: 'RLDelay', label: '上一帧', params: {hidden: 8, initial: 0, bptt: 2}}},
      {id: 'lstm', data: {type: 'RLLSTM', label: '编码器', params: {sequence: 16}}},
    ],
    edges: [
      {source: 'delay', target: 'lstm', targetHandle: 'x'},
      {source: 'lstm', target: 'run', targetHandle: 'plan'},
    ],
  } as unknown as ComponentProps<typeof MemorySetup>['scene'];
}

it('flags a wired checkpoint even if the checkpoint parameter is empty', () => {
  const scene = project();
  const linked = {...scene, edges: [...scene.edges, {id: 'load', source: 'train', target: 'run', targetHandle: 'load_from'}]};
  const {rerender} = render(<RunSetup scene={linked} id="run" />);
  expect(screen.getByRole('alert').textContent).toContain('先断开 load_from');
  const option = screen.getByRole('button', {name: '只读对比'}) as HTMLButtonElement;
  expect(option.disabled).toBe(true);
  rerender(<RunSetup scene={scene} id="run" />);
  expect(screen.queryByRole('alert')).toBeNull();
  expect(option.disabled).toBe(false);
  expect(screen.getByText(/上一帧 · 单步延迟 h · BPTT 2/)).toBeTruthy();
  expect(screen.getByText(/编码器 · LSTM 状态 h、c · BPTT 整段 · 子序列 16/)).toBeTruthy();
});

it('explains the previous and current states of a parameter-free delay', () => {
  render(<MemorySetup scene={project()} id="delay" />);
  expect(screen.getByText(/初态 h = 0 · y 读取上一步状态/)).toBeTruthy();
  expect(screen.queryByText(/独立权重/)).toBeNull();
});
