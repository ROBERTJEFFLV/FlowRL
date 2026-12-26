import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { RunResults } from './RunResults';
import { fetchOutput } from '../../api/executionOutputs';

vi.mock('../../store/tabStore', () => ({
  useTabStore: (select: (state: unknown) => unknown) =>
    select({
      tabs: [{
        id: 'a', lastRunId: 'run',
        nodes: [{ id: 'bad', data: { executionStatus: 'error', error: 'FlowRL 要求 cuda:0，画布实际选择 cpu' } }],
      }],
      activeTabId: 'a',
    }),
}));
vi.mock('../../api/executionOutputs', () => ({
  fetchOutput: vi.fn(async (_run: string, _id: string, port: string) => ({
    type: 'string',
    value: JSON.stringify(
      port === 'summary'
        ? {
            mode: 'eval',
            hardware: { device: 'cpu' },
            run_dir: 'demo',
            bindings: { image: { key: 'pixels' } },
          }
        : { reward: 0 },
    ),
  })),
}));
vi.mock('../InspectorPanel/portCaptures', () => ({
  usePortMedia: () => ({
    'b::camera': { kind: 'image', image: { data: 'ZmFrZQ==' } },
    'a::camera': { kind: 'image', image: { data: 'cGl4ZWxz' } },
  }),
}));

it('shows the selected node’s recorded policy input next to its device without recapturing', async () => {
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
  fireEvent.click(await screen.findByText('设备与输入'));
  expect(screen.getByAltText('模型输入首帧').getAttribute('src')).toBe('data:image/png;base64,cGl4ZWxz');
});

it('shows the node failure without requesting missing outputs', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  vi.mocked(fetchOutput).mockClear();
  render(<RunResults id="bad" />);
  fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('FlowRL 要求 cuda:0，画布实际选择 cpu');
  expect(fetchOutput).not.toHaveBeenCalled();
});
