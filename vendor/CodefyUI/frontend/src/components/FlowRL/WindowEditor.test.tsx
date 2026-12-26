import { expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { WindowEditor } from './WindowEditor';
import { post, release } from './ControlBar';

vi.mock('./ControlBar', () => ({
  post: vi.fn(),
  release: vi.fn(),
  useControl: (select: (s: { target: string }) => string) => select({ target: 'old' }),
}));

it('keeps mapping and crop when unbinding a stale external window', async () => {
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  HTMLDialogElement.prototype.close = function () {
    this.open = false;
  };
  vi.mocked(post)
    .mockResolvedValueOnce({
      defaults: {},
      windows: { old: 'Demo' },
      problem: '',
      hardware: {},
      versions: {},
    })
    .mockRejectedValue(new Error('gone'));
  const value = {
    target: 'old',
    crop: [5, 6, 40, 29],
    width: 84,
    height: 84,
    gray: true,
    divisor: 255,
    actions: { idle: '', up: 'Up' },
  };
  const commit = vi.fn();
  render(<WindowEditor value={JSON.stringify(value)} commit={commit} />);
  fireEvent.click(screen.getByText(/Window Capture/));
  fireEvent.change(await screen.findByLabelText('目标窗口'), { target: { value: '' } });
  expect(release).toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: '保留设置并解绑' }));
  expect(JSON.parse(commit.mock.calls[0][0])).toEqual({ ...value, target: '' });
});

it('validates the end range before applying, even without a bound window', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
  vi.mocked(post).mockResolvedValueOnce({
    defaults: { target: '', end_region: [0, 0, 4, 4], end_threshold: 0.6, end_max_delta: 0.5,
      width: 84, height: 84, gray: true, divisor: 255 },
    windows: {}, hardware: {}, versions: {}, problem: '',
  });
  const commit = vi.fn();
  render(<WindowEditor value="" commit={commit} />);
  fireEvent.click(screen.getByText(/Window Capture/));
  expect((await screen.findByRole('alert')).textContent).toContain('结束阈值不能高于');
  const apply = screen.getByRole('button', { name: '应用到节点' }) as HTMLButtonElement;
  expect(apply.disabled).toBe(true);
  fireEvent.click(screen.getByText('结束区域'));
  expect(screen.getByText(/停止本次采集并释放按键/)).toBeTruthy();
  const setMax = (value: string) => fireEvent.change(screen.getByLabelText('画面变化上限'), {target: {value}});
  setMax('0.6');
  expect(apply.disabled).toBe(false);
  setMax('0.3');
  fireEvent.click(screen.getByText('停用'));
  expect(apply.disabled).toBe(false);
  for (const value of ['0', '1.1']) {
    setMax(value);
    expect(apply.disabled).toBe(true);
    fireEvent.click(apply);
    expect(commit).not.toHaveBeenCalled();
  }
  setMax('1');
  fireEvent.click(apply);
  expect(JSON.parse(commit.mock.calls[0][0])).toMatchObject({end_region: null, end_max_delta: 1});
});
