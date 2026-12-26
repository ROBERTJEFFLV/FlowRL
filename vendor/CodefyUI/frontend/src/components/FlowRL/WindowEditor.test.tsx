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
