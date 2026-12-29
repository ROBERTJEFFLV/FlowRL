import { act, fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { apiFetch } from '../../api/_auth';
import { NodeSource } from './NodeSource';

vi.mock('../../api/_auth', () => ({ apiFetch: vi.fn() }));
const fetchSource = vi.mocked(apiFetch);

beforeEach(() => { fetchSource.mockReset(); });

function response(type: string) {
  return Response.json({ node_type: type, sections: [
    { title: 'execute', path: 'codefy/node.py', line: 14, code: 'return ' + type },
    { title: 'Frame.compute', path: 'flowrl/canvas.py', line: 72, code: 'return x < 1' },
  ] });
}

it('aborts old requests and ignores late replies even if transport ignores cancellation', async () => {
  let release!: (value: Response) => void;
  fetchSource.mockReturnValueOnce(new Promise<Response>(resolve => { release = resolve; }))
    .mockResolvedValueOnce(response('RLMath'));
  const { rerender } = render(<NodeSource nodeType="RLLayer" variant="actor" />);
  const first = fetchSource.mock.calls[0];
  expect(first[0]).toEqual('/api/flowrl/architecture/source');
  expect(JSON.parse(String(first[1]?.body))).toEqual({ node_type: 'RLLayer', variant: 'actor' });
  rerender(<NodeSource nodeType="RLMath" />);
  expect(first[1]?.signal?.aborted).toBe(true);
  await screen.findByText('return RLMath');
  await act(async () => { release(response('RLLayer')); });
  expect(screen.queryByText('return RLLayer')).toBeNull();
  expect(screen.getByText('return RLMath')).toBeTruthy();
});

it('recovers after a network failure and navigates actual sections without refetching', async () => {
  fetchSource.mockRejectedValueOnce(new TypeError('offline')).mockResolvedValueOnce(response('RLCall'));
  render(<NodeSource nodeType="RLCall" section="compute" />);
  await screen.findByText(/网络中断/);
  fireEvent.click(screen.getByRole('button', { name: '重试' }));
  await screen.findByText('return x < 1');
  expect(screen.getByText('flowrl/canvas.py:72')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: '展开源码' }));
  expect(screen.getByRole('dialog', { name: '完整源码' })).toBeTruthy();
  fireEvent.change(screen.getByLabelText('代码区段'), { target: { value: '0' } });
  fireEvent.click(screen.getByRole('button', { name: '收起源码' }));
  expect(screen.getByText('return RLCall')).toBeTruthy();
  expect(fetchSource).toHaveBeenCalledTimes(2);
});

it.each([
  [404, 'Not Found', '后端缺少源码接口'],
  [404, 'node_unregistered', '节点未注册'],
  [422, 'source_unavailable', '源码无法定位'],
  [422, 'invalid_variant', '变体不受支持'],
  [403, 'Forbidden', '本机会话未获授权'],
  [200, 'wrong_shape', '源码响应缺失'],
] as const)('distinguishes %s %s without showing a placeholder implementation', async (status, detail, msg) => {
  fetchSource.mockResolvedValueOnce(Response.json({ detail }, { status }));
  const { container } = render(<NodeSource nodeType="Missing" />);
  expect((await screen.findByRole('alert')).textContent).toContain(msg);
  expect(container.querySelector('pre')).toBeNull();
});
