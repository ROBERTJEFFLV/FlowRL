import { useEffect } from 'react';
import { create } from 'zustand';
import { apiFetch, getSessionToken } from '../../api/_auth';
import styles from './WindowEditor.module.css';

export async function post<T>(path: string, value?: unknown): Promise<T> {
  const res = await apiFetch('/api/flowrl/' + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(value),
    keepalive: path === 'controls/stop',
  });
  if (!res.ok) {
    const issue = await res.json().catch(() => ({}));
    const detail = typeof issue?.detail === 'string' ? issue.detail : '';
    const reason = res.status === 401 || res.status === 403 ? '当前会话无权执行该操作，请检查授权。'
      : res.status === 404 ? '未找到请求的本地接口或资源。'
      : res.status === 422 ? '参数校验失败，请检查节点设置。' : '请求失败。';
    throw new Error(reason + '（HTTP ' + res.status + '）' + (detail ? '\n' + detail : ''));
  }
  return res.json();
}

type Status = { held: string[]; paused: boolean; busy: boolean; calibrated: boolean; realtime: boolean };
const owner = crypto.randomUUID();
export const useControl = create<{ target: string; status?: Status; problem: string }>(() => ({
  target: '',
  problem: '',
}));

export async function command<T>(
  op: string,
  target: string,
  settings?: string,
  index?: number,
  shortcut?: string,
) {
  return post<T>('controls/' + op, { owner, target, settings, index, shortcut });
}

let channel: WebSocket | undefined;

export async function enable(target: string) {
  const token = await getSessionToken();
  const address = new URL('/ws/flowrl', location.href);
  address.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  channel?.close();
  return new Promise<void>((resolve, reject) => {
    const ws = (channel = new WebSocket(address));
    let timer: number;
    ws.onopen = () => {
      ws.send(JSON.stringify({ token, target, owner }));
      const pulse = () => {
        if (ws.readyState === WebSocket.OPEN) ws.send('pulse');
      };
      pulse();
      timer = window.setInterval(pulse, 200);
    };
    ws.onmessage = (e) => {
      if (channel !== ws) return;
      useControl.setState({ target, status: JSON.parse(e.data), problem: '' });
      resolve();
    };
    ws.onclose = (e) => {
      window.clearInterval(timer);
      const problem = e.reason || '控制已断开，请核对目标并重新启用';
      if (channel === ws) {
        channel = undefined;
        useControl.setState({ target: '', status: undefined, problem });
      }
      reject(new Error(problem));
    };
  });
}

export function release() {
  channel?.close();
  channel = undefined;
  useControl.setState({ target: '', status: undefined, problem: '' });
  void post('controls/stop', {}).catch(() =>
    useControl.setState({ problem: '连接已丢失，等待按键保护超时' }),
  );
}

export function ControlBar() {
  const { target, status, problem } = useControl();
  useEffect(() => {
    if (!target) return;
    window.addEventListener('pagehide', release);
    return () => window.removeEventListener('pagehide', release);
  }, [target]);
  if (!target)
    return problem ? (
      <button
        className={styles.stop}
        title={problem}
        onClick={() => useControl.setState({ problem: '' })}
      >
        控制已断开 ×
      </button>
    ) : null;
  return (
    <>
      <button
        type="button"
        className={styles.stop}
        title={'目标 PID ' + target.split('/')[1]}
        onClick={release}
      >
        紧急释放
      </button>
      {status?.busy && !status.realtime && (
        <button
          type="button"
          className={styles.pause}
          onClick={() =>
            void command<Status>(status.paused ? 'resume' : 'pause', target)
              .then((s) => useControl.setState({ status: s }))
              .catch(release)
          }
        >
          {status.paused ? '恢复采样' : '暂停采样'}
        </button>
      )}
    </>
  );
}
