import { runProblem } from './runText';
import { useState } from 'react';
import { command, enable, useControl } from './ControlBar';
import type { Config } from './WindowEditor';
import styles from './WindowEditor.module.css';

interface Props {
  cfg: Config;
  change: (patch: Partial<Config>) => void;
  update: () => void;
  selecting: boolean;
  setSelecting: (value: boolean) => void;
}
type Result = {
  before?: number | null;
  after: number | null;
  released: boolean;
  keys?: string[];
  name?: string;
  observed?: number[];
  duration_ms?: number;
};

export function Actions({ cfg, change, update, selecting, setSelecting }: Props) {
  const { target, status, problem } = useControl();
  const [msg, setMsg] = useState('');
  const [working, wait] = useState(false);
  const [shortcut, setShortcut] = useState('');
  const active = !!target && cfg.target === target;
  const realtime = cfg.timing === 'realtime';
  const rect = cfg.counter ?? [0, 0, 0, 0];
  const rows = Object.entries(cfg.actions);
  function edit(i: number, key: number, value: string) {
    if (key === 0 && rows.some(([s], j) => s === value && i !== j)) {
      setMsg('动作名已使用');
      return;
    }
    rows[i][key] = value;
    change({ actions: Object.fromEntries(rows) });
  }
  async function run(op: string, index?: number) {
    wait(true);
    setMsg('等待窗口反馈…');
    try {
      if (op === 'enable') {
        await enable(cfg.target);
        setMsg(realtime ? '已启用 · 请检查复位画面' : '已启用 · 请先校准计数器');
      } else if (op === 'tap') {
        const r = await command<Result>('tap', cfg.target, JSON.stringify(cfg), undefined, shortcut);
        setMsg(
          '已发送 ' +
            r.keys?.join('+') +
            (r.released ? ' · 按键已释放' : ' · 请紧急释放') +
            ' · 请核对画面',
        );
      } else {
        const r = await command<Result>(op, cfg.target, JSON.stringify(cfg), index);
        setMsg(
          (r.before === undefined
            ? op === 'calibrate'
              ? '已校准 10 个数字'
              : realtime
                ? '已发复位键 · 请核对画面'
                : '已复位'
            : `${r.name} [${r.keys?.join('+') || '无按键'}]　${r.before ?? '未知'} → ${r.observed?.join(' → ') ?? r.after ?? '未知'}　${r.duration_ms?.toFixed(1)} ms`) +
            `　采集帧 ${r.after ?? '未知'}　${r.released ? '按键已释放' : '仍有按键'}`,
        );
      }
    } catch (e) {
      setMsg('控制请求失败。' + runProblem(e));
    } finally {
      wait(false);
      update();
    }
  }
  return (
    <section>
      <div className={styles.bar}>
        <button
          aria-pressed={!realtime}
          onClick={() => {
            change({ timing: 'sync' });
            setMsg('');
          }}
        >
          同步步进
        </button>
        <button
          aria-pressed={realtime}
          onClick={() => {
            change({ timing: 'realtime' });
            setSelecting(false);
            setMsg('');
          }}
        >
          异步实时
        </button>
      </div>
      <small>
        {realtime
          ? '外部程序须持续运行。按实际采集间隔折扣。每次更新后重新复位，不跨批延续记忆。精确帧差仅在同一连接已校准计数器时可用。'
          : '在独立显示器聚焦目标并暂停。复位键读档，再走一帧，填入此时显示的数字。框选完整的浅色等宽数字，不含旁边的文字。'}
      </small>
      <div className={styles.numbers}>
        {!realtime && (
          <label>
            单帧键
            <input
              placeholder="backslash"
              value={cfg.step_key}
              onChange={(e) => change({ step_key: e.target.value })}
            />
          </label>
        )}
        <label>
          复位键
          <input
            placeholder="p"
            value={cfg.reset_key}
            onChange={(e) => change({ reset_key: e.target.value })}
          />
        </label>
        {realtime ? (
          <label>
            复位后等待 ms
            <input
              type="number"
              min={1}
              max={5000}
              value={cfg.reset_delay_ms}
              onChange={(e) => change({ reset_delay_ms: +e.target.value })}
            />
          </label>
        ) : (
          <label>
            起始值
            <input
              type="number"
              min={0}
              value={cfg.initial}
              onChange={(e) => change({ initial: +e.target.value })}
            />
          </label>
        )}
        <label>
          标称帧率
          <input
            type="number"
            min={1}
            value={cfg.fps}
            onChange={(e) => change({ fps: +e.target.value })}
          />
        </label>
      </div>
      {!realtime && (
        <>
          <button aria-pressed={selecting} onClick={() => setSelecting(!selecting)}>
            框选计数器
          </button>
          <div className={styles.numbers}>
            {['计数 X', '计数 Y', '计数宽', '计数高'].map((s, i) => (
              <label key={s}>
                {s}
                <input
                  type="number"
                  min={0}
                  value={rect[i]}
                  onChange={(e) => {
                    const r: [number, number, number, number] = [...rect];
                    r[i] = +e.target.value;
                    change({ counter: r });
                  }}
                />
              </label>
            ))}
          </div>
        </>
      )}
      <div className={styles.bar}>
        <button disabled={!cfg.target || working} onClick={() => void run('enable')}>
          启用控制
        </button>
        {!realtime && (
          <button disabled={!active || working} onClick={() => void run('calibrate')}>
            校准 10 帧
          </button>
        )}
        <button disabled={!active || working} onClick={() => void run('reset')}>
          复位
        </button>
      </div>
      <div className={styles.message} role="status">
        {active
          ? '控制已连接 · 按住 ' + (working ? status?.held.join('+') || '无' : '无')
          : '控制未启用　' + problem}
        <br />
        {msg}
      </div>
      <details>
        <summary>准备窗口 · 手动按键（校准前可用）</summary>
        <small>
          只发给当前已启用的聚焦窗口。用 period、comma、Pause、Return
          或组合键等准备场景。每次仅点按一次，实际结果以画面为准。
        </small>
        <div className={styles.bar}>
          <input
            aria-label="窗口快捷键"
            value={shortcut}
            placeholder="Return+backslash"
            onChange={(e) => setShortcut(e.target.value)}
          />
          <button
            disabled={!active || working || !shortcut.trim() || status?.busy}
            onClick={() => void run('tap')}
          >
            发送一次
          </button>
        </div>
      </details>
      <div className={styles.bar}>
        <b>动作映射</b>
        {realtime ? (
          <label>
            期望持续 ms{' '}
            <input
              type="number"
              style={{ width: '72px' }}
              min={1}
              max={2000}
              value={cfg.hold_ms}
              onChange={(e) => change({ hold_ms: +e.target.value })}
            />
          </label>
        ) : (
          <label>
            持续帧数{' '}
            <input
              type="number"
              style={{ width: '70px' }}
              min={1}
              max={120}
              value={cfg.frames_per_action}
              onChange={(e) => change({ frames_per_action: +e.target.value })}
            />
          </label>
        )}
        <button onClick={() => change({ actions: { ...cfg.actions, ['Action' + rows.length]: '' } })}>
          添加动作
        </button>
      </div>
      <small>按顺序编号，空键即无操作。用 Up、Down、Left、Right、小写字母，组合如 Up+f。</small>
      {rows.map(([name, spec], i) => (
        <div className={styles.actions} key={i}>
          <input aria-label={'动作名 ' + i} value={name} onChange={(e) => edit(i, 0, e.target.value)} />
          <input
            aria-label={'按键 ' + i}
            placeholder="无按键"
            value={spec}
            onChange={(e) => edit(i, 1, e.target.value)}
          />
          <button
            disabled={!active || working}
            aria-label={'触发 ' + name}
            onClick={() => void run('step', i)}
          >
            触发
          </button>
          <button
            disabled={rows.length === 1}
            aria-label={'删除 ' + name}
            onClick={() =>
              change({
                actions: Object.fromEntries(rows.filter((_, j) => i !== j)),
              })
            }
          >
            ×
          </button>
        </div>
      ))}
    </section>
  );
}
