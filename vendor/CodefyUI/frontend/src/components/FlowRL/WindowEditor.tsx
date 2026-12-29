import { runProblem, useRunOption } from './runText';
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { post, release, useControl } from './ControlBar';
import styles from './WindowEditor.module.css';
import { Actions } from './Actions';

type Rect = [number, number, number, number];
export type Config = {
  target: string;
  crop: Rect | null;
  width: number;
  height: number;
  gray: boolean;
  divisor: number;
  measure: Rect | null;
  end_region: Rect | null;
  end_threshold: number;
  end_max_delta?: number;
  actions: Record<string, string>;
  frames_per_action: number;
  fps: number;
  counter: Rect | null;
  timing: 'sync' | 'realtime';
  hold_ms: number;
  reset_delay_ms: number;
  step_key: string;
  reset_key: string;
  initial: number;
};
interface System {
  defaults: Config;
  problem: string;
  windows: Record<string, string>;
  versions: Record<string, string>;
  hardware: {
    device: string;
    cuda_available: boolean;
    cuda_runtime: string;
    gpus?: { name: string; mib: number }[];
  };
}
interface Frame {
  png: string;
  stage: string;
  width: number;
  height: number;
  x: number;
  y: number;
  pixel: number[];
  capture_ms: number;
  preprocess_ms: number;
  focused: boolean;
  captured_ns: string;
  measures: Record<string, number>;
  shapes: Record<string, { shape: number[]; min: number; max: number; mean: number; dtype: string }>;
}

type Props = { value: string; commit: (value: string) => void };
const labels = ['横坐标', '纵坐标', '区域宽', '区域高'];

export function WindowEditor({ value, commit }: Props) {
  const [open, setOpen] = useState(false);
  let target = '';
  try {
    target = JSON.parse(value || '{}').target;
  } catch {
    /* Report invalid data on open. */
  }
  return (
    <div className={styles.entry}>
      <button type="button" onClick={() => setOpen(true)}>
        窗口与画面 · Window Capture
      </button>
      <small>
        {target ? '已保存设置 · 重新连接时请核对目标' : '未绑定窗口 · 选择外部程序，检查模型输入'}
      </small>
      {open &&
        createPortal(
          <Panel value={value} commit={commit} close={() => setOpen(false)} />,
          document.body,
        )}
    </div>
  );
}

function Panel({ value, commit, close }: Props & { close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const describe = useRunOption();
  const [system, setSystem] = useState<System>();
  const [cfg, set] = useState<Config>();
  const [err, error] = useState('');
  const [stage, selectStage] = useState('Window');
  const [frame, show] = useState<Frame>();
  const [live, stream] = useState(false);
  const [rate, hz] = useState(0);
  const [point, pick] = useState([0, 0]);
  const [serial, request] = useState(0);
  const anchor = useRef<number[] | null>(null);
  const [box, draw] = useState<Rect | null>(null);
  const [actions, controls] = useState(false);
  const [selecting, setSelecting] = useState(false);
  const [area, setArea] = useState<'crop' | 'measure' | 'end_region'>('crop');
  const active = useControl((s) => s.target);
  const lower = cfg?.end_threshold === undefined ? 0.05 : cfg.end_threshold;
  const upper = cfg?.end_max_delta ?? 0.5;
  const thresholdIssue = !(lower > 0 && lower <= 1 && upper > 0 && upper <= 1)
    ? '结束阈值和画面变化上限都须大于 0 且不超过 1。'
    : cfg?.end_region && lower > upper ? '结束阈值不能高于画面变化上限。' : '';

  const refresh = () =>
    post<System>('system')
      .then((data) => {
        setSystem(data);
        const saved = JSON.parse(value || '{}');
        set((prev) => prev ?? { ...data.defaults, ...saved,
          end_max_delta: saved.end_max_delta ?? (saved.end_region ? 1 : data.defaults.end_max_delta),
        });
        error(data.problem);
      })
      .catch((e) => error(runProblem(e)));

  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    void refresh();
    return () => el.close();
  }, []); // Read persisted parameters once per edit.

  useEffect(() => {
    if (!cfg?.target || thresholdIssue) return;
    let stopped = false;
    let timer = 0;
    let previous = 0;
    async function sample() {
      try {
        const result = await post<Frame>(
          `frame?stage=${stage}&x=${point[0]}&y=${point[1]}`,
          JSON.stringify(cfg),
        );
        if (stopped) return;
        const now = Number(result.captured_ns) / 1e6;
        show(result);
        error('');
        if (previous && now > previous) hz(1000 / (now - previous));
        previous = now;
        if (live) timer = window.setTimeout(sample, 120);
      } catch (e) {
        if (!stopped) {
          error(runProblem(e));
          show(undefined);
          stream(false);
        }
      }
    }
    void sample();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [cfg, stage, live, serial, point, thresholdIssue]);

  const selected = frame?.shapes[frame.stage];
  const raw = frame?.shapes.Window.shape;
  const rect: Rect = cfg?.[area] ?? [0, 0, raw?.[1] ?? 0, raw?.[0] ?? 0];
  const change = (patch: Partial<Config>) => set({ ...cfg!, ...patch });
  const cursor = (e: React.PointerEvent<HTMLElement>) => {
    const bounds = e.currentTarget.getBoundingClientRect();
    return [
      Math.round(((e.clientX - bounds.left) / bounds.width) * frame!.width),
      Math.round(((e.clientY - bounds.top) / bounds.height) * frame!.height),
    ];
  };
  const region = box ?? (selecting ? cfg?.counter : cfg?.[area]);
  const names = ['裁剪区域', '测量区域', '结束区域'];
  return (
    <dialog
      className={styles.dialog}
      ref={dialog}
      aria-label="窗口与画面"
      onCancel={close}
      onKeyDown={(event) => event.stopPropagation()}
    >
      <header>
        <div>
          <small>FlowRLEnv　 /　 外部程序</small>
          <h2>窗口与画面</h2>
        </div>
        <button
          aria-pressed={!actions}
          onClick={() => {
            controls(false);
            setSelecting(false);
          }}
        >
          画面与张量
        </button>
        <button
          aria-pressed={actions}
          onClick={() => {
            controls(true);
            selectStage('Window');
          }}
        >
          动作与时间
        </button>
        {active && (
          <button className={styles.stop} onClick={release}>
            紧急释放
          </button>
        )}
        <button onClick={close}>取消</button>
        <button
          className={styles.primary}
          disabled={!cfg || !!thresholdIssue || (!!cfg.target && (!frame || !!err))}
          onClick={() => {
            commit(JSON.stringify(cfg));
            close();
          }}
        >
          {cfg && !cfg.target && value ? '保留设置并解绑' : '应用到节点'}
        </button>
      </header>
      {(thresholdIssue || err) && <div role="alert">
        {thresholdIssue ? thresholdIssue + '请在「画面与张量 → 结束区域」中修改。' : err}
      </div>}
      {cfg && system && (
        <>
          <div className={styles.bar}>
            <label>
              目标窗口
              <select
                aria-label="目标窗口"
                value={cfg.target}
                onChange={(e) => {
                  if (active) release();
                  change({ target: e.target.value });
                  show(undefined);
                  error('');
                  stream(false);
                }}
              >
                <option value="">不绑定窗口（可分享配置）</option>
                {cfg.target && !system.windows[cfg.target] && (
                  <option value={cfg.target} disabled>
                    原目标不可用，请重选
                  </option>
                )}
                {Object.entries(system.windows).map(([id, title]) => (
                  <option key={id} value={id}>
                    {title}
                  </option>
                ))}
              </select>
            </label>
            <button onClick={refresh}>刷新列表</button>
            {frame && (
              <strong className={frame.focused ? styles.ok : styles.warning}>
                {frame.focused ? '目标已聚焦' : '目标未聚焦 · 禁止发送'}
              </strong>
            )}
          </div>
          <div className={styles.grid}>
            <section>
              <div className={styles.bar}>
                <button disabled={!cfg.target} aria-pressed={live} onClick={() => stream(!live)}>
                  {live ? '停止实时预览' : '实时预览'}
                </button>
                <button
                  disabled={!cfg.target}
                  onClick={() => {
                    stream(false);
                    request(serial + 1);
                  }}
                >
                  捕获单帧
                </button>
                <span>
                  {live && rate ? rate.toFixed(1) + ' Hz · ' : ''}
                  {frame &&
                    `捕获 ${frame.capture_ms.toFixed(2)} ms　处理 ${frame.preprocess_ms.toFixed(2)} ms`}
                </span>
              </div>
              <div className={styles.preview}>
                {!frame ? (
                  '选择窗口后在这里查看实际画面'
                ) : (
                  <div
                    className={styles.photo}
                    style={{
                      width:
                        'min(100%, calc(clamp(240px, 43vh, 500px) * ' +
                        frame.width / frame.height +
                        '))',
                    }}
                    onPointerDown={(e) => {
                      if (frame.stage !== 'Window' || (actions && !selecting)) return;
                      e.currentTarget.setPointerCapture(e.pointerId);
                      anchor.current = cursor(e);
                    }}
                    onPointerMove={(e) => {
                      if (!anchor.current) return;
                      const [x, y] = anchor.current;
                      const [u, v] = cursor(e);
                      draw([Math.min(u, x), Math.min(v, y), Math.abs(u - x), Math.abs(v - y)]);
                    }}
                    onPointerCancel={() => {
                      anchor.current = null;
                      draw(null);
                    }}
                    onPointerUp={(e) => {
                      if (anchor.current && box && box[2] && box[3])
                        change(selecting ? { counter: box } : { [area]: box });
                      else pick(cursor(e));
                      anchor.current = null;
                      draw(null);
                    }}
                  >
                    <img
                      src={'data:image/png;base64,' + frame.png}
                      draggable={false}
                      alt={frame.stage + ' 实际画面'}
                    />
                    {region && frame.stage === 'Window' && (!actions || selecting) && (
                      <i
                        style={{
                          left: (100 * region[0]) / frame.width + '%',
                          top: (100 * region[1]) / frame.height + '%',
                          width: (100 * region[2]) / frame.width + '%',
                          height: (100 * region[3]) / frame.height + '%',
                        }}
                      />
                    )}
                  </div>
                )}
              </div>
              <small>
                {actions
                  ? '观察控制反馈 · 输入只发送给已选择且聚焦的目标窗口。'
                  : '选择区域用途，在 Window 拖框。单击画面重新采样该像素。浮点预览按除数还原显示。'}
              </small>
              {frame && selected && (
                <div className={styles.stats}>
                  <b>
                    {describe(frame.stage)}　{selected.shape.join(' × ')}　{selected.dtype}
                  </b>
                  <span>
                    范围 {selected.min.toPrecision(4)} … {selected.max.toPrecision(4)}　均值{' '}
                    {selected.mean.toPrecision(4)}
                  </span>
                  <span>
                    像素 ({frame.x}, {frame.y})　[{frame.pixel.map((v) => +v.toFixed(6)).join(', ')}
                    ]　采集 {frame.captured_ns} ns
                  </span>
                </div>
              )}
            </section>
            {actions ? (
              <Actions
                cfg={cfg}
                change={change}
                update={() => request((v) => v + 1)}
                selecting={selecting}
                setSelecting={setSelecting}
              />
            ) : (
              <section>
                <h3>预处理 · 点选阶段查看</h3>
                <div className={styles.stages}>
                  {['Window', 'Crop', 'Resize', 'Grayscale', 'Normalize', 'Tensor'].map((key) => (
                    <button key={key} aria-pressed={stage === key} onClick={() => selectStage(key)}>
                      <b>
                        {describe(key)}
                        {key === 'Grayscale' && !cfg.gray ? '（跳过）' : ''}
                      </b>
                      <span>
                        {frame?.shapes[key].shape.join(' × ')}　{frame?.shapes[key].dtype}
                      </span>
                    </button>
                  ))}
                </div>
                <div className={styles.bar}>
                  {(['crop', 'measure', 'end_region'] as const).map((key, i) => (
                    <button
                      key={key}
                      aria-pressed={area === key}
                      onClick={() => {
                        setArea(key);
                        selectStage('Window');
                      }}
                    >
                      {names[i]}
                    </button>
                  ))}
                  <button
                    onClick={() => {
                      change({ [area]: null });
                      selectStage('Window');
                    }}
                  >
                    {area === 'crop' ? '全窗口' : '停用'}
                  </button>
                </div>
                {area !== 'crop' && (
                  <small>
                    {area === 'measure'
                      ? '第 3 列（从 0 起）· 区域 RGB 平均值 ÷ 255'
                      : '对复位帧的 RGB 平均绝对差 ÷ 255 落入判定区间才结束'}
                    {' · '}
                    {cfg[area]
                      ? '区域均值 ' + (frame?.measures[area]?.toFixed(5) ?? '…')
                      : '未启用，请在左侧画面拖框'}
                  </small>
                )}
                <div className={styles.numbers}>
                  {labels.map((label, i) => (
                    <label key={label}>
                      {label}
                      <input
                        type="number"
                        min={i < 2 ? 0 : 1}
                        value={rect[i]}
                        onChange={(e) => {
                          const next: Rect = [...rect];
                          next[i] = +e.target.value;
                          change({ [area]: next });
                        }}
                      />
                    </label>
                  ))}
                </div>
                {area === 'end_region' && (
                  <>
                  <label>
                    结束阈值{' '}
                    <input
                      type="number"
                      min={Number.MIN_VALUE}
                      max="1"
                      step="any"
                      value={lower}
                      onChange={(e) => change({ end_threshold: +e.target.value })}
                    />
                  </label>
                  <label>
                    画面变化上限{' '}
                    <input type="number" min={cfg.end_region ? lower : Number.MIN_VALUE} max="1" step="any"
                      value={upper}
                      onChange={(e) => change({ end_max_delta: +e.target.value })} />
                  </label>
                  <small>区域变化仅用于估计终局。超过上限会停止本次采集并释放按键，该帧不计奖励或终局。请排除遮挡并重新校准后再运行。
                    {cfg.end_max_delta === 1 && ' 当前上限为 1，未拦截大幅变化。'}</small>
                  </>
                )}
                <div className={styles.numbers}>
                  <label>
                    输出宽
                    <input
                      type="number"
                      min="8"
                      max="1024"
                      value={cfg.width}
                      onChange={(e) => change({ width: +e.target.value })}
                    />
                  </label>
                  <label>
                    输出高
                    <input
                      type="number"
                      min="8"
                      max="1024"
                      value={cfg.height}
                      onChange={(e) => change({ height: +e.target.value })}
                    />
                  </label>
                  <label>
                    转灰度
                    <input
                      type="checkbox"
                      checked={cfg.gray}
                      onChange={(e) => change({ gray: e.target.checked })}
                    />
                  </label>
                  <label>
                    除数
                    <input
                      type="number"
                      min="0.001"
                      step="any"
                      value={cfg.divisor}
                      onChange={(e) => change({ divisor: +e.target.value })}
                    />
                  </label>
                </div>
                <small>双线性缩放 · RGB → 灰度可选 · 除以指定数值 · HWC → CHW</small>
              </section>
            )}
          </div>
          <footer>
            <b>
              后端已连接　{system.hardware.device}　CUDA {system.hardware.cuda_runtime}
              {system.hardware.cuda_available
                ? system.hardware.gpus?.map((g) => '　' + g.name + ' ' + g.mib + ' MiB')
                : ' 不可用 · 显存未知'}
            </b>
            <span>
              {Object.entries(system.versions)
                .map(([name, v]) => name + ' ' + v)
                .join('　')}
            </span>
          </footer>
        </>
      )}
    </dialog>
  );
}
