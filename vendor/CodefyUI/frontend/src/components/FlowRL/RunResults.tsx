import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { fetchOutput } from '../../api/executionOutputs';
import { useTabStore } from '../../store/tabStore';
import { keyOf } from '../InspectorPanel/PortGroup';
import { usePortMedia } from '../InspectorPanel/portCaptures';
import styles from './WindowEditor.module.css';
import ui from './RunResults.module.css';

type RecordValue = Record<string, unknown>;
type Stats = Record<string, number>;
interface Run {
  mode: string;
  checkpoint: string;
  run_dir: string;
  distribution: string;
  trainable: number;
  restored_update: number;
  hardware: RecordValue;
  physics: RecordValue;
  process_peak_cuda_mib?: number;
  bindings: { image?: RecordValue; observation: RecordValue };
  transitions: RecordValue[];
  evaluation: RecordValue;
  last_update?: {
    update: number;
    loss: number;
    ratio_error: number;
    grad_norm: number;
    grad_clip: number;
    optimizer_unique: boolean;
    sample_seconds: number;
    update_seconds: number;
    gradients?: Record<
      string,
      { trainable: number; frozen: number; unused: number; paths: Stats; norm: number; change: number }
    >;
    sequence?: {
      batch_error: number;
      carry_error: number;
      zero_memory_delta: number;
      shape: number[];
      detached: boolean;
      rows: RecordValue[];
    };
  } & RecordValue;
}

function show(v: unknown): string {
  if (v == null) return '缺失';
  if (Array.isArray(v)) return v.map(show).join(' · ') || '—';
  if (typeof v === 'number' && !Number.isInteger(v)) return String(Number(v.toPrecision(6)));
  if (typeof v === 'boolean') return v ? '是' : '否';
  return typeof v === 'object' ? JSON.stringify(v) : String(v);
}

function Grid({ entries }: { entries: RecordValue }) {
  return (
    <dl className={ui.grid}>
      {Object.entries(entries).map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{show(v)}</dd>
        </div>
      ))}
    </dl>
  );
}

function Rows({ cols, rows }: { cols: Record<string, string>; rows: RecordValue[] }) {
  return (
    <div className={ui.table}>
      <table>
        <thead>
          <tr>
            {Object.entries(cols).map(([k, label]) => (
              <th key={k}>{label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {Object.keys(cols).map((k) => (
                <td key={k}>{show(row[k])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

async function read(run: string, id: string, port: string) {
  const data = await fetchOutput(run, id, port, { maxElements: 65536 });
  if (data.type !== 'string' || !('value' in data)) throw new Error(port + ' 没有返回文本');
  return JSON.parse(String(data.value));
}

export function RunResults({ id, label = '运行结果与梯度' }: { id: string; label?: string }) {
  const run = useTabStore((s) => s.tabs.find((t) => t.id === s.activeTabId)?.lastRunId);
  const running = useTabStore((s) => s.tabs.find((t) => t.id === s.activeTabId)?.status === 'running');
  const [open, setOpen] = useState(false);
  return (
    <div className={styles.entry + ' nodrag'}>
      {running && <small>改动下次执行生效</small>}
      <button
        type="button"
        disabled={!run || running}
        title="运行后查看样本、设备、记忆和梯度"
        onClick={(e) => {
          e.stopPropagation();
          setOpen(true);
        }}
      >
        {label}
      </button>
      {open &&
        run &&
        createPortal(<Panel key={run} id={id} run={run} close={() => setOpen(false)} />, document.body)}
    </div>
  );
}

function Panel({ id, run, close }: { id: string; run: string; close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const failure = useTabStore((s) => {
    const node = s.tabs.find((t) => t.id === s.activeTabId)?.nodes.find((n) => n.id === id);
    return node?.data.executionStatus === 'error' ? node.data.error : undefined;
  });
  const [data, set] = useState<{ report: Run; sample: RecordValue }>();
  const [issue, warn] = useState('');
  const [page, select] = useState('');
  const frame = usePortMedia()[keyOf(id, 'camera')];
  const update = useTabStore((s) => s.updateNodeParams);
  useEffect(() => {
    ref.current?.showModal();
    if (failure) return;
    let stop = false;
    Promise.all([read(run, id, 'summary'), read(run, id, 'sample')])
      .then(([report, sample]) => {
        if (!stop) {
          set({ report, sample });
          select(report.last_update ? '训练与梯度' : '样本与奖励');
        }
      })
      .catch((e) => {
        if (!stop) warn('结果尚未生成或已经过期。请检查执行日志后重新运行。 ' + String(e));
      });
    return () => {
      stop = true;
    };
  }, [id, run, failure]);
  const report = data?.report,
    last = report?.last_update,
    seq = last?.sequence;
  const terms = data?.sample.terms as Record<string, Stats> | undefined;
  const reuse = (mode: string) => {
    update(id, { mode, checkpoint: report?.checkpoint, ...(mode === 'eval' ? { eval_steps: 8 } : {}) });
    close();
  };
  return (
    <dialog
      className={styles.dialog + ' ' + ui.panel + ' nowheel nopan'}
      ref={ref}
      onCancel={close}
      onClick={(e) => e.stopPropagation()}
      aria-label="运行结果与梯度"
    >
      <header>
        <div>
          <h2>运行结果与梯度</h2>
          {report && report.restored_update > 0 && (
            <strong>已恢复第 {report.restored_update} 次更新 · 新回合　</strong>
          )}
          <small>
            {report
              ? [
                  report.mode,
                  report.distribution,
                  report.hardware.device,
                  report.trainable + ' 个可训练参数',
                  report.run_dir.split('/').pop(),
                ].join(' · ')
              : failure ? '节点执行失败' : '读取最近一次运行'}
          </small>
        </div>
        <button onClick={close}>关闭结果</button>
      </header>
      {(failure || issue) && <p role="alert">{failure || issue}</p>}
      {report && data && (
        <>
          <div className={styles.bar}>
            {[
              ...(last ? ['训练与梯度'] : []),
              ...(seq ? ['GRU 序列'] : []),
              '样本与奖励',
              ...(report.transitions?.length ? ['动作与时序'] : []),
              '设备与输入',
            ].map((n) => (
              <button key={n} onClick={() => select(n)} aria-pressed={page === n}>
                {n}
              </button>
            ))}
          </div>
          {page === '训练与梯度' && last && (
            <>
              <Grid
                entries={{
                  更新: last.update,
                  总损失: last.loss,
                  初始概率比最大误差: last.ratio_error,
                  裁剪前梯度: last.grad_norm,
                  采样毫秒: last.sample_seconds * 1000,
                  更新毫秒: last.update_seconds * 1000,
                  回合结束: last.terminated,
                  时间截断: last.truncated,
                }}
              />
              {last.gradients ? (
                <>
                  <h3>
                    末次优化 · Adam {last.optimizer_unique ? '无重复参数' : '重复参数'} · 裁剪上限{' '}
                    {last.grad_clip}
                  </h3>
                  <Rows
                    cols={{
                      group: '模块',
                      trainable: '可训练',
                      frozen: '冻结',
                      unused: '未收到梯度',
                      norm: '裁剪后 L₂',
                      change: '参数变化 L₂',
                      paths: '损失 → 梯度 L₂（裁剪前）',
                    }}
                    rows={Object.entries(last.gradients).map(([group, g]) => ({
                      group,
                      ...g,
                      paths: Object.entries(g.paths).map(([k, v]) => k + ' → ' + show(v)),
                    }))}
                  />
                </>
              ) : (
                <p>在 FlowRLPPO 进阶设置开启逐批检查后重新训练。</p>
              )}
              <Grid
                entries={Object.fromEntries(
                  Object.entries(last).filter(
                    ([k]) =>
                      k.startsWith('loss_') ||
                      k === 'aux_loss' ||
                      k === 'weighted_aux' ||
                      k === 'custom_loss',
                  ),
                )}
              />
              {last.auxiliary != null && (
                <>
                  <h3>动作与当前特征 → 下一特征 · 复位前取目标</h3>
                  <Grid entries={last.auxiliary as RecordValue} />
                </>
              )}
            </>
          )}
          {page === 'GRU 序列' && seq && (
            <>
              <Grid
                entries={{
                  批次_时间_隐藏: seq.shape,
                  批首已截断: seq.detached,
                  逐步与整批最大误差: seq.batch_error,
                  传递误差: seq.carry_error,
                  清零对照最大差: seq.zero_memory_delta,
                }}
              />
              <h3>末批第一个环境 · 最多 16 步 · 清零对照为同一输入重置记忆后的最大输出差</h3>
              <Rows
                cols={{
                  episode: '回合',
                  step: '步',
                  reset: '回合开始',
                  in_norm: '输入记忆 L₂',
                  out_norm: '输出记忆 L₂',
                  zero_delta: '清零对照',
                }}
                rows={seq.rows}
              />
            </>
          )}
          {page === '样本与奖励' && (
            <>
              <h3>首个实际样本 · 动作后、复位前 · 最终奖励 {show(data.sample.reward)}</h3>
              {terms && Object.keys(terms).length > 0 && (
                <Rows
                  cols={{ name: '奖励项', raw: '原始输入', weight: '权重', value: '加权值' }}
                  rows={Object.entries(terms).map(([name, row]) => ({ name, ...row }))}
                />
              )}
              <Grid
                entries={Object.fromEntries(Object.entries(data.sample).filter(([k]) => k !== 'terms'))}
              />
              {report.physics?.signals != null && (
                <Grid
                  entries={{
                    观测列: report.physics.signals,
                    得分: report.physics.score,
                    进度: report.physics.progress,
                    死亡: report.physics.death,
                  }}
                />
              )}
              {Object.keys(report.evaluation || {}).length > 0 && (
                <>
                  <h3>确定性评估</h3>
                  <Grid
                    entries={Object.fromEntries(
                      Object.entries(report.evaluation).filter(([k]) => k !== 'sample'),
                    )}
                  />
                </>
              )}
            </>
          )}
          {page === '动作与时序' && (
            <>
              <h3>前 16 步 · 时间单位毫秒 · 完整单调时钟在 report.json</h3>
              {report.physics?.mode === 'realtime' && (
                <>
                  <p>
                    异步实时 ·
                    批末截断后重新复位。未采集帧数与重复帧只根据可见计数器判定。画面相同也可能是场景静止。
                  </p>
                  <Rows
                    rows={report.transitions.map((row) => ({
                      ...row,
                      dt: Number(row.elapsed_s) * 1000,
                    }))}
                    cols={{
                      step: '步',
                      dt: '实际间隔',
                      duration_ms: '按键持续',
                      unsampled_frames: '未采集帧',
                      estimated_unsampled: '估计未采',
                      duplicate_frame: '重复帧',
                      identical_pixels: '相同画面',
                      discount: '折扣',
                      update_boundary: '批末',
                    }}
                  />
                </>
              )}
              <Rows
                rows={report.transitions}
                cols={{
                  episode: '回合',
                  step: '步',
                  name: '动作',
                  before: '前帧',
                  after: '后帧',
                  released: '释放',
                  reward: '奖励',
                  region_delta: '结束区差',
                  terminated: '终止',
                  truncated: '截断',
                  inference_ms: '推理',
                  step_ms: '步进',
                  preprocess_ms: '预处理',
                  data_age_ms: '观测至发送',
                  transfer_ms: '传输',
                }}
              />
            </>
          )}
          {page === '设备与输入' && (
            <>
              <Grid entries={{ ...report.hardware, 峰值显存MiB: report.process_peak_cuda_mib }} />
              <h3>输入</h3>
              <div className={ui.input}>
                {report.bindings.image && (
                  <figure>
                    {frame?.kind === 'image' ? (
                      <img src={'data:image/png;base64,' + frame.image.data} alt="模型输入首帧" />
                    ) : (
                      <small>首帧未载入，请检查运行目录的 first_frame.png</small>
                    )}
                    <figcaption>首次决策前 · 环境 0</figcaption>
                  </figure>
                )}
                <Grid entries={report.bindings.image || report.bindings.observation} />
              </div>
              <h3>环境</h3>
              <Grid entries={report.physics || {}} />
            </>
          )}
          <footer>
            结果目录 {report.run_dir}
            {report.checkpoint && (
              <div className={styles.bar}>
                <button className={styles.primary} onClick={() => reuse('eval')}>
                  用此检查点评估 8 步
                </button>
                <button onClick={() => reuse('train')}>从此检查点继续训练</button>
                <span>只更新运行配置，确认后点击执行</span>
              </div>
            )}
          </footer>
        </>
      )}
    </dialog>
  );
}
