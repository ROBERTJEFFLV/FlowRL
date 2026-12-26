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
  evaluation_image?: string;
  canvas?: { partial?: boolean; plan: RecordValue[]; trace: RecordValue[]; counts: RecordValue[]; environment_steps: number; version: number };
  last_update?: {
    update: number;
    loss: number;
    ratio_error: number;
    grad_norm: number;
    grad_clip: number;
    optimizer_unique: boolean;
    sample_seconds: number;
    update_seconds: number;
    sequence_check?: Stats;
    steps?: {id: string; order?: string[]; version: number; loss: number; paths?: Record<string,Stats>; delta: Stats; terms: Stats; action_grad: number; real_steps: number}[];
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

function Rows({ cols, rows, className }: { cols: Record<string, string>; rows: RecordValue[]; className?: string }) {
  return (
    <div className={[ui.table, className].join(' ')}>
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

function RewardTrial({ terms }: { terms: Record<string, Stats> }) {
  const [edits, setEdits] = useState<Record<string, string>>({});
  const rows = Object.entries(terms).map(([name, term]) => {
    const weight = edits[name] ?? String(term.weight ?? '');
    // WeightedReward multiplies and accumulates in float32 on this transition.
    const value = weight !== '' && Number.isFinite(term.raw)
      ? Math.fround(term.raw * Math.fround(Number(weight)))
      : NaN;
    return { name, term, weight, value };
  });
  const total = rows.reduce((sum, row) => Math.fround(sum + row.value), 0);
  return (
    <>
      <div className={ui.table}>
        <table>
          <thead>
            <tr><th>奖励项</th><th>原始输入</th><th>原权重</th><th>原加权值</th><th>试算权重</th><th>试算加权值</th></tr>
          </thead>
          <tbody>
            {rows.map(({ name, term, weight, value }) => (
              <tr key={name}>
                <td>{name}</td><td>{show(term.raw)}</td><td>{show(term.weight)}</td><td>{show(term.value)}</td>
                <td>
                  <input type="number" step="any" className={ui.weight} value={weight}
                    aria-label={name + ' 试算权重'} aria-invalid={!Number.isFinite(value)}
                    onChange={(event) => setEdits({ ...edits, [name]: event.target.value })} />
                </td>
                <td>{Number.isFinite(value) ? show(value) : '不可计算'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className={styles.bar}>
        <strong>试算奖励 <output aria-label="试算奖励">{Number.isFinite(total) ? show(total) : '不可计算'}</output></strong>
        <button type="button" onClick={() => setEdits({})}>恢复原权重</button>
        <small>仅在当前样本上试算，不发送动作，未写回画布。</small>
      </div>
      <p>{rows.map(({ term, weight }) => '(' + show(term.raw) + ') × (' + (weight || '缺失') + ')').join(' + ')}</p>
    </>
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
  const nodes = useTabStore((s) => s.tabs.find((t) => t.id === s.activeTabId)?.nodes);
  const display = (source: string) => {
    const [key, ...ports] = source.split('.');
    const node = nodes?.find((item) => item.id === key);
    const label = node?.data.label || node?.type;
    return [label ? String(label) + ' · ' + key.slice(0, 6) : key, ...ports].join('.');
  };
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
  const scores = report?.evaluation;
  const labels = report?.physics?.actions;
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
              ...(report.canvas ? ['执行图'] : []),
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
          {page === '执行图' && report.canvas && (
            <>
              {report.canvas.partial && <p>此处只展示部分记录。完整数据请查看结果目录的 execution.json。</p>}
              <h3>计算计划 · 只读，重新执行时采用最新连线</h3>
              <Grid entries={{环境步数:report.canvas.environment_steps, 参数版本:report.canvas.version}} />
              <Rows cols={{op:'节点', id:'实例', inputs:'输入端口与来源', params:'参数'}} rows={report.canvas.plan} />
              <h3>实际执行 · 各阶段首次输出</h3>
              <small>environment 为环境轴，time 为时间轴。t 表示动作前，before_reset 表示动作后、复位前。</small>
              <Rows className={ui.trace} cols={{
                phase: '阶段', node: '实例', port: '端口', key: '数据字段', batch_axes: '批次轴',
                position: '采样位置', shape: '形状', device: '设备', dtype: '类型', min: '最小', max: '最大', grad: '可微',
              }} rows={report.canvas.trace} />
              <Rows cols={{phase:'阶段',node:'实例',calls:'调用次数'}} rows={report.canvas.counts} />
            </>
          )}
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
              {last.sequence_check && Object.keys(last.sequence_check).length > 0 && (
                <><h3>逐步与序列重放 · 最大绝对误差</h3>
                  <Grid entries={Object.fromEntries(Object.entries(last.sequence_check).map(([key, value]) => [display(key), value]))} />
                </>
              )}
              {last.steps ? last.steps.map((step, index) => (
                <section key={index}>
                  <h3>{step.order ? step.order.join(' → ') : '目标网络软更新'} · {display(step.id)}</h3>
                  {step.order ? <>
                    <Grid entries={{参数版本:step.version, 总目标:step.loss, 累积真实步数:step.real_steps, 想象动作梯度:step.action_grad}} />
                    <Rows cols={{name:'分项', value:'原始值'}} rows={Object.entries(step.terms).map(([name,value])=>({name:display(name),value}))}/>
                    <Rows cols={{group:'参数模块',change:'变化 L₂',paths:'分项到该模块的原始梯度 L₂'}} rows={Object.entries(step.delta).map(([id,change])=>({
                      group:display(id),change,paths:Object.entries(step.paths ?? {}).map(([term,grads])=>display(term)+' → '+(grads[id]==null?'无梯度':show(grads[id])))
                    }))}/>
                  </> : <Grid entries={step}/>}
                </section>
              )) : last.gradients ? (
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
              {scores && Array.isArray(scores.action_counts) && (
                <>
                  <h3>
                    {scores.goal_reached === true ? '已达标' : scores.goal_reached === false ? '未达标' : '策略评估'}
                    {' · 原始得分只累计环境奖励'}
                  </h3>
                  <div className={ui.input}>
                    {report.evaluation_image && (
                      <figure>
                        <img src={'data:image/png;base64,' + report.evaluation_image} alt="评估末帧" />
                        <figcaption>评估末帧 · 复位前</figcaption>
                      </figure>
                    )}
                    <Grid entries={{
                      ...(scores.score_goal != null ? {
                        目标分数: scores.score_goal, 首次达标步数: scores.goal_step, 达标时得分: scores.goal_score,
                      } : {}),
                      ...(scores.episodes ? {
                        单局最高原始得分: scores.best_score,
                        平均原始得分: scores.mean_score,
                        平均训练回报: scores.mean_return,
                      } : {}),
                      自然结束局数: scores.terminated,
                      截断局数: scores.truncated,
                      ...(scores.partial_score != null ? { 未结束局得分: scores.partial_score } : {}),
                      评估步数: scores.frames,
                      动作次数: scores.action_counts.map((n, i) =>
                        (Array.isArray(labels) ? labels[i] : i) + ' × ' + n),
                    }} />
                  </div>
                  {scores.episodes === 0 && !scores.goal_reached && <p>尚无完整回合。请核对启动动作，或增加评估步数。</p>}
                  {scores.goal_reached === true && <p>以首次达标步数为准。评估在当前批次结束时停止，保留环境的结束标记。</p>}
                </>
              )}
              <h3>首个实际样本 · 动作后、复位前 · 最终奖励 {show(data.sample.reward)}</h3>
              {terms && Object.keys(terms).length > 0 && (
                <RewardTrial terms={terms} />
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
              {Object.keys(report.evaluation || {}).length > 0 && !Array.isArray(scores?.action_counts) && (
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
