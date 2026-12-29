import { useRunOption } from './runText';
import { useMemo, useState } from 'react';
import { describeSample, revealPort, type CanvasTrace } from './TraceExplorer';
import ui from './RunResults.module.css';
import styles from './SignalScope.module.css';

type Row = CanvasTrace['trace'][number];
type Sample = NonNullable<Row['samples']>[number];
type Point = { row: Row; sample?: Sample; x: number; values: number[] };
type Channel = { label: string; points: Point[]; axis: string };
const port = (r: Row) => r.node + '.' + r.port;
const format = (x: unknown) => typeof x === 'number' && Number.isFinite(x) ? String(Number(x.toPrecision(6))) : '未记录';

// Never draw a continuous curve across an episode reset, different sampled
// windows, independent calls on a batch, or shared subgraph instances.
export function channels(canvas: CanvasTrace, source: string, phase: string) {
  const result = new Map<string,Channel>();
  for (const row of canvas.trace) {
    if (port(row) !== source || row.phase !== phase) continue;
    const replay = row.batch_axes?.[0] === 'replay_index';
    const temporal = row.batch_axes?.[1] === 'time';
    const samples = row.samples?.length ? row.samples : [undefined];
    for (const sample of samples) {
      const batch = (temporal || replay) && sample;
      const legacyReplay = replay && (canvas.trace_schema ?? 1) < 2;
      const labels = ['v' + row.version];
      if (row.layer != null) labels.push('层 ' + row.layer);
      if (sample && !legacyReplay) labels.push('环境 ' + (sample.env ?? '?'), '回合 ' + (sample.episode ?? '?'));
      if (replay) labels.push('回放行 ' + ((legacyReplay ? sample?.env : sample?.sample_index) ?? '?'));
      if (batch) labels.push('调用 ' + row.call);
      const x = row.time ?? (sample && (!replay || temporal) ? sample.time : undefined);
      const axis = x == null ? '调用号' : replay ? '窗口步' : '时间步';
      const label = labels.join(' · ');
      const id = JSON.stringify([label, axis]);
      if (!result.has(id)) result.set(id, { label, points: [], axis });
      const points = result.get(id)!.points;
      points.push({row, sample, x:x ?? row.call ?? points.length+1, values:sample?.values ?? row.values ?? []});
    }
  }
  return [...result.values()];
}

type Props = {
  data: CanvasTrace; stale: boolean; display: (id: string) => string;
  close: () => void; openTrace: () => void; initial?: string; initialPhase?:string;
};

export function SignalScope({data, stale, display, close, openTrace, initial, initialPhase}: Props) {
  const describe = useRunOption();
  const sources = useMemo(() => [...new Set(data.trace.map(port))], [data.trace]);
  const [source, choose] = useState(initial ?? sources[0] ?? '');
  const [phase, switchPhase] = useState(initialPhase??'');
  const [channel, switchChannel] = useState(0);
  const [feature, setFeature] = useState(0);
  const [cursor, seek] = useState(0);
  const [zoom, scale] = useState(1);
  const [histogram, setHistogram] = useState(false);
  const phases = useMemo(() => [...new Set(data.trace.filter(r => port(r)===source).map(r => r.phase))], [data, source]);
  const active = phases.includes(phase) ? phase : phases[0] ?? '';
  const groups = useMemo(() => channels(data, source, active), [data,source,active]);
  const current = groups[channel] ?? groups[0];
  const points = current?.points ?? [];
  const i = Math.min(cursor, points.length-1);
  const focus = points[i];
  const row = focus?.row;
  // A complete trace can still contain only a prefix of a batched call.
  // The cursor counts a single channel; the sample count spans all lanes.
  const recorded = row?.samples?.length ?? 0;
  const total = typeof row?.valid_steps === 'number' ? row.valid_steps
    : row?.batch_axes?.length && Array.isArray(row.shape)
      ? row.shape.slice(0,row.batch_axes.length).reduce((n,d)=>n*d,1) : 0;
  const width = points.reduce((n,p) => Math.max(n,p.values.length), 0);
  const dim = Math.min(feature,Math.max(width-1,0));
  const targets = row && [...new Set(data.reads?.filter(r => r.source===row.node && r.port===row.port
    && r.version===row.version && r.phase===row.phase && r.source_call===row.call)
    .map(r=>display(r.target+'.'+r.input)))];
  const reset = () => { switchChannel(0); setFeature(0); seek(0); scale(1); };
  const count = Math.max(2, Math.ceil(points.length/zoom));
  const start = Math.max(0,Math.min(points.length-count, i-Math.floor(count/2)));
  const visible = points.slice(start,start+count);
  const numbers = visible.map(p => p.values[dim]);
  const valid = numbers.filter(Number.isFinite);
  const continuous = visible.every((p,j) => !j || p.x === visible[j-1].x+1);
  const low = valid.length ? valid.reduce((a,b)=>Math.min(a,b)) : 0;
  const high = valid.length ? valid.reduce((a,b)=>Math.max(a,b)) : 0;
  const x = (j: number) => numbers.length===1 ? 400 : 16+768*j/(numbers.length-1);
  const y = (v: number) => low===high ? 90 : 158-136*(v-low)/(high-low);
  const bins = Array<number>(low===high ? 1 : Math.min(20, Math.ceil(Math.sqrt(valid.length)))).fill(0);
  for (const v of valid) bins[low===high ? 0 : Math.min(bins.length-1,Math.floor((v-low)/(high-low)*bins.length))]++;
  const missing = !sources.includes(source);

  return <section className={styles.scope} aria-label="连线数据示波器">
    <div className={styles.controls}>
      <label>输出端口<select value={source} onChange={e=>{choose(e.target.value); switchPhase(''); reset();}}>
        {missing && <option value={source}>{source ? display(source) : '无记录'}</option>}
        {sources.map(s=><option value={s} key={s}>{display(s)}</option>)}
      </select></label>
      <label>阶段<select value={active} disabled={!phases.length} onChange={e=>{switchPhase(e.target.value);reset();}}>
        {phases.map(s=><option key={s} value={s}>{describe(s)}</option>)}
      </select></label>
      <label>样本来源<select value={groups.indexOf(current)} disabled={!groups.length}
        onChange={e=>{switchChannel(Number(e.target.value));seek(0);scale(1);}}>
        {groups.map((g,j)=><option key={j} value={j}>{g.label}</option>)}
      </select></label>
      <label>分量索引<select value={dim} disabled={!width} onChange={e=>setFeature(Number(e.target.value))}>
        {Array.from({length:width},(_,j)=><option key={j} value={j}>{j}</option>)}
      </select></label>
    </div>
    {(data.partial || data.dropped || data.audit!=='full' || missing) ?
      <div className={ui.note}>
        {missing ? '没有该端口的实测值。' : data.partial ? '当前仅有界面摘要。' : '当前诊断未保留所有调用。'}
        <button type="button" onClick={openTrace}>去追踪页载入本次报告</button>
        <small> 如报告仍缺失，请开启 full 诊断后重新采集。</small>
      </div> : null}
    {focus && <div className={styles.instrument}>
      {recorded>0 && recorded<total &&
        <p role="note" className={ui.note}>本次调用仅记录 {recorded} / {total} 个样本。未记录的环境或时间步不会出现在选项中。请缩小批次或减少步数后重采。</p>}
      <div className={styles.strip}>
        <button type="button" disabled={stale} title={source}
          onClick={()=>revealPort(row.node,row.port,close,active+' · '+current.axis+' '+focus.x+' · 分量 '+dim+' 取值 '+format(focus.values[dim]))}>定位来源</button>
        <strong>{display(source)}</strong>
        <span>{targets.length ? '→ '+targets.join('，') : '无对应调用的读取记录'}</span>
      </div>
      <div className={styles.strip}>
        <button type="button" aria-pressed={!histogram} onClick={()=>setHistogram(false)}>波形</button>
        <button type="button" aria-pressed={histogram} onClick={()=>setHistogram(true)}>分布</button>
        <small>可见 {visible.length} / {points.length} 个采样点</small>
        <button type="button" disabled={visible.length<=2} onClick={()=>scale(zoom*2)}>放大</button>
        <button type="button" disabled={zoom===1} onClick={()=>scale(zoom/2)}>缩小</button>
      </div>
      {!continuous && <p role="note">时间坐标不连续或重复，按记录顺序展示独立采样点。</p>}
      {numbers.length!==valid.length && <p role="alert">有 {numbers.length-valid.length} 个缺失或非有限数值，图中已留空。</p>}
      {!!valid.length && <div className={styles.plot}>
        <div><small>{histogram ? '频数 '+Math.max(...bins) : format(high)}</small>
          <svg viewBox="0 0 800 180" role="img" aria-label={histogram?'窗口内分量值分布':'分量随'+current.axis+'的变化'}
            onClick={e=>{
              if (histogram) return;
              const box=e.currentTarget.getBoundingClientRect();
              if (box.width>0) seek(start+Math.round(Math.max(0,Math.min(1,((e.clientX-box.left)*800/box.width-16)/768))*(visible.length-1)));
            }} className={histogram?undefined:styles.interactive}>
            {[22,56,90,124,158].map(z=><path key={z} stroke="var(--border-base)" d={'M16 '+z+'H784'} />)}
            {histogram ? bins.map((n,j)=>{
              const w=768/bins.length;
              const h=136*n/Math.max(...bins);
              return <rect key={j} x={16+j*w+w*0.06} width={w*0.88} height={h} y={158-h} rx={3}
                fill="var(--accent)"><title>{format(low+j*(high-low)/bins.length)} 至 {format(low+(j+1)*(high-low)/bins.length)} · {n} 点</title></rect>;
            }) : <>
              <path stroke="var(--text-muted)" strokeDasharray="5 5" d={'M'+x(i-start)+' 12V168'} />
              {numbers.map((v,j)=>Number.isFinite(v) && <g key={j}>
                {continuous && j>0 && Number.isFinite(numbers[j-1]) && <line
                  x1={x(j-1)} x2={x(j)} y1={y(numbers[j-1])} y2={y(v)} stroke="var(--accent)" strokeWidth="2.5"/>}
                <circle cx={x(j)} cy={y(v)} r={i-start===j?6:3} fill="var(--accent)">
                  <title>{current.axis} {visible[j].x} · {format(v)}</title>
                </circle>
              </g>)}
            </>}
          </svg>
          <small>{histogram?'0':format(low)}</small>
        </div>
        <div className={styles.axis}><span>{histogram?format(low):visible[0].x}</span>
          <span>{histogram?'分量值':current.axis}</span><span>{histogram?format(high):visible[visible.length-1].x}</span></div>
      </div>}
      <div className={styles.cursor}>
        <button type="button" disabled={!i} onClick={()=>seek(i-1)}>前一点</button>
        <input type="range" aria-label="示波器游标" min={0} max={points.length-1} value={i} onChange={e=>seek(Number(e.target.value))}/>
        <button type="button" disabled={i===points.length-1} onClick={()=>seek(i+1)}>后一点</button>
        <output>{current.axis} {focus.x} · [{dim}] {format(focus.values[dim])}</output>
      </div>
      <div className={styles.strip}>
        <b>调用 #{row.call??'?'}</b>
        <span>{focus.sample ? describeSample(data,row,focus.sample) : '仅张量前缀，未记录独立样本坐标'}</span>
      </div>
      <dl className={ui.grid}>
        <div><dt>形状 · 类型 · 设备</dt><dd>[{String(row.shape??'?')}] · {String(row.dtype??'?')} · {String(row.device??'?')}</dd></div>
        <div><dt>当前张量范围 · 均值</dt><dd>{format(row.min)} … {format(row.max)} · {format(row.mean)}</dd></div>
        <div><dt>当前采样前缀</dt><dd>{focus.values.map(format).join(' · ')||'未采集'}</dd></div>
      </dl>
    </div>}
    <small>仅展示已记录的分量前缀，横坐标按时间步或调用号计。分布统计当前窗口内所选分量，不能代表完整张量。</small>
  </section>;
}
