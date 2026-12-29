import { runProblem, useRunOption } from './runText';
import { useMemo, useState } from 'react';
import { openInstance } from './GradientMap';
import { useTabStore } from '../../store/tabStore';
import { useUIStore } from '../../store/uiStore';
import { useToastStore } from '../../store/toastStore';
import { nodesBoundingBox } from '../../utils/autoLayout';
import ui from './RunResults.module.css';

type Item = Record<string, unknown>;
type Sample = {
  env?:number|null; time?:number|null; episode?:number|null; step?:number|null; values:number[];
  sample_index?:number|null; replay_index?:number|null; behavior_version?:number|null;
};
type Row = Item & {
  node:string; port:string; phase:string; version:number; version_before?:number; call?:number;
  layer?:number; time?:number; samples?:Sample[]; values?:number[]; batch_axes?:string[];
};
type Read = {
  source:string; port:string; target:string; input:string; phase:string; version:number; call:number;
  target_phase?:string; source_call?:number|null;
};
export type CanvasTrace = {
  intent?:'compare'|'forward'|'backward'|'sandbox'|'train'|'preview'|'eval'|'transfer_preview'; actor_goal?:boolean; critic_goal?:boolean;
  graph_id?:string; partial?:boolean; plan:Item[]; counts:Item[]; trace:Row[]; reads?:Read[];
  environment_steps:number; version:number; audit?:string; identity?:Record<string,string>;
  dropped?:number; bytes?:number; limit?:number; offline?:boolean; trace_schema?:number;
};

const identityFields = {batch:'输入批', initial:'初始状态', rng:'随机流'};
export function identityWarnings(a:CanvasTrace,b:CanvasTrace) {
  return Object.entries(identityFields).flatMap(([k,label])=>{
    if (!a.identity?.[k] || !b.identity?.[k]) return [label+'缺少标识'];
    return a.identity[k] === b.identity[k] ? [] : [label+'不一致'];
  });
}

const signature=(row:Row)=>JSON.stringify([row.phase,row.node,row.port,row.version,row.call]);
const replay=(r:Row)=>r.batch_axes?.[0]==='replay_index';
const sequence=(r:Row)=>replay(r) && r.batch_axes?.[1]==='time';
const timeIndex=(r:Row,s:Sample)=>!replay(r)||sequence(r)?s.time:null;
const legacyReplay=(data:CanvasTrace,r:Row)=>replay(r) && (data.trace_schema??1)<2;
const environment=(data:CanvasTrace,r:Row,s:Sample)=>legacyReplay(data,r)?undefined:s.env;
const sampleIndex=(data:CanvasTrace,r:Row,s:Sample)=>legacyReplay(data,r)?s.env:s.sample_index;
const slot=(data:CanvasTrace,r:Row,s:Sample)=>JSON.stringify([
  environment(data,r,s),sampleIndex(data,r,s),timeIndex(r,s),s.episode,s.step,s.replay_index,s.behavior_version,
]);
export function describeSample(data:CanvasTrace,r:Row,s:Sample) {
  const fields=['环境 '+(environment(data,r,s)??'未知'),'回合 '+(s.episode??'—'),'步 '+(s.step??'—')];
  if (replay(r)) {
    if (sequence(r)) fields.unshift('窗内 t='+(s.time??'—'));
    fields.unshift((sequence(r)?'回放窗口 ':'回放行 ')+(sampleIndex(data,r,s)??'—'),'槽位 '+(s.replay_index??'—'));
    fields.push('采集版本 '+(s.behavior_version??'—'));
  } else fields.splice(1,0,'时间 '+(s.time??'—'));
  return fields.join(' · ');
}
function inputs(data:CanvasTrace,row:Row) {
  // An optimizer consumes loss at the pre-step version; its output names the post-step version.
  return data.reads?.filter((r)=>(r.target_phase??r.phase)===row.phase && r.target===row.node
    && r.call===row.call && r.version===(row.version_before??row.version)) ?? [];
}

type Difference = {
  kind:'structure'|'insufficient'|'value'; reason:string; row?:Row; sample?:Sample;
  index?:number; left?:number; right?:number; referenceOnly?:boolean;
};
function evidenceGap(data:CanvasTrace) {
  if (!data.trace.length) return '没有输出记录';
  if (data.audit!=='full') return '未开启 full';
  if (data.partial) return '仅载入了结果摘要';
  if (data.dropped) return '有记录未保留';
  if (!data.reads || (!data.reads.length && data.plan.length>1)) return '没有读取记录';
  if (data.trace.some(r=>!Number.isInteger(r.call)||Number(r.call)<1)) return '输出调用号缺失或无效';
  if (data.reads.some(r=>!Number.isInteger(r.call)||r.call<1)) return '读取调用号缺失或无效';
  if (data.trace.some(r=>legacyReplay(data,r))) return '旧格式回放缺少来源环境和槽位';
  if (data.trace.some(r=>replay(r) && r.samples?.some(s=>s.env==null||s.replay_index==null||s.sample_index==null)))
    return '回放来源缺少环境或采样坐标';
  return '';
}

// Keep structural and numerical differences separate. A user may intentionally
// add a detach node and still need the first changed value on a shared port.
export function compareTraces(a:CanvasTrace,b:CanvasTrace) {
  let structure:Difference|undefined, value:Difference|undefined;
  let compared=0;
  const missing=[evidenceGap(a),evidenceGap(b)].map((s,i)=>s?(i?'参考':'本次')+s:'').filter(Boolean);
  let insufficient:Difference|undefined=missing.length?{kind:'insufficient',reason:missing.join('，')}:undefined;
  const note=(reason:string,row?:Row,sample?:Sample,referenceOnly=false)=>{
    structure ??= {kind:'structure',reason,row,sample,referenceOnly};
  };
  function values(row:Row,left?:number[],right?:number[],sample?:Sample) {
    if (!left?.length || !right?.length) {
      if (left?.length!==right?.length) note('一侧缺少采集值',row,sample);
      if (sample || !row.samples?.length) insufficient ??= {kind:'insufficient',reason:'未记录可比较的值',row,sample};
      return;
    }
    if (left.length!==right.length) note('采集长度不同 · 本次 '+left.length+' / 参考 '+right.length,row,sample);
    const n=Math.min(left.length,right.length);
    compared+=n;
    for (let i=0;i<n&&!value;i++) if (left[i]!==right[i])
      value={kind:'value',reason:'采集值',row,sample,index:i,left:left[i],right:right[i]};
  }
  const other=new Map(b.trace.map((row)=>[signature(row),row]));
  const seen=new Set<string>();
  if (other.size!==b.trace.length) note('参考报告的调用与输出端口重复');
  for (const row of a.trace) {
    const key=signature(row);
    if (seen.has(key)) note('本次报告的调用与输出端口重复',row);
    seen.add(key);
    const second=other.get(key);
    if (!second) {note('参考缺少此调用或输出端口',row);continue;}
    other.delete(key);
    for (const k of ['shape','dtype','batch_axes','key','position','grad','op','version_before','time','layer']) {
      if (JSON.stringify(row[k])!==JSON.stringify(second[k])) note(k+' 不同 · 本次 '+String(row[k]??'—')+' / 参考 '+String(second[k]??'—'),row);
    }
    const slots=new Map(second.samples?.map(s=>[slot(b,second,s),s]));
    if (slots.size!==(second.samples?.length??0)) note('参考报告中样本坐标重复',row);
    for (const sample of row.samples??[]) {
      const id=slot(a,row,sample);
      const match=slots.get(id);
      if (!match) {note('参考缺少此样本，或本次样本坐标重复',row,sample);continue;}
      slots.delete(id);
      values(row,sample.values,match.values,sample);
    }
    if (slots.size) note('本次缺少此样本',second,slots.values().next().value,true);
    // The tensor prefix can include entries outside the per-sample preview.
    values(row,row.values,second.values);
    for (const k of ['min','max','mean']) {
      const x=row[k], y=second[k];
      if (typeof x==='number' && typeof y==='number') {
        if (x!==y) value ??= {kind:'value',reason:'张量 '+k,row,left:x,right:y};
      } else if (x!==y) note('一侧缺少 '+k+' 统计',row);
    }
  }
  if (other.size) note('本次缺少此调用或输出端口',other.values().next().value,undefined,true);
  const counts=(c:CanvasTrace)=>c.counts.map(v=>JSON.stringify([v.phase,v.node,v.calls])).sort();
  if (JSON.stringify(counts(a))!==JSON.stringify(counts(b))) note('阶段或节点的调用次数不同');
  // Match the complete multiset of reads, including repeated reads of one source.
  const readKey=(r:Read)=>JSON.stringify([r.phase,r.target_phase,r.version,r.call,r.source,r.source_call,r.port,r.target,r.input]);
  const reads=new Map<string,number>();
  for (const r of b.reads??[]) reads.set(readKey(r),(reads.get(readKey(r))??0)+1);
  for (const r of a.reads??[]) {
    const key=readKey(r);
    const n=reads.get(key)??0;
    if (!n) note('参考缺少读取 '+r.source+'.'+r.port+' → '+r.target+'.'+r.input+' · '+r.phase+' #'+r.call);
    else if (n===1) reads.delete(key);
    else reads.set(key,n-1);
  }
  if (reads.size) note('本次缺少参考报告中的上游读取');
  if (!compared) insufficient ??= {kind:'insufficient',reason:'没有可对齐的采集值'};
  return {structure,value,insufficient,compared};
}

export function firstDifference(a:CanvasTrace,b:CanvasTrace) {
  const result=compareTraces(a,b);
  return result.structure??result.value??result.insufficient;
}

/** Non-executable local comparison. Never import or install a graph from a report. */
async function loadReport(file:File) {
  if (file.size>32*1024*1024) throw Error('报告超过 32 MiB，请缩小诊断范围。');
  const report=JSON.parse(await file.text());
  const c:CanvasTrace=report?.canvas;
  const coordinate=(x:unknown)=>x==null||Number.isSafeInteger(x);
  if (typeof report?.run_dir!=='string' || !Array.isArray(c?.trace) ||
      !Array.isArray(c.plan) || !Array.isArray(c.counts) ||
      !c.counts.every(x=>typeof x?.phase==='string' && typeof x.node==='string' && Number.isSafeInteger(x.calls)) ||
      (c.audit!=null && typeof c.audit!=='string') ||
      !c.trace.every((r)=>typeof r?.node==='string' && typeof r.port==='string'
        && typeof r.phase==='string' && Number.isSafeInteger(r.version) && coordinate(r.call) && coordinate(r.version_before) && coordinate(r.time) && coordinate(r.layer)
        && Array.isArray(r.values) && r.values.length<=256 && r.values.every(Number.isFinite)
        && (!r.samples || Array.isArray(r.samples) && r.samples.every((s)=>Array.isArray(s?.values)
          && s.values.length<=256 && s.values.every(Number.isFinite) && [s.env,s.time,s.step,s.episode,s.sample_index,s.replay_index,s.behavior_version].every(coordinate)))) ||
      (c.reads && (!Array.isArray(c.reads) || !c.reads.every((r)=>typeof r?.source==='string' && typeof r.target==='string'
        && typeof r.input==='string' && typeof r.port==='string' && coordinate(r.source_call) && coordinate(r.call)))))
    throw Error('请选择包含 canvas 实测记录的 report.json。');
  return { data:c, run:report.run_dir, history:report.history as unknown };
}

/** Nodes inside a block use the instance path, never the shared definition id. */
export function revealPort(path:string,port:string,close:()=>void,evidence?:string) {
  const store=useTabStore.getState();
  const parts=path.split('/');
  const id=parts.pop()!;
  close();
  if (!openInstance(parts)) {
    useToastStore.getState().addToast('未找到子图实例 '+path+'，请检查画布版本。','warning');
    return;
  }
  const {nodes,id:tabId}=store.getActiveTab();
  const node=nodes.find((n)=>n.id===id);
  if (!node) {
    useToastStore.getState().addToast('未找到 '+path+'，请检查画布版本。','warning');
    return;
  }
  store.selectNodeExclusively(null);
  store.selectNodeExclusively(id);
  const box=nodesBoundingBox([node]);
  if (box) useUIStore.getState().requestLayoutFit(tabId,box);
  store.openNodeDetail(id,{tab:'stats',port,evidence});
}

function Filter({label, options, value, change, phase = false}:{
  label:string; options:Array<string|number>;phase?:boolean;value:string;change:(v:string)=>void;
}) {
  const describe = useRunOption();
  return <label>{label} <select aria-label={label} value={value} onChange={(e)=>change(e.target.value)}>
    <option value="">全部</option>
    {[...new Set(options)].map((n)=><option key={n} value={n}>{phase ? describe(String(n)) : n}</option>)}
  </select></label>;
}

const equal=(actual:string|number|null|undefined,wanted:string)=>wanted==='' || String(actual)===wanted;
const text=(values?:number[])=>values?.map((v)=>Number(v.toPrecision(7))).join(' · ') || '未采集';
const numberOnly=(v:number|null|undefined):v is number=>typeof v==='number';
const pageSize=50;

export function TraceExplorer({canvas,run,stale,close,display,onHistory,onExplore}:{
  canvas:CanvasTrace;run:string;stale:boolean;close:()=>void;display:(s:string)=>string;
  onHistory?:(history:unknown,trace:CanvasTrace,trusted:boolean)=>void;
  onExplore?:(port:string,phase:string)=>void;
}) {
  const [loaded,setLoaded]=useState<CanvasTrace>();
  const [ref,setRef]=useState<{run:string;data:CanvasTrace}>();
  const [error,warn]=useState('');
  const [phase,setPhase]=useState('');
  const [version,setVersion]=useState('');
  const [env,setEnv]=useState('');
  const [time,setTime]=useState('');
  const [slotFilter,setSlot]=useState('');
  const [query,setQuery]=useState('');
  const [offset,page]=useState(0);
  const reset=()=>{setPhase('');setVersion('');setEnv('');setTime('');setSlot('');setQuery('');page(0);};
  const data=loaded ?? canvas;
  const compare=useMemo(()=>ref && compareTraces(data,ref.data),[ref,data]);
  const issues=ref?identityWarnings(data,ref.data):[];
  const gap=evidenceGap(data);
  const hasWindows=data.trace.some(sequence);
  const {environments,times,slots}=useMemo(()=>{
    const samples=data.trace.flatMap(row=>(row.samples??[]).map(s=>({
      env:environment(data,row,s),time:timeIndex(row,s),slot:replay(row)?s.replay_index:null,
    })));
    return {
      environments:samples.map(s=>s.env).filter(numberOnly),times:samples.map(s=>s.time).filter(numberOnly),
      slots:samples.map(s=>s.slot).filter(numberOnly),
    };
  },[data]);
  const search=query.trim().toLowerCase();
  const matching=data.trace.filter((row)=>equal(row.phase,phase) && equal(row.version,version)
    && [display(row.node+'.'+row.port),row.node,row.op,row.key].join(' ').toLowerCase().includes(search))
    .flatMap((row)=>{
      const samples=row.samples?.filter(s=>equal(environment(data,row,s),env)
        && equal(timeIndex(row,s),time) && equal(replay(row)?s.replay_index:null,slotFilter));
      if (!samples?.length) return env||time||slotFilter?[]:[{row,sample:undefined as Sample|undefined}];
      return samples.map((sample)=>({row,sample}));
    });
  const jump=(node:string,port:string,evidence?:string)=><button type="button" disabled={stale}
      title={node+'.'+port} onClick={()=>revealPort(node,port,close,evidence)}>{display(node+'.'+port)}</button>;
  const sources=(c:CanvasTrace,row:Row)=>inputs(c,row).map((r)=>
    display(r.source+'.'+r.port)+' → '+r.input).join('，')||'无上游读取记录';
  const pick=(current:boolean)=><label>{current?'载入本次完整报告':'对比另一次运行'}
    <input type="file" accept=".json" onChange={async(e)=>{
      const file=e.target.files?.[0];
      if (!file) return;
      e.target.value='';
      warn('');
      if (!current) setRef(undefined);
      try {
        const record=await loadReport(file);
        if (!current) setRef({run:record.run,data:record.data});
        else if (record.run!==run || record.data.version!==canvas.version
          || (canvas.graph_id && record.data.graph_id!==canvas.graph_id)
          || identityWarnings(canvas,record.data).some((x)=>x.endsWith('不一致')))
          warn('运行标识不符。请用“对比另一次运行”载入另一份报告。');
        else {
          setLoaded(record.data);
          reset();
          // An in-run history is useful even for summary runs without an
          // initial checkpoint. Keep strict identity requirements for overlays.
          onHistory?.(record.history,record.data,!identityWarnings(canvas,record.data).length);
        }
      } catch (e) {warn('无法读取追踪报告。' + runProblem(e));}
    }}/></label>;
  const diff=compare?.value;
  const change=compare?.structure;
  const start=Math.min(offset,Math.max(0,Math.floor((matching.length-1)/pageSize)*pageSize));
  const end=Math.min(start+pageSize,matching.length);
  const pagination=<div className={ui.paging}>
    <span role="status">{matching.length?('第 '+(start+1)+'–'+end+' 条，共 '+matching.length+' 条'):'未找到记录'}</span>
    <button type="button" disabled={!start} onClick={()=>page(start-pageSize)}>上一页</button>
    <button type="button" disabled={end>=matching.length} onClick={()=>page(end)}>下一页</button>
  </div>;

  return <section>
    <div className={ui.overview}>
      <strong>{loaded?'本次报告已载入':data.partial?'摘要预览':'当前记录'}</strong>
      <span>输出 {data.trace.length} 条</span><span>读取 {data.reads?.length??'未知'} 条</span>
      <span>参数版本 {String(data.version)}</span>
      <span>梯度文件 {data.bytes==null?'未知':(Number(data.bytes)/1048576).toFixed(2)+' MiB'}</span>
      <span>诊断上限 {String(data.limit??'未知')} 次更新 · 丢弃 {String(data.dropped??'未知')} 条</span>
    </div>
    {gap&&<p role="note" className={ui.note}>证据不足，无法完整核验。{gap}。{data.partial?'请从结果目录载入本次 report.json。':'请检查采集范围，并用新版 full 模式复测。'}</p>}
    <div className={ui.files}>{pick(true)}{pick(false)}</div>
    <small>本地只读比较 report.json，不会执行、导入或改写画布。仅对齐已记录的样本和张量前缀。</small>
    {error&&<p role="alert">{error}</p>}
    {ref&&compare&&<article className={ui.compare} aria-live="polite">
      <div className={ui.paging}><strong>本次 → 参考 {ref.run.split('/').pop()}</strong>
        <button type="button" onClick={()=>setRef(undefined)}>移除参考</button>
      </div>
      <p>{issues.length?'注意，'+issues.join('，')+'，不能据此归因。':'输入批、初始状态与随机流标识一致。'}</p>
      {compare.insufficient&&<p className={ui.note}>证据不足 · {compare.insufficient.reason}</p>}
      {change&&<div className={ui.note}>
        <strong>结构差异 · {change.reason}</strong>
        {change.row&&<div>{change.referenceOnly?display(change.row.node+'.'+change.row.port):jump(change.row.node,change.row.port,change.reason)}
          {' · '}{change.row.phase} · v{change.row.version} · 调用 {change.row.call??'—'}
          {change.sample&&' · '+describeSample(change.referenceOnly?ref.data:data,change.row,change.sample)}
        </div>}
      </div>}
      {diff?.row?<><b>可对齐记录中的首次数值分歧 </b>{jump(diff.row.node,diff.row.port,diff.row.phase+' · v'+diff.row.version+' · '+(diff.index==null?diff.reason:'索引 ['+diff.index+']')+' · 本次 '+diff.left+' · 参考 '+diff.right)}
        <div>{diff.row.phase} · 参数版本 {diff.row.version} · 调用 {diff.row.call??'—'} · {diff.sample?describeSample(data,diff.row,diff.sample):'张量摘要'}</div>
        <div>{diff.index==null?diff.reason:'局部展平索引 ['+diff.index+']'} · 本次 {diff.left} → 参考 {diff.right}</div>
        <div>本次来源 {sources(data,diff.row)}</div><div>参考来源 {sources(ref.data,diff.row)}</div>
      </>:compare.compared>0&&<p>可对齐的已采集值未发现差异。无法据此判定全部张量相等。</p>}
    </article>}
    <div className={ui.filters} onChange={()=>page(0)}>
      <Filter phase label="阶段" options={data.trace.map((r)=>r.phase)} value={phase} change={setPhase}/>
      <Filter label="参数版本" options={data.trace.map((r)=>r.version)} value={version} change={setVersion}/>
      <Filter label="环境号" options={environments} value={env} change={setEnv}/>
      <Filter label="时间索引" options={times} value={time} change={s=>{setTime(s);if(s&&!hasWindows)setSlot('');}}/>
      {!!slots.length&&<Filter label="回放槽位" options={slots} value={slotFilter} change={s=>{setSlot(s);if(s&&!hasWindows)setTime('');}}/>}
      <input type="search" value={query} aria-label="筛选实例或端口" placeholder="查找实例、端口、算子或字段" onChange={(e)=>setQuery(e.target.value)}/>
      <button type="button" onClick={reset}>清除筛选</button>
    </div>
    {pagination}
    <small>调用从 1 开始。点击端口定位。范围来自完整张量，数值仅为采集前缀。回放行是批内位置，槽位是缓冲区索引。</small>
    {!matching.length?<p role="note">{data.trace.length?'请清除筛选或载入完整报告。':'没有输出可展示。请启用诊断，再运行一次。'}</p>:
    <div key={start} className={ui.table+' '+ui.trace} tabIndex={0} role="region" aria-label="实际调用与输入输出">
      <table><thead><tr><th>阶段 / 版本 / 调用</th><th>实测输出</th><th>实际读入 → 目标</th><th>采样位置与轴</th><th>实测值与范围</th></tr></thead>
      <tbody>{matching.slice(start,end).map(({row,sample},i)=>{
        const reads=inputs(data,row);
        return <tr key={i}>
          <td>{row.phase} / {row.version_before!=null?row.version_before+' → ':''}{row.version} / {row.call??'未知'}
            {row.layer!=null&&<div>层 {row.layer}</div>}{row.time!=null&&<div>t={row.time}</div>}</td>
          <td>{jump(row.node,row.port,row.phase+' · v'+row.version+' · '+(sample?describeSample(data,row,sample):'聚合')+' · 实测 '+text(sample?.values??row.values))}
            {onExplore&&<button type="button" onClick={()=>onExplore(row.node+'.'+row.port,row.phase)}>看波形</button>}
            <div>{String(row.dtype??'')} · {String(row.device??'')}</div></td>
          <td>{reads.map((r,j)=><div key={j}>{jump(r.source,r.port)}{r.source_call!=null?' #'+r.source_call:''} → {r.input}</div>)}
          {!reads.length&&'无上游读取记录'}</td>
          <td>{sample?describeSample(data,row,sample):'聚合或无样本坐标'}<div>{String(row.key??'')} {String(row.position??'')} {String(row.batch_axes??'')} [{String(row.shape??'')}]</div></td>
          <td>{text(sample?.values??row.values)}<div>[{typeof row.min==='number'?text([row.min]):'—'}, {typeof row.max==='number'?text([row.max]):'—'}]</div></td>
        </tr>;
      })}</tbody></table>
    </div>}
  </section>;
}
