import { useMemo, useState } from 'react';
import { useTabStore } from '../../store/tabStore';
import { useUIStore } from '../../store/uiStore';
import { useToastStore } from '../../store/toastStore';
import { nodesBoundingBox } from '../../utils/autoLayout';
import styles from './WindowEditor.module.css';
import ui from './RunResults.module.css';

type Item = Record<string, unknown>;
type Sample = {env:number; time:number; episode?:number; step?:number; values:number[]};
type Row = Item & {
  node:string; port:string; phase:string; version:number; call?:number;
  samples?:Sample[]; values?:number[]; batch_axes?:string[];
};
type Read = { source:string; port:string; target:string; input:string; phase:string; version:number; call:number };
export type CanvasTrace = {
  partial?:boolean; plan:Item[]; counts:Item[]; trace:Row[]; reads?:Read[];
  environment_steps:number; version:number; audit?:string; identity?:Record<string,string>;
  dropped?:number; bytes?:number; limit?:number; offline?:boolean;
};

const identityFields = {batch:'输入批', initial:'初始状态', rng:'随机流'};
export function identityWarnings(a:CanvasTrace,b:CanvasTrace) {
  return Object.entries(identityFields).flatMap(([k,label])=>{
    if (!a.identity?.[k] || !b.identity?.[k]) return [label+'缺少标识'];
    return a.identity[k] === b.identity[k] ? [] : [label+'不一致'];
  });
}
const signature=(row:Row)=>JSON.stringify([row.phase,row.node,row.port,row.version,row.call]);
const slot=(s:Sample)=>[s.env,s.time,s.episode,s.step].join('/');
function inputs(data:CanvasTrace,row:Row) {
  return data.reads?.filter((r)=>r.phase===row.phase && r.target===row.node && r.version===row.version && r.call===row.call) ?? [];
}

export function firstDifference(a:CanvasTrace,b:CanvasTrace) {
  const other=new Map(b.trace.map((row)=>[signature(row),row]));
  for (const row of a.trace) {
    const second=other.get(signature(row));
    if (!second) continue;
    const slots=new Map(second.samples?.map((sample)=>[slot(sample),sample]));
    const pairs=row.samples?.length ? row.samples.map((sample)=>({
      sample, left:sample.values, right:slots.get(slot(sample))?.values,
    })) : [{sample:undefined,left:row.values,right:second.values}];
    for (const {sample,left,right} of pairs) {
      if (!left || !right) continue;
      const index=left.findIndex((x,i)=>i<right.length && x!==right[i]);
      if (index>=0) return {row,sample,index,left:left[index],right:right[index]};
    }
  }
  return undefined;
}

/** Non-executable local comparison. Never import or install a graph from a report. */
async function loadReport(file:File) {
  if (file.size>32*1024*1024) throw Error('报告超过 32 MiB，请缩小诊断范围。');
  const report=JSON.parse(await file.text());
  const c:CanvasTrace=report?.canvas;
  if (typeof report?.run_dir!=='string' || !Array.isArray(c?.trace) ||
      !Array.isArray(c.plan) || !Array.isArray(c.counts) ||
      !c.trace.every((r)=>typeof r?.node==='string' && typeof r.port==='string'
        && typeof r.phase==='string' && Array.isArray(r.values) && r.values.every(Number.isFinite)
        && (!r.samples || Array.isArray(r.samples) && r.samples.every((s)=> Number.isFinite(s?.env)
          && Number.isFinite(s?.time) && Array.isArray(s?.values) && s.values.every(Number.isFinite)))) ||
      (c.reads && (!Array.isArray(c.reads) || !c.reads.every((r)=>typeof r?.source==='string' && typeof r.target==='string'))))
    throw Error('请选择包含 canvas 实测记录的 report.json。');
  return { data:c, run:report.run_dir };
}

/** Nodes inside a block use the instance path, never the shared definition id. */
export function revealPort(path:string,port:string,close:()=>void,evidence?:string) {
  const store=useTabStore.getState();
  const parts=path.split('/');
  const id=parts.pop()!;
  close();
  for (const part of parts) {
    if (!store.enterSubgraph(part)) {
      useToastStore.getState().addToast('未找到子图实例 '+part+'，请检查画布版本。','warning');
      return;
    }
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

function Filter({label, options, value, change}:{
  label:string; options:Array<string|number>;value:string;change:(v:string)=>void;
}) {
  return <label>{label} <select aria-label={label} value={value} onChange={(e)=>change(e.target.value)}>
    <option value="">全部</option>
    {[...new Set(options)].map((n)=><option key={n} value={n}>{n}</option>)}
  </select></label>;
}

const equal=(actual:string|number|undefined,wanted:string)=>wanted==='' || String(actual)===wanted;
const describe=(s:Sample)=>'环境 '+s.env+' · 时间 '+s.time+' · 回合 '+(s.episode??'未知')+' · 步 '+(s.step??'未知');
const text=(values?:number[])=>values?.map((v)=>Number(v.toPrecision(7))).join(' · ') || '未采集';

export function TraceExplorer({canvas,run,stale,close,display}:{
  canvas:CanvasTrace;run:string;stale:boolean;close:()=>void;display:(s:string)=>string;
}) {
  const [loaded,setLoaded]=useState<CanvasTrace>();
  const [ref,setRef]=useState<{run:string;data:CanvasTrace}>();
  const [error,warn]=useState('');
  const [phase,setPhase]=useState('');
  const [version,setVersion]=useState('');
  const [env,setEnv]=useState('');
  const [time,setTime]=useState('');
  const [query,setQuery]=useState('');
  const data=loaded ?? canvas;
  const compare=useMemo(()=>ref && firstDifference(data,ref.data),[ref,data]);
  const issues=ref?identityWarnings(data,ref.data):[];
  const available=data.trace.flatMap((r)=>r.samples ?? []);
  const matching=data.trace.filter((row)=>equal(row.phase,phase) && equal(row.version,version)
    && display(row.node+'.'+row.port).toLowerCase().includes(query.toLowerCase()))
    .flatMap((row)=>{
      const samples=row.samples?.filter((s)=>equal(s.env,env)&&equal(s.time,time));
      if (!samples?.length) return env||time?[]:[{row,sample:undefined as Sample|undefined}];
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
      warn('');
      if (!current) setRef(undefined);
      try {
        const record=await loadReport(file);
        if (!current) setRef(record);
        else if (record.run!==run || identityWarnings(data,record.data).some((x)=>x.endsWith('不一致')))
          warn('运行标识不符。请用“对比另一次运行”载入另一份报告。');
        else setLoaded(record.data);
      } catch (e) {warn(String(e));}
    }}/></label>;

  return <section>
    <p>诊断 {data.audit??'旧格式'} · {data.offline?'固定批':'在线'} · 已写梯度 {data.bytes??'未知'} B · 最多 {data.limit??'未知'} 次更新 · 丢弃 {data.dropped??'未知'} 条</p>
    {(data.audit!=='full'||data.partial||!!data.dropped)&&<p role="note">证据不足，无法完整核验。请启用 full 并从结果目录选择本次 report.json。</p>}
    <div className={styles.bar}>{pick(true)}{pick(false)}</div>
    {error&&<p role="alert">{error}</p>}
    {ref&&<article className={ui.compare}>
      <strong>本次 → 参考 {ref.run.split('/').pop()}</strong>
      <p>{issues.length?'注意，'+issues.join('，')+'，不能据此归因。':'输入批、初始状态与随机流标识一致。'}</p>
      {compare?<><b>可对齐记录中的首次数值分歧 </b>{jump(compare.row.node,compare.row.port,compare.row.phase+' · v'+compare.row.version+' · 索引 ['+compare.index+'] · 本次 '+compare.left+' · 参考 '+compare.right)}
        <div>{compare.row.phase} · 参数版本 {compare.row.version} · 调用 {compare.row.call} · {compare.sample?describe(compare.sample):'聚合或无样本坐标'}</div>
        <div>局部展平索引 [{compare.index}] · 本次 {compare.left} → 参考 {compare.right}</div>
        <div>本次来源 {sources(data,compare.row)}</div><div>参考来源 {sources(ref.data,compare.row)}</div>
      </>:<p>可对齐的已采集值未发现差异。未采集、缺失或不同调用不作相等判定。</p>}
    </article>}
    <p>按实际调用筛选。版本为参数写入计数，调用从 1 开始。色彩仅标记焦点，实测读取与梯度分开显示。</p>
    <div className={styles.bar}>
      <Filter label="阶段" options={data.trace.map((r)=>r.phase)} value={phase} change={setPhase}/>
      <Filter label="参数版本" options={data.trace.map((r)=>r.version)} value={version} change={setVersion}/>
      <Filter label="环境号" options={available.map((r)=>r.env)} value={env} change={setEnv}/>
      <Filter label="时间索引" options={available.map((r)=>r.time)} value={time} change={setTime}/>
      <input type="search" value={query} aria-label="筛选实例或端口" placeholder="筛选实例或端口" onChange={(e)=>setQuery(e.target.value)}/>
    </div>
    <small>显示前 100 条，共 {matching.length} 条。值为已采集前缀，范围按当前完整张量计算。点击端口定位。</small>
    <div className={ui.table+' '+ui.trace}>
      <table><thead><tr><th>阶段 / 版本 / 调用</th><th>实测输出</th><th>实际读入 → 目标</th><th>采样位置与轴</th><th>实测值与范围</th></tr></thead>
      <tbody>{matching.slice(0,100).map(({row,sample},i)=>
        <tr key={i}>
          <td>{row.phase} / {row.version} / {row.call??'未知'}</td>
          <td>{jump(row.node,row.port,row.phase+' · v'+row.version+' · '+(sample?describe(sample):'聚合')+' · 实测 '+text(sample?.values??row.values))}<div>{String(row.dtype??'')} · {String(row.device??'')}</div></td>
          <td>{inputs(data,row).map((r,j)=><div key={j}>{jump(r.source,r.port)} → {r.input}</div>)}
          {!inputs(data,row).length&&'无上游读取记录'}</td>
          <td>{sample?describe(sample):'聚合或无样本坐标'}<div>{String(row.key??'')} {String(row.position??'')} {String(row.batch_axes??'')} [{String(row.shape??'')}]</div></td>
          <td>{text(sample?.values??row.values)}<div>[{String(row.min)}, {String(row.max)}]</div></td>
        </tr>
      )}</tbody></table>
    </div>
  </section>;
}
