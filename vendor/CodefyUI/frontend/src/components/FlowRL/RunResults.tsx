import { environmentCatalog } from '../../utils/environmentCatalog';
import { EnvironmentData } from './EnvironmentData';
import { runProblem, useReportField, useRunOption } from './runText';
import { SignalScope } from './SignalScope';
import { instance, paintGradients } from './GradientMap';
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { fetchOutput } from '../../api/executionOutputs';
import { useTabStore } from '../../store/tabStore';
import { useToastStore } from '../../store/toastStore';
import { TraceExplorer, revealPort, type CanvasTrace } from './TraceExplorer';
import { runVersion } from '../../utils/flowrlRun';
import { environmentName, RunSetup, upstream } from './RunSetup';
import { keyOf } from '../InspectorPanel/PortGroup';
import { usePortMedia } from '../InspectorPanel/portCaptures';
import styles from './WindowEditor.module.css';
import ui from './RunResults.module.css';

type RecordValue = Record<string, unknown>;
type Stats = Record<string, number>;
type EdgeGradient={source:string; target:string; layer?:number; time?:number; call?:number; source_call?:number; state?:string|null; norm?:number|null};
interface UpdateStep extends RecordValue {
  edge_gradients?:EdgeGradient[];
  epoch?:number; minibatch?:number; ratio_error?:number; skipped?:boolean;
  env_ids?:number[]; time_steps?:number; ordered?:boolean;
  conflicts?:{left:string;right:string;module:string;cosine:number}[];
  edge_gradients_partial?:boolean;
  id:string;
  order?:string[];
  version:number;
  loss:number;
  norm?:number;
  clipped?:number;
  paths?:Record<string,Stats>;
  components?:{group?:string;final?:boolean;source:string;target:string;label:string;weight:number;raw:number;contribution:number}[];
  status?:Record<string,string>;
  learning_rates?:number[];
  delta:Stats;
  terms:Stats;
  action_grad:number;
  real_steps:number;
}
interface Run {
  environment?: unknown;
  mode: string;
  checkpoint: string;
  run_dir: string;
  distribution: string;
  trainable: number;
  restored_update: number;
  restore?: RecordValue;
  hardware: RecordValue;
  physics: RecordValue;
  process_peak_cuda_mib?: number;
  bindings: { image?: RecordValue; observation: RecordValue };
  transitions: RecordValue[];
  evaluation: RecordValue;
  evaluation_image?: string;
  canvas?: CanvasTrace;
  engine?: string;
  last_update?: {
    update: number;
    loss: number | null;
    ratio_error: number;
    grad_norm: number;
    grad_clip: number;
    optimizer_unique: boolean;
    sample_seconds: number;
    update_seconds: number;
    sequence_check?: Stats;
    steps?: UpdateStep[];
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

function Grid({ entries, fromReport = false }: { entries: RecordValue; fromReport?: boolean }) {
  const field = useReportField();
  return (
    <dl className={ui.grid}>
      {Object.entries(entries).map(([k, v]) => (
        <div key={k}>
          <dt>{fromReport ? field(k) : k}</dt>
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

type LocationProps={display:(s:string)=>string; stale:boolean; close:()=>void};
const statusLabel=(e:EdgeGradient)=>{
  if (e.state==='无路径'||e.state==='无需梯度') return e.state;
  if (!e.state||e.norm==null||!Number.isFinite(e.norm)) return '未采集';
  return e.norm===0?'零梯度':'已求导';
};

function EdgeGradients({step,display,stale,close}:{step:UpdateStep}&LocationProps) {
  const [state,filter]=useState('');
  const [search,query]=useState('');
  const [prefix,setPrefix]=useState('*');
  const [layer,setLayer]=useState('');
  const [time,setTime]=useState('');
  const [call,setCall]=useState('');
  const edges=step.edge_gradients??[];
  if (!edges.length) return <p className={ui.note}>未采集边梯度。请使用新版 full 诊断并确认当前更新在记录上限内。</p>;
  const counts=new Map<string,number>();
  let peak=0;
  for (const edge of edges) {
    if (statusLabel(edge)==='已求导') peak=Math.max(peak,edge.norm!);
  }
  const instances=[...new Set(edges.map(e=>instance(e.source)).filter(Boolean))];
  const selected=edges.filter(e=>(prefix==='*'||(instance(e.source)===prefix && instance(e.target)===prefix))
    && (!layer||String(e.layer)===layer) && (!time||String(e.time)===time) && (!call||String(e.call)===call));
  for(const edge of selected) {
    const key=statusLabel(edge);
    counts.set(key,(counts.get(key)??0)+1);
  }
  const chooser=(field:'layer'|'time'|'call',label:string,value:string,change:(v:string)=>void)=>{
    const values=[...new Set(edges.flatMap(e=>e[field]==null?[]:[e[field]]))].sort((a,b)=>a-b);
    return values.length>0 && <label>{label}<select value={value} onChange={e=>change(e.target.value)}>
      <option value="">全部</option>
      {values.map(n=><option key={n}>{n}</option>)}
    </select></label>;
  };
  const visible=selected.filter(e=>(!state||state===statusLabel(e))
    && [display(e.source),display(e.target),e.source,e.target].join(' ').toLowerCase().includes(search.trim().toLowerCase()));
  const locate=(path:string,edge:EdgeGradient)=>{
    const [node,port='']=path.split('.');
    const evidence=display(edge.source)+' → '+display(edge.target)+' · '+statusLabel(edge)
      +(Number.isFinite(edge.norm)?' · L₂ '+show(edge.norm):'');
    return <button type="button" disabled={stale} title={path}
      onClick={()=>revealPort(node,port,close,evidence)}>{display(path)}</button>;
  };
  const repeated=edges.some(e=>e.layer!=null||e.time!=null)
    || new Set(edges.map(e=>JSON.stringify([e.source,e.target]))).size!==edges.length;
  const scope=[prefix!=='*' && prefix,layer && '层 '+layer,time && 't='+time,call && '#'+call].filter(Boolean).join(' · ');
  return <details className={ui.edges} open>
    <summary>连线梯度 · 已记录 {edges.length} 条{step.edge_gradients_partial?' · 部分采样':''}</summary>
    <small>箭头表示前向连线。条长按同一次总反传、裁剪前的最大 L₂ 归一化。无路径表示反传未到达，零梯度表示已经测得 0。</small>
    {(instances.length>0 || repeated) && <>
      <div className={ui.edgeTools}>
        {!!instances.length&&<label>子图实例<select value={prefix} onChange={e=>{setPrefix(e.target.value);setCall('');setTime('');setLayer('');}}>
          <option value="*">全部记录 · 显示主图</option>
          <option value="">仅主图</option>
          {instances.map(path=><option key={path} value={path}>{display(path.slice(0,-1))}</option>)}
        </select></label>}
        {chooser('layer','网络层',layer,setLayer)}
        {chooser('time','时间步',time,setTime)}
        {chooser('call','目标调用',call,setCall)}
      </div>
      <small>请选择实例和时间位置。层与时间步从 0 开始。重复测量无法唯一定位时，连线不着色。</small>
    </>}
    <div className={ui.edgeTools}>
      <button type="button" disabled={stale||!selected.length} onClick={()=>{
        if (paintGradients(selected, [display(step.id)+' · v'+step.version,scope].filter(Boolean).join(' · '),prefix==='*'?'':prefix)) close();
        else useToastStore.getState().addToast('没有唯一匹配的连线。请检查图版本、子图实例和调用位置。');
      }}>在画布显示梯度</button>
      <button type="button" aria-pressed={!state} onClick={()=>filter('')}>全部 {selected.length}</button>
      {[...counts].map(([key,count])=><button type="button" key={key}
        aria-pressed={state===key} onClick={()=>filter(state===key?'':key)}>{key} {count}</button>)}
      <input type="search" aria-label="筛选梯度连线" placeholder="查找节点或端口" value={search} onChange={e=>query(e.target.value)}/>
    </div>
    {!visible.length?<p role="status">没有匹配的连线。请调整搜索或状态。</p>:
      <div className={ui.table+' '+ui.edgeTable} tabIndex={0} role="region" aria-label="总损失的边梯度">
      <table>
        <thead><tr><th scope="col">来源 → 目标</th><th scope="col">反向状态</th><th scope="col">梯度 L₂</th></tr></thead>
        <tbody>{visible.map((edge,i)=>{
          const label=statusLabel(edge);
          const measured=label==='已求导'||label==='零梯度';
          return <tr key={i}>
            <td>{locate(edge.source,edge)} → {locate(edge.target,edge)}
              {repeated&&<div><small>{[
                edge.layer!=null?'层 '+edge.layer:null, edge.time!=null?'t='+edge.time:null,
                edge.source_call!=null?'来源 #'+edge.source_call:null,edge.call!=null?'目标 #'+edge.call:null,
              ].filter(Boolean).join(' · ')}</small></div>}</td>
            <td><span className={ui.badge} data-state={label}>{label}</span></td>
            <td>{measured?<div className={ui.magnitude}>
              <span aria-hidden="true"><i style={{width:(peak?100*edge.norm!/peak:0)+'%'}}/></span>{show(edge.norm)}
            </div>:'—'}</td>
          </tr>;
        })}</tbody>
      </table></div>}
  </details>;
}

function StepDetails({step,display,stale,close}:{step:UpdateStep}&LocationProps) {
  const [term,pick]=useState('');
  const options=Object.keys(step.terms);
  const backward=step.order?.includes('backward');
  const write=step.order?.includes('step');
  const parts=(final:boolean)=>step.components?.filter(c=>(c.final!==false)===final)??[];
  const rows=(final:boolean)=><Rows cols={{source:'实际来源',target:'目标端口',raw:'原始值',weight:'权重',contribution:final?'带符号贡献':'本层局部贡献'}}
    rows={parts(final).map(item=>({...item,source:display(item.source),target:display(item.target)}))}/>;
  const conflicts=step.conflicts?.slice().sort((a,b)=>a.cosine-b.cosine);
  return <>
    <Grid entries={{参数版本:step.version, 总目标:step.loss, 累积真实步数:step.real_steps,
      ...(step.epoch!=null?{训练轮次:step.epoch}:{}),
      ...(step.minibatch!=null?{小批次:step.minibatch}:{}),
      ...(Array.isArray(step.env_ids)?{'环境编号（学习顺序）':step.env_ids.join(', ')}:{}),
      ...(typeof step.ordered==='boolean'&&typeof step.time_steps==='number'
        ?{时间顺序:(step.ordered?'连续':'不连续')+' · 每个环境 '+step.time_steps+' 步'}:{}),
      ...(step.ratio_error!=null?{本次损失使用的概率比最大偏差:step.ratio_error}:{}),
      ...(backward?{动作梯度:step.action_grad??'未采集',总反传裁剪前:step.norm, 裁剪后:step.clipped, 学习率:step.learning_rates}:{})}} />
    {step.components?.length ?
      <>{!!parts(true).length&&rows(true)}
        {!!parts(false).length&&<details className={ui.edges}>
          <summary>中间损失 · 各组局部权重</summary>
          <small>仅用于核查本层求和。上层已使用这些输出，请勿再次累加。</small>
          {rows(false)}
        </details>}
      </>
      : <Rows cols={{name:'分项', value:'原始值'}} rows={Object.entries(step.terms).map(([name,value])=>({name:display(name),value}))}/>}
    {!backward?<p className={ui.note}>当前步骤只计算前向。没有反传，未写入参数。</p>:<>
      {!write&&<p className={ui.note}>本次仅检查反向传播。参数未更新。</p>}
      <EdgeGradients step={step} display={display} stale={stale} close={close}/>
      {!!conflicts?.length&&<details className={ui.edges}>
        <summary>损失梯度方向 · {conflicts.filter(c=>c.cosine<0).length} 对夹角大于 90°</summary>
        <small>比较同一参数模块内两项原始损失的梯度，未乘权重。负值表示方向相反，负权重会改变实际方向。</small>
        <div className={ui.table+' '+ui.edgeTable}>
          <table><thead><tr><th>参数模块</th><th>原始损失对</th><th>方向余弦</th></tr></thead>
            <tbody>{conflicts.map((c,i)=><tr key={i}>
              <td>{display(c.module)}</td><td>{display(c.left)} ↔ {display(c.right)}</td>
              <td><div className={ui.magnitude}>
                <span className={ui.cosine} aria-hidden="true"><i style={{
                  width:Math.min(50,50*Math.abs(c.cosine))+'%',
                  marginLeft:Math.max(0,50+50*Math.min(0,c.cosine))+'%',
                  background:c.cosine<0?'var(--status-warning)':'var(--status-success)',
                }}/></span>{show(c.cosine)}
              </div></td>
            </tr>)}</tbody>
          </table>
        </div>
      </details>}
      <h3>参数模块</h3>
      <label>梯度分项 <select value={term} onChange={(e)=>pick(e.target.value)}>
        <option value="">全部损失</option>
        {options.map((key)=><option key={key} value={key}>{display(key)}</option>)}
      </select></label>
      <small> 分项梯度按每项原始损失计算，未乘权重。参数变化还受优化器状态影响。</small>
      <Rows cols={{group:'参数模块',status:'总反传状态',change:'变化 L₂',paths:'分项 → 模块参数的原始梯度 L₂'}}
        rows={Object.entries(step.delta).map(([id,change])=>{
          const status=step.status?.[id];
          return {group:display(id), status:status??'旧记录', change:change??'未采集',
            paths:(term?[term]:options).map((key)=>{
              const group=step.paths?.[key];
              const reason=status==='冻结'||status==='未选'?status:group&&Object.prototype.hasOwnProperty.call(group,id)?'无路径':'未采集';
              return display(key)+' → '+(group?.[id]==null?reason:group[id]===0?'零梯度':show(group[id]));
            })};
        })}/>
    </>}
  </>;
}

function RewardTrial({ terms, apply }: { terms: Record<string, Stats>; apply?: (values: Stats) => void }) {
  const [edits, setEdits] = useState<Record<string, string>>({});
  const rows = Object.entries(terms).map(([name, term]) => {
    const weight = typeof edits[name] === 'string' ? edits[name] : String(term.weight ?? '');
    // WeightedReward multiplies and accumulates in float32 on this transition.
    const value = weight !== '' && Number.isFinite(term.raw)
      ? Math.fround(term.raw * Math.fround(Number(weight)))
      : NaN;
    return { name, term, weight, value };
  });
  const total = rows.reduce((sum, row) => Math.fround(sum + row.value), 0);
  // Named reward terms may live on a separate signal node. Never write their
  // weights to the observation feature or apply just part of a mixed trial.
  const changes: Stats = {};
  let hasDeclaredEdit = false;
  for (const [name, weight] of Object.entries(edits)) {
    const field = name === 'base' ? 'base_weight'
      : name === 'terminated' ? 'end_weight'
        : name === 'formula' ? 'custom_weight'
          : /^(next|delta|abs_delta|square_error)\[\d+\]$/.test(name) ? 'feature_weight' : null;
    if (field) changes[field] = Number(weight);
    else hasDeclaredEdit = true;
  }
  return (
    <>
      <div className={ui.table}>
        <table>
          <thead>
            <tr><th>奖励项</th><th>变换后数值</th><th>原权重</th><th>原加权值</th><th>试算权重</th><th>试算加权值</th></tr>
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
        {apply && <button type="button" disabled={hasDeclaredEdit || !Number.isFinite(total) || !Object.keys(edits).length}
          onClick={() => apply(changes)}>应用到奖励节点</button>}
        {hasDeclaredEdit && <small>附加项仅供试算。请在 reward_terms 或 signal 来源修改，恢复原权重后可单独应用其他项。</small>}
        <small>仅对当前样本试算，尚未应用。不发送动作。{apply ? '应用后可用 Ctrl+Z 撤销。' : '需在原图直连 FlowRLReward 才可应用。'}</small>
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

type Update = NonNullable<Run['last_update']>;
const isObject=(v:unknown):v is RecordValue=>v!=null&&typeof v==='object'&&!Array.isArray(v);

// Accept diagnostic steps only. Local reports never provide a checkpoint,
// run settings, graph or actions to the controls in this dialog.
function diagnosticUpdates(raw:unknown):Update[] {
  if (!Array.isArray(raw)) return [];
  return raw.filter((u):u is Update=>isObject(u) && Number.isSafeInteger(u.update)
    && Array.isArray(u.steps) && u.steps.length>0
    && (Number.isFinite(u.loss) || u.loss===null && u.steps.every(step =>
      isObject(step) && (step.skipped===true || (step.order==null && typeof step.target==='string'))))
    && u.steps.every(step=>isObject(step) && typeof step.id==='string' && (
      step.skipped===true ? true : step.order==null ? typeof step.target==='string' :
      Array.isArray(step.order) && step.order.every(x=>typeof x==='string') &&
      isObject(step.terms) && isObject(step.delta) &&
      (step.components==null || Array.isArray(step.components) && step.components.every(c=>
        typeof c?.source==='string' && typeof c.target==='string')) &&
      (step.edge_gradients==null || Array.isArray(step.edge_gradients) && step.edge_gradients.every(e=>
        typeof e?.source==='string' && typeof e.target==='string' && (e.norm==null||Number.isFinite(e.norm))
        && [e.time,e.layer,e.call,e.source_call].every(x=>x==null||Number.isSafeInteger(x)))) &&
      (step.conflicts==null || Array.isArray(step.conflicts) && step.conflicts.every(c=>
        typeof c?.module==='string' && typeof c.left==='string' && typeof c.right==='string' && Number.isFinite(c.cosine))) &&
      (step.paths==null || isObject(step.paths) && Object.values(step.paths).every(isObject))
    )));
}

function skippedBatch(update:Update) {
  if (update.loss!==null || !update.steps?.length) return '';
  if (update.steps.every(step=>step.skipped)) return '按调度跳过';
  return update.steps.every(step=>step.skipped || (!step.order && typeof step.target==='string')) ? '仅软更新' : '';
}

const intents={
  transfer_preview:'迁移预览 · 仅比较参数，未载入权重、采样或更新',
  preview:'单步预览 · 不更新参数',
  eval:'独立评估 · 不更新参数',
  compare:'只读对比 · 不反传、不更新参数',
  forward:'仅前向 · 不反传、不更新参数',
  backward:'仅反向检查 · 不更新参数',
  sandbox:'固定批试验 · 更新实验副本',
  train:'在线训练',
};

export function ProbeDialog({id,run,close,source}:{id:string;run:string;close:()=>void;source:string}) {
  return createPortal(<Panel key={run} id={id} run={run} close={close} probe={source}/>,document.body);
}

function Panel({ id, run, close, probe }: { id: string; run: string; close: () => void; probe?:string }) {
  const ref = useRef<HTMLDialogElement>(null);
  const describe = useRunOption();
  const tab = useTabStore((s) => s.tabs.find((t) => t.id === s.activeTabId))!;
  const serialize = useTabStore((s) => s.getSerializedGraph);
  const stale = !tab.flowrlSubmitted || tab.flowrlSubmitted !== runVersion(serialize());
  const root = tab.subgraphStack?.[0] ?? tab;
  const nodes = root.nodes;
  const scene = { nodes, edges: root.edges ?? [], readOnly: true, graphDevice: tab.graphDevice };
  const reward = upstream(scene,id,'reward_fn');
  const externalCheckpoint = upstream(scene,id,'load_from');
  const display = (source: string):string => {
    if (source.includes(' → ')) return source.split(' → ').map(display).join(' → ');
    const [key, ...ports] = source.split('.');
    const node = nodes?.find((item) => item.id === key);
    const label = !stale && (node?.data.label || node?.type);
    return [label ? String(label) + ' · ' + key.slice(0, 6) : key, ...ports].join('.');
  };
  // A failed input can prevent FlowRLRun from ever producing a summary.
  // Walk only the submitted branch, nearest producer first, once per node.
  const pending = new Set([id]);
  let failure: string | undefined;
  let broken: string | undefined;
  for (const key of pending) {
    const node = nodes.find(n => n.id === key);
    if (node?.data.executionStatus === 'error' && node.data.error) {
      failure = node.data.error;
      broken = key === id ? failure.match(/(?:[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}\/)*[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}(?:\.\w+)?/i)?.[0] : key;
      break;
    }
    if (!stale) for (const edge of scene.edges) {
      if (edge.target === key) pending.add(edge.source);
    }
  }
  const [data, set] = useState<{ report: Run; sample: RecordValue }>();
  const [issue, warn] = useState('');
  const [page, select] = useState('');
  const [visitedTrace,visitTrace]=useState(false);
  const [history,setHistory]=useState<Update[]>([]);
  const [batch,selectBatch]=useState(-1);
  const [scope,setScope]=useState<{port?:string;phase?:string}>({port:probe});
  const [fullTrace,setFullTrace]=useState<CanvasTrace>();
  const [trustedHistory,setTrustedHistory]=useState(false);
  const loadHistory=(raw:unknown,trace:CanvasTrace,trusted:boolean)=>{
    setFullTrace(trace);
    setTrustedHistory(trusted);
    const updates=diagnosticUpdates(raw);
    setHistory(updates);
    selectBatch(updates.length-1);
  };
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
          select(report.restore?.mode==='transfer_preview' ? '运行配置' :
            probe && report.canvas ? '数据示波器' : report.last_update ? '训练与梯度' : '样本与奖励');
        }
      })
      .catch((e) => {
        if (!stop) warn('无法读取运行结果，请检查执行日志。\n' + runProblem(e));
      });
    return () => {
      stop = true;
    };
  }, [id, run, failure,probe]);
  const report = data?.report,
    last = history[batch]??report?.last_update,
    seq = report?.last_update?.sequence;
  // Older execution traces inherited the graph's training intent even in read-only runs.
  const transferPreview=report?.restore?.mode==='transfer_preview';
  const intent=transferPreview ? 'transfer_preview' :
    report?.canvas && (report.mode==='preview'||report.mode==='eval' ? report.mode : report.canvas.intent);
  const noBackward=intent==='compare'||intent==='forward';
  const terms = data?.sample.terms as Record<string, Stats> | undefined;
  const environment = environmentCatalog(report?.environment);
  const scores = report?.evaluation;
  const labels = report?.physics?.actions;
  const reuse = (mode: string) => {
    if (stale || tab.readOnly || !report?.checkpoint) return;
    update(id, {
      mode, checkpoint: report?.checkpoint, fixed_batch:'', backward_only:false,
      forward_only:false, compare_policy:false, restore_mode:'strict', eval_steps: mode === 'eval' ? 8 : 0,
      eval_one_episode:false, eval_score_goal:0,
    });
    useToastStore.getState().addToast('已切换到在线' + (mode === 'eval' ? '评估' : '续训') + '，Ctrl+Z 可恢复原配置。尚未执行。');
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
      <header className={ui.header}>
        <div>
          <h2>运行结果与梯度</h2>
          {report && report.restored_update > 0 && (
            <strong>已恢复第 {report.restored_update} 次更新 · 新回合　</strong>
          )}
          <small>
            {report
              ? [
                  transferPreview ? intent : describe(report.mode),
                  describe(report.engine || (report.canvas ? 'explicit' : 'legacy')),
                  report.distribution,
                  report.hardware?.device,
                  typeof report.trainable==='number' && report.trainable + ' 个可训练参数',
                  report.run_dir.split('/').pop(),
                ].filter(Boolean).join(' · ')
              : failure ? '节点执行失败' : '读取最近一次运行'}
          </small>
        </div>
        <button onClick={close}>关闭结果</button>
      </header>
      {(failure || issue) && <p className={ui.note} role="alert">{failure ? runProblem(failure) : issue}</p>}
      {!failure && !issue && !data && <p role="status">正在读取运行报告…</p>}
      {broken && !stale && <button onClick={()=>revealPort(broken.split('.')[0],broken.split('.')[1]||'',close)}>定位报错节点 {display(broken)}</button>}
      {stale && <p className={ui.note} role="note">画布版本与运行快照不同或无法核实。仅显示历史记录，已禁用定位和奖励应用。请撤销改动或重新执行。</p>}
      {report && data && (
        <>
          {intent&&<div className={ui.overview}>
            <strong>{intents[intent]}</strong>
            <span>诊断 {describe(report.canvas?.audit??'未知')}</span>
            <span>参数版本 {report.canvas?.version}</span>
            {report.canvas?.partial&&<span>摘要有省略，请在追踪页载入完整报告</span>}
          </div>}
          <nav className={ui.tabs} aria-label="结果视图">
            {[
              ...(last ? ['训练与梯度'] : []),
              ...(report.canvas && !transferPreview ? ['执行图','数据示波器','追踪与对比'] : []),
              '运行配置',
              ...(seq ? ['GRU 序列'] : []),
              ...(!transferPreview ? ['样本与奖励'] : []),
              ...(report.transitions?.length ? ['动作与时序'] : []),
              ...(environment ? ['环境数据'] : []),
              '设备与输入',
            ].map((n) => (
              <button key={n} onClick={() => {select(n); if(n==='追踪与对比')visitTrace(true);}} aria-pressed={page === n}>
                {n}
              </button>
            ))}
          </nav>
          {page === '环境数据' && environment && <EnvironmentData catalog={environment} />}
          {page === '运行配置' && <>
            {report.restore && <><h3>本次恢复范围</h3><Grid entries={report.restore} /></>}
            <h3>画布当前配置 · 下次执行生效</h3>
            <RunSetup scene={scene} id={id} />
          </>}
          {visitedTrace && report.canvas && <div hidden={page!=='追踪与对比'}>
            {!!history.length&&<button type="button" onClick={()=>select('训练与梯度')}>查看已载入的 {history.length} 批训练记录</button>}
            <TraceExplorer canvas={report.canvas} run={report.run_dir} stale={stale} close={close} display={display} onHistory={loadHistory}
              onExplore={(port,phase)=>{setScope({port,phase});select('数据示波器');}}/>
          </div>}
          {page==='数据示波器'&&report.canvas&&<SignalScope data={fullTrace??report.canvas}
            stale={stale || (!!fullTrace&&!trustedHistory)} display={display} close={close} initial={scope.port} initialPhase={scope.phase}
            openTrace={()=>{select('追踪与对比');visitTrace(true);}}/>}
          {page === '执行图' && report.canvas && (
            <>
              {report.canvas.partial && <p>此处只展示部分记录。完整数据请查看结果目录的 execution.json。</p>}
              <h3>计算计划 · 只读，重新执行时采用最新连线</h3>
              <Grid entries={{环境步数:report.canvas.environment_steps, 参数版本:report.canvas.version, 引擎:describe(report.engine ?? 'explicit'), 诊断级别:describe(report.canvas.audit ?? '未知')}} />
              {report.canvas.actor_goal!=null&&<Grid entries={{'Actor 使用目标':report.canvas.actor_goal,'Critic 使用目标':report.canvas.critic_goal??'未记录'}}/>}
              <Rows cols={{op:'节点', id:'实例', inputs:'输入端口与来源', params:'参数'}} rows={report.canvas.plan} />
              <h3>实际执行 · 已记录输出</h3>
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
              {!!history.length?<div className={ui.paging}>
                <label>查看批次 <select value={batch} onChange={e=>selectBatch(Number(e.target.value))}>
                  {history.map((u,i)=><option key={i} value={i}>更新 {u.update} · {skippedBatch(u)||'损失 '+show(u.loss)}</option>)}
                </select></label>
                <small>本次报告中的历史记录 · 只读</small>
                <button type="button" disabled={batch<=0} onClick={()=>selectBatch(batch-1)}>上一批</button>
                <button type="button" disabled={batch>=history.length-1} onClick={()=>selectBatch(batch+1)}>下一批</button>
              </div>:report.canvas&&<small>默认显示末批。可在追踪与对比页载入本次 report.json 查看已有的逐批记录。</small>}
              <Grid
                entries={{
                  更新: last.update,
                  总损失: skippedBatch(last)||last.loss,
                  重放概率比最大误差: last.ratio_error??'未采集',
                  ...(last.optimizer_steps!=null?{优化步数:last.optimizer_steps}:{}),
                  ...(last.update_fps!=null?{'更新吞吐量（帧/秒）':last.update_fps}:{}),
                  ...(last.pipeline_fps!=null?{'端到端吞吐量（帧/秒）':last.pipeline_fps}:{}),
                  ...(last.cuda_peak_mib!=null?{'显存峰值（MiB）':last.cuda_peak_mib}:{}),
                  裁剪前梯度: noBackward||skippedBatch(last)?'未反传':last.grad_norm??'未采集',
                  采样毫秒: last.sample_seconds==null?'未采集':last.sample_seconds * 1000,
                  更新毫秒: last.update_seconds==null?'未采集':last.update_seconds * 1000,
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
                <section key={batch+'-'+index} className={ui.step}>
                  <h3>{step.skipped ? '按调度跳过' : step.order ? step.order.join(' → ') : '目标网络软更新'} · {display(step.id)}</h3>
                  {step.order && !step.skipped ? <StepDetails step={step} display={display} stale={stale||(!!history.length&&!trustedHistory)} close={close}/> : <Grid entries={step}/>}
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
              {last.auxiliary != null && isObject(last.auxiliary) && (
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
                    {scores.score_metric === 'motion_proxy' ? ' · 画面变化仅作代理，不能确认得分或胜负' : ' · 原始得分只累计环境奖励'}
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
                      ...(scores.score_metric === 'motion_proxy' ? {
                        最大累计画面变化: scores.proxy_best_score, 平均累计画面变化: scores.proxy_mean_score,
                        未结束局累计变化: scores.proxy_partial_score, 平均训练回报: scores.mean_return,
                      } : scores.episodes ? {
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
                <RewardTrial terms={terms} apply={reward?.data.type === 'FlowRLReward' && !stale && !tab.readOnly
                  ? (changes) => {
                      update(reward.id, changes);
                      close();
                      useToastStore.getState().addToast('已应用奖励系数，下次执行生效。Ctrl+Z 可撤销。');
                    }
                  : undefined} />
              )}
              <Grid fromReport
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
                  <Grid fromReport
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
              <Grid fromReport entries={{ ...report.hardware, '进程峰值显存（MiB）': report.process_peak_cuda_mib }} />
              <h3>输入</h3>
              <div className={ui.input}>
                {report.bindings?.image && (
                  <figure>
                    {frame?.kind === 'image' ? (
                      <img src={'data:image/png;base64,' + frame.image.data} alt="模型输入首帧" />
                    ) : (
                      <small>首帧未载入，请检查运行目录的 first_frame.png</small>
                    )}
                    <figcaption>首次决策前 · 环境 0</figcaption>
                  </figure>
                )}
                <Grid fromReport entries={report.bindings?.image || report.bindings?.observation || {}} />
              </div>
              <h3>环境</h3>
              <Grid fromReport entries={report.physics || {}} />
            </>
          )}
          <footer>
            结果目录 {report.run_dir}
            {report.checkpoint && externalCheckpoint && <p>检查点由 {externalCheckpoint.data.label} 接入。请先断开 load_from 再切换文件。</p>}
            {report.checkpoint && !externalCheckpoint && (
              <div className={styles.bar}>
                <button disabled={stale||tab.readOnly} className={styles.primary} onClick={() => reuse('eval')}>
                  用此检查点评估 8 步
                </button>
                <button disabled={stale||tab.readOnly} onClick={() => reuse('train')}>从此检查点继续训练</button>
                <span>在线 · {environmentName(scene,id)} · {report.checkpoint}</span>
                <span>{stale||tab.readOnly?'仅展示历史结果。请回到可编辑的原画布或重新运行。':'将清空固定批并切换到严格恢复。Ctrl+Z 可撤销，确认后再执行。'}</span>
              </div>
            )}
          </footer>
        </>
      )}
    </dialog>
  );
}
