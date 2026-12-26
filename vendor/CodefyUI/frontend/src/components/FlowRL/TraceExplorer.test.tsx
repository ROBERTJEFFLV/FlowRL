import { expect,it } from 'vitest';
import { runVersion } from '../../utils/flowrlRun';
import { compareTraces, describeSample, firstDifference, type CanvasTrace, identityWarnings } from './TraceExplorer';

const graph=(x:number,width:number)=>({
  nodes:[{id:'a',type:'RLLayer',position:{x,y:2},data:{params:{width}}}],
  edges:[{source:'a',target:'b',sourceHandle:'out',targetHandle:'x',id:String(x)}],
});

it('keeps results attached through a layout change but detects reconnection and parameter edits',()=>{
  const original=graph(3,8);
  expect(runVersion(original)).toBe(runVersion(graph(7,8)));
  expect(runVersion(original)).not.toBe(runVersion(graph(3,7)));
  expect(runVersion(original)).not.toBe(runVersion({...original,edges:[]}));
});

const recorded=(value:number):CanvasTrace=>({
  version:1,environment_steps:0,audit:'full',identity:{batch:'x',initial:'y',rng:'z'},
  plan:[],reads:[],counts:[],trace:[
    {node:'sub/id',port:'out',phase:'learn',version:0,call:1,values:[1,2]},
    {node:'sub/id',port:'out',phase:'learn',version:1,call:2,values:[1,2],
      samples:[{env:1,time:3,episode:0,step:7,values:[1,value]}]},
  ],
});
it('compares actual per-call values and reports an exact sample index, including repeated calls',()=>{
  expect(firstDifference(recorded(3),recorded(4))).toMatchObject({index:1,left:3,right:4,
    row:{node:'sub/id',version:1,call:2},sample:{env:1,time:3,step:7}});
  expect(firstDifference(recorded(3),recorded(3))).toBeUndefined();
  expect(identityWarnings(recorded(2),recorded(3))).toHaveLength(0);
  expect(identityWarnings(recorded(2),{...recorded(3),identity:{batch:'other'}})).toHaveLength(3);
});

it('detects missing or surplus rows, coordinates, values and output signatures in either direction',()=>{
  const change=[
    (d:CanvasTrace)=>d.trace.pop(),
    (d:CanvasTrace)=>d.trace.push({...d.trace[0]}),
    (d:CanvasTrace)=>d.trace[1].samples!.pop(),
    (d:CanvasTrace)=>d.trace[1].samples![0].time=55,
    (d:CanvasTrace)=>d.trace[1].samples![0].values.push(1),
    (d:CanvasTrace)=>d.trace[0].values!.pop(),
    (d:CanvasTrace)=>d.trace[0].shape=[1,2],
    (d:CanvasTrace)=>d.counts.push({node:"a",phase:"learn",calls:1}),
    (d:CanvasTrace)=>d.trace[1].port='other',
    (d:CanvasTrace)=>d.reads!.push({phase:'learn',version:1,source:'a',target:'b',input:'x',port:'out',call:2}),
  ];
  for (const mutate of change) {
    const a=recorded(4), b=recorded(4);
    mutate(b);
    expect(firstDifference(a,b)?.kind).toBe('structure');
    expect(firstDifference(b,a)?.kind).toBe('structure');
  }
});

it('reports partial evidence independently of structural changes and changed values',()=>{
  const a=recorded(1), b=recorded(2);
  b.partial=true;
  b.trace.shift();
  expect(compareTraces(a,b)).toMatchObject({
    structure:{kind:'structure'},insufficient:{kind:'insufficient'},value:{index:1,left:1,right:2},
  });
  expect(firstDifference({...a,dropped:8},a)?.kind).toBe('insufficient');
  expect(firstDifference({...a,trace:[]},{...b,trace:[]})?.kind).toBe('insufficient');
  const invalid=recorded(1);
  invalid.trace[0].call=-1;
  expect(firstDifference(invalid,invalid)?.kind).toBe('insufficient');
});

it('keeps old replay row indices out of environment labels and preserves sampling with replacement',()=>{
  const c=recorded(4);
  const r=c.trace[1];
  r.batch_axes=['replay_index','singleton'];
  const s=r.samples![0];
  expect(describeSample(c,r,s)).toContain('环境 未知');
  expect(describeSample(c,r,s)).toContain('回放行 1');
  expect(describeSample(c,r,s)).not.toContain('时间 3');
  c.trace_schema=2;
  Object.assign(s,{env:0,sample_index:1,replay_index:10,behavior_version:5});
  expect(describeSample(c,r,s)).toContain('回放行 1 · 槽位 10 · 环境 0');
  r.batch_axes=['replay_index','time'];
  expect(describeSample(c,r,s)).toContain('回放窗口 1 · 槽位 10 · 窗内 t=3');
  r.samples!.push({...s,sample_index:3});
  expect(firstDifference(c,c)).toBeUndefined();
  const changed=structuredClone(c);
  changed.trace[1].samples![1].replay_index=9;
  expect(firstDifference(c,changed)?.kind).toBe('structure');
});
