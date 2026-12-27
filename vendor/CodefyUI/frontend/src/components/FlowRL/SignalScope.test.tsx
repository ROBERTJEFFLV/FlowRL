import { fireEvent, render, screen } from '@testing-library/react';
import { expect,it,vi } from 'vitest';
import { SignalScope, channels } from './SignalScope';
import type { CanvasTrace } from './TraceExplorer';

function trace(): CanvasTrace {
  return {
    audit:'full',trace_schema:2,version:1,environment_steps:4,plan:[],counts:[],
    trace:[0,1,2,3].map(t=>({
      phase:'collect',node:'enc',port:'out',version:0,call:t+1,shape:[2,2],device:'cpu',dtype:'torch.float32',
      samples:[0,1].map(env=>({env,time:t,step:t,episode:0,values:[.25+t,-5+t]})),
      min:-5+t,max:.25+t,mean:-2.375+t,
    })),
    reads:[{source:'enc',port:'out',target:'critic',input:'x',phase:'collect',call:1,source_call:1,version:0}],
  };
}
const props={display:(x:string)=>x,openTrace:vi.fn(),close:vi.fn(),stale:false};
it('draws recorded values with the matching consumer, changes feature, zooms and switches to a histogram',()=>{
  render(<SignalScope {...props} data={trace()} />);
  expect(screen.getByRole('img',{name:'分量随时间步的变化'})).toBeInTheDocument();
  expect(screen.getByText(/critic.x/)).toBeInTheDocument();
  expect(screen.getByText(/\[2,2\] · torch.float32 · cpu/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button',{name:'后一点'}));
  expect(screen.getByText(/时间步 1 · \[0\] 1.25/)).toBeInTheDocument();
  expect(screen.queryByText(/critic.x/)).not.toBeInTheDocument();
  fireEvent.change(screen.getByRole('combobox',{name:'分量索引'}),{target:{value:'1'}});
  expect(screen.getByText(/时间步 1 · \[1\] -4/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button',{name:'放大'}));
  expect(screen.getByText(/可见 2 \/ 4/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button',{name:'分布'}));
  expect(screen.getByRole('img',{name:'窗口内分量值分布'})).toBeInTheDocument();
});
it('does not switch a missing port to a different series or silently zero a missing value',()=>{
  const data=trace();
  data.trace[0].samples![0].values=[];
  const {unmount}=render(<SignalScope {...props} data={data} initial="other.y"/>);
  expect(screen.getByText(/没有该端口的实测值/)).toBeInTheDocument();
  expect(screen.queryByRole('img')).not.toBeInTheDocument();
  unmount();
  render(<SignalScope {...props} stale data={data}/>);
  expect(screen.getByRole('alert')).toHaveTextContent('1 个缺失');
  expect(screen.getByRole('button',{name:'定位来源'})).toBeDisabled();
});
it('splits episodes, repeated replay windows, layers and optimizer versions instead of drawing through them',()=>{
  const data=trace();
  expect(channels(data,'enc.out','collect')).toHaveLength(2);
  data.trace[3].samples![0].episode=1;
  expect(channels(data,'enc.out','collect')).toHaveLength(3);
  data.trace[1].version=1;
  expect(channels(data,'enc.out','collect')).toHaveLength(5);
  data.trace[2].layer=1;
  expect(channels(data,'enc.out','collect')).toHaveLength(7);
  const row=data.trace[0];
  row.batch_axes=['replay_index','time'];
  row.samples!.forEach((s,j)=>Object.assign(s,{sample_index:j,env:0,replay_index:12}));
  expect(channels({...data,trace:[row]},'enc.out','collect')).toHaveLength(2);
});

it('distinguishes a batch prefix from a complete channel and respects padding',()=>{
  const data=trace();
  const row=data.trace[0];
  row.shape=[8,8,2];
  row.batch_axes=['environment','time'];
  row.samples=Array.from({length:16},(_,j)=>({env:Math.floor(j/8),time:j%8,values:[j]}));
  data.trace=[row];
  const {unmount}=render(<SignalScope {...props} data={data}/>);
  expect(screen.getByText(/本次调用仅记录 16 \/ 64 个样本/)).toBeInTheDocument();
  unmount();
  row.valid_steps=16;
  render(<SignalScope {...props} data={data}/>);
  expect(screen.queryByText(/本次调用仅记录/)).toBeNull();
});
