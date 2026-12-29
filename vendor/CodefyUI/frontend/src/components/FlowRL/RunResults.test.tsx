import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { runVersion } from '../../utils/flowrlRun';
import { RunResults } from './RunResults';
import { fetchOutput } from '../../api/executionOutputs';

const write = vi.hoisted(() => vi.fn());
vi.mock('../../store/tabStore', () => ({
  useTabStore: (select: (state: unknown) => unknown) =>
    select({
      tabs: [{
        id: 'a', lastRunId: 'run',
        flowrlSubmitted: runVersion({nodes:[],edges:[]}),
        nodes: [
          { id: 'reward', data: { type: 'FlowRLReward', params: {} } },
          { id: 'bad', data: { executionStatus: 'error', error: 'FlowRL 要求 cuda:0，画布实际选择 cpu' } },
          { id: 'oom', data: { executionStatus: 'error', error: 'CUDA out of memory. Actor_02.out ' + 'x'.repeat(280) } },
          { id: 'script', data: { label: 'Duo', executionStatus: 'error', error: '缺少 run 函数' } },
        ],
        edges: [{source:'script', target:'mix'}, {source:'mix', target:'downstream'},
          { source: 'reward', target: 'editable', targetHandle: 'reward_fn' }],
      }],
      activeTabId: 'a',
      getSerializedGraph: () => ({nodes:[],edges:[]}),
      updateNodeParams: write,
    }),
}));
vi.mock('../../api/executionOutputs', () => ({
  fetchOutput: vi.fn(async (_run: string, _id: string, port: string) => ({
    type: 'string',
    value: JSON.stringify(
      port === 'summary'
        ? {
            mode: 'eval',
            canvas: { plan: [], counts: [], trace: [{
              node: 'model-id', phase: 'learn', port: 'z', shape: [4,2],
              key: 'next.observation', batch_axes: ['environment', 'time'], position: 'before_reset',
            }], environment_steps: 5, version: 1 },
            hardware: { device: 'cpu' },
            run_dir: 'demo',
            bindings: { image: { key: 'pixels' } },
            evaluation: {
              best_score: 849, mean_return: 3407.45, episodes: 1,
              action_counts: [0, 30, 20, 9], truncated: 0, terminated: 1,
            },
            physics: { actions: ['NOOP', 'FIRE', 'RIGHT', 'LEFT'] },
          }
        : { reward: 2, terms: {
            base: { raw: 3, weight: 1, value: 3 },
            'delta[0]': { raw: 2, weight: -0.5, value: -1 },
          } },
    ),
  })),
}));
vi.mock('../InspectorPanel/portCaptures', () => ({
  usePortMedia: () => ({
    'b::camera': { kind: 'image', image: { data: 'ZmFrZQ==' } },
    'a::camera': { kind: 'image', image: { data: 'cGl4ZWxz' } },
  }),
}));

it('separates the score earned in the environment from the training objective', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
  expect(await screen.findByText('单局最高原始得分')).toBeInTheDocument();
  expect(screen.getByText('849')).toBeInTheDocument();
  expect(screen.getByText('平均训练回报')).toBeInTheDocument();
  expect(screen.getByText('FIRE × 30', { exact: false })).toBeInTheDocument();
});

it('shows the selected node’s recorded policy input next to its device without recapturing', async () => {
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
  fireEvent.click(await screen.findByText('设备与输入'));
  expect(screen.getByAltText('模型输入首帧').getAttribute('src')).toBe('data:image/png;base64,cGl4ZWxz');
});

it('shows the node failure without requesting missing outputs', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  vi.mocked(fetchOutput).mockClear();
  render(<RunResults id="bad" />);
  fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('FlowRL 要求 cuda:0，画布实际选择 cpu');
  expect(fetchOutput).not.toHaveBeenCalled();
});

it('shows the runtime observation independently of the static plan', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
  fireEvent.click(await screen.findByText('执行图'));
  expect(screen.getByText('model-id')).toBeInTheDocument();
  expect(screen.getByText('4 · 2')).toBeInTheDocument();
  expect(screen.getByText('next.observation')).toBeInTheDocument();
  expect(screen.getByText('environment · time')).toBeInTheDocument();
  expect(screen.getByText('before_reset')).toBeInTheDocument();
});

it('tries weights on the same recorded sample without another fetch or a graph edit', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
  const field = await screen.findByRole('spinbutton', { name: 'delta[0] 试算权重' });
  const sum = screen.getByRole('status', { name: '试算奖励' });
  vi.mocked(fetchOutput).mockClear();
  expect(sum).toHaveTextContent('2');
  fireEvent.change(field, { target: { value: '1.5' } });
  expect(sum).toHaveTextContent('6');
  expect(screen.getByText(/最终奖励 2/)).toBeInTheDocument();
  fireEvent.change(field, { target: { value: '' } });
  expect(sum).toHaveTextContent('不可计算');
  fireEvent.click(screen.getByRole('button', { name: '恢复原权重' }));
  expect(field).toHaveValue(-0.5);
  expect(sum).toHaveTextContent('2');
  expect(fetchOutput).not.toHaveBeenCalled();
});

it('switches out of a fixed run with one undoable edit, then leaves execution to the user', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  const result = vi.mocked(fetchOutput);
  result.mockResolvedValueOnce({ type: 'string', value: JSON.stringify({
    mode: 'train', hardware: {}, run_dir: 'local', checkpoint: 'local/latest.pt',
  }) } as Awaited<ReturnType<typeof fetchOutput>>);
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button', {name:'运行结果与梯度'}));
  fireEvent.click(await screen.findByText('用此检查点评估 8 步'));
  expect(write).toHaveBeenCalledTimes(1);
  expect(write).toHaveBeenCalledWith('a',expect.objectContaining({
    mode:'eval', checkpoint:'local/latest.pt', fixed_batch:'', backward_only:false, forward_only:false, restore_mode:'strict',
  }));
});

it('shows a reachable upstream error without fetching a missing result or citing other branches', () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  vi.mocked(fetchOutput).mockClear();
  render(<RunResults id="downstream" />);
  fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
  expect(screen.getByRole('alert')).toHaveTextContent('缺少 run 函数');
  expect(screen.getByRole('button', { name: /定位报错节点 Duo/ })).toBeInTheDocument();
  expect(fetchOutput).not.toHaveBeenCalled();
});

it.each([['preview','单步预览'],['eval','独立评估']])('uses the actual %s mode for older train-labelled traces', async (mode, title) => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  vi.mocked(fetchOutput).mockResolvedValueOnce({type:'string',value:JSON.stringify({
    mode,hardware:{device:'cpu'},run_dir:'local',
    canvas:{intent:'train',version:3,audit:'full',trace:[],plan:[],counts:[]},
  })} as Awaited<ReturnType<typeof fetchOutput>>);
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button',{name:'运行结果与梯度'}));
  expect(await screen.findByText(title,{exact:false})).toBeInTheDocument();
  expect(screen.queryByText('在线训练')).not.toBeInTheDocument();
});

function runStep(intent:string,step:Record<string,unknown>) {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  vi.mocked(fetchOutput).mockResolvedValueOnce({ type:'string', value:JSON.stringify({
    mode:'train', hardware:{device:'cpu'}, run_dir:'local', trainable:2,
    canvas:{intent,version:3,audit:'full',trace:[],plan:[],counts:[]},
    last_update:{steps:[{id:'opt',version:3,terms:{policy:1},delta:{},loss:1,...step}]},
  })} as Awaited<ReturnType<typeof fetchOutput>>);
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button',{name:'运行结果与梯度'}));
}

it('identifies a forward-only policy comparison without showing missing gradients as zeros',async()=>{
  runStep('compare',{order:['forward']});
  expect(await screen.findByText(/只读对比/)).toBeInTheDocument();
  expect(screen.getByText(/没有反传，未写入参数/)).toBeInTheDocument();
  expect(screen.queryByText(/梯度分项/)).not.toBeInTheDocument();
});

it('distinguishes zero, absent and unknown edge gradients and locates the measured endpoints',async()=>{
  runStep('train',{order:['zero_grad','backward','clip','step'],edge_gradients:[
    {source:'one.y',target:'join.a',state:'零梯度',norm:0},
    {source:'two.y',target:'join.b',state:'无路径',norm:null},
    {source:'three.y',target:'join.c',state:null,norm:null},
    {source:'four.y',target:'join.d',state:'已求导',norm:2},
  ]});
  expect(await screen.findByText(/连线梯度 · 已记录 4/)).toBeInTheDocument();
  expect(screen.getByRole('button',{name:'未采集 1'})).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button',{name:'无路径 1'}));
  expect(screen.queryByRole('button',{name:'one.y'})).not.toBeInTheDocument();
  expect(screen.getByRole('button',{name:'two.y'})).toBeEnabled();
  fireEvent.click(screen.getByRole('button',{name:'全部 4'}));
  fireEvent.change(screen.getByRole('searchbox',{name:'筛选梯度连线'}),{target:{value:'four'}});
  expect(screen.queryByRole('button',{name:'two.y'})).not.toBeInTheDocument();
  expect(screen.getByRole('button',{name:'join.d'})).toBeEnabled();
});

it('browses diagnostic batches from the same report while keeping all checkpoint controls local',async()=>{
  const canvas={intent:'train',audit:'full',version:2,plan:[],counts:[],trace:[],reads:[],
    identity:{batch:'x',initial:'y',rng:'z'}};
  const history=[1,2].map(update=>({update,loss:1/update,steps:[
    {id:'opt',version:update,order:['forward'],terms:{policy:1/update},delta:{},loss:1/update},
  ]}));
  const summary={mode:'train',hardware:{device:'cpu'},run_dir:'local',canvas,last_update:history[1]};
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  vi.mocked(fetchOutput).mockResolvedValueOnce({type:'string',value:JSON.stringify(summary)} as Awaited<ReturnType<typeof fetchOutput>>);
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button',{name:'运行结果与梯度'}));
  fireEvent.click(await screen.findByRole('button',{name:'追踪与对比'}));
  const file={size:1024,text:async()=>JSON.stringify({...summary,history,checkpoint:'not-a-live-checkpoint.pt'})};
  fireEvent.change(screen.getByLabelText('载入本次完整报告'),{target:{files:[file]}});
  fireEvent.click(await screen.findByRole('button',{name:/查看已载入的 2 批/}));
  const chooser=screen.getByRole('combobox',{name:'查看批次'});
  expect(chooser).toHaveValue('1');
  fireEvent.click(screen.getByRole('button',{name:'上一批'}));
  expect(chooser).toHaveValue('0');
  expect(screen.queryByRole('button',{name:/从此检查点/})).not.toBeInTheDocument();
});

it('opens summary history without pretending it can verify a cross-run gradient overlay', async()=>{
  const canvas={intent:'train',audit:'summary',version:2,plan:[],counts:[],trace:[],reads:[],graph_id:'graphA',identity:{}};
  const history=[1,2].map(update=>({update,loss:1/update,steps:[
    {id:'opt',version:update,order:['backward'],terms:{policy:1/update},delta:{},loss:1/update,
      edge_gradients:[{source:'enc.out',target:'actor.x',norm:1,state:'已求导'}]},
  ]}));
  const summary={mode:'train',hardware:{device:'cpu'},run_dir:'local',canvas,last_update:history[1]};
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  vi.mocked(fetchOutput).mockResolvedValueOnce({type:'string',value:JSON.stringify(summary)} as Awaited<ReturnType<typeof fetchOutput>>);
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button',{name:'运行结果与梯度'}));
  fireEvent.click(await screen.findByRole('button',{name:'追踪与对比'}));
  const skipped={id:'opt',skipped:true};
  const batches=[...history,{update:3,loss:null,steps:[skipped]},
    {update:4,loss:null,steps:[skipped,{id:'soft',target:'critic',tau:.05}]}];
  function load(graph_id:string) {
    const file={size:1024,text:async()=>JSON.stringify({...summary,canvas:{...canvas,graph_id},history:batches})};
    fireEvent.change(screen.getByLabelText('载入本次完整报告'),{target:{files:[file]}});
  }
  load('other');
  expect(await screen.findByRole('alert')).toHaveTextContent('运行标识不符');
  load('graphA');
  fireEvent.click(await screen.findByRole('button',{name:/查看已载入的 4 批/}));
  expect(screen.getByRole('option',{name:'更新 4 · 仅软更新'})).toBeInTheDocument();
  expect(screen.getByRole('option',{name:'更新 3 · 按调度跳过'})).toBeInTheDocument();
  expect(screen.queryByRole('option',{name:'更新 3 · 损失 0'})).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button',{name:'上一批'}));
  fireEvent.click(screen.getByRole('button',{name:'上一批'}));
  expect(screen.getByRole('combobox',{name:'查看批次'})).toHaveValue('1');
  fireEvent.click(screen.getByRole('button',{name:'上一批'}));
  expect(screen.getByRole('combobox',{name:'查看批次'})).toHaveValue('0');
  expect(screen.getByRole('button',{name:'在画布显示梯度'})).toBeDisabled();
});

it('scopes recurrent gradients by layer, time, call and full instance path and separates local sums',async()=>{
  runStep('train',{order:['backward','step'],ratio_error:.5,epoch:1,minibatch:2,edge_gradients:[
    {source:'left/id.y',target:'left/cell.a',state:'已求导',norm:1,layer:0,time:0,call:1},
    {source:'left/id.y',target:'left/cell.a',state:'已求导',norm:2,layer:1,time:0,call:2},
    {source:'left/id.y',target:'left/cell.a',state:'已求导',norm:3,layer:1,time:1,call:3},
    {source:'right/id.y',target:'right/cell.a',state:'已求导',norm:4,layer:1,time:1,call:4},
  ],components:[
    {source:'value.out',target:'nested.a',final:false,group:'nested',raw:4,weight:.5,contribution:2},
    {source:'nested.out',target:'top.a',final:true,group:'top',raw:2,weight:.5,contribution:1},
  ],conflicts:[{left:'value',right:'policy',module:'shared',cosine:-.52}]});
  expect(await screen.findByText(/中间损失/)).toBeInTheDocument();
  expect(screen.getByText(/1 对夹角/)).toBeInTheDocument();
  expect(screen.getByText(/本次损失使用的概率比/)).toBeInTheDocument();
  fireEvent.change(screen.getByRole('combobox',{name:'网络层'}),{target:{value:'1'}});
  fireEvent.change(screen.getByRole('combobox',{name:'时间步'}),{target:{value:'1'}});
  expect(screen.getAllByRole('button',{name:'left/id.y'})).toHaveLength(1);
  expect(screen.getByRole('button',{name:'right/id.y'})).toBeInTheDocument();
  fireEvent.change(screen.getByRole('combobox',{name:'子图实例'}),{target:{value:'right/'}});
  expect(screen.queryByRole('button',{name:'left/id.y'})).not.toBeInTheDocument();
  fireEvent.change(screen.getByRole('combobox',{name:'目标调用'}),{target:{value:'4'}});
  expect(screen.getByRole('button',{name:'right/id.y'})).toBeInTheDocument();
});

it('opens the exact traced port and phase even when the default differs',async()=>{
  const entry=(node:string,phase:string,v:number)=>({node,port:'out',phase,call:1,version:0,values:[v]});
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  const summary={mode:'eval',hardware:{device:'cpu'},run_dir:'local',
    canvas:{audit:'full',version:1,trace:[entry('enc','collect',4),entry('enc','learn',8),entry('policy','learn',12)],
      plan:[],counts:[],reads:[]}};
  vi.mocked(fetchOutput).mockResolvedValueOnce({type:'string',value:JSON.stringify(summary)} as Awaited<ReturnType<typeof fetchOutput>>);
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button',{name:'运行结果与梯度'}));
  fireEvent.click(await screen.findByRole('button',{name:'追踪与对比'}));
  fireEvent.click(screen.getAllByRole('button',{name:'看波形'})[1]);
  expect(screen.getByRole('combobox',{name:'输出端口'})).toHaveValue('enc.out');
  expect(screen.getByRole('combobox',{name:'阶段'})).toHaveValue('learn');
  expect(screen.getByText(/调用号 1 · \[0\] 8/)).toBeInTheDocument();
});

it('shows the measured minibatch order, including a short last batch',async()=>{
  runStep('train',{order:['forward'],epoch:1,minibatch:3,env_ids:[5],time_steps:6,ordered:true});
  expect(await screen.findByText('环境编号（学习顺序）')).toBeInTheDocument();
  expect(screen.getByText('连续 · 每个环境 6 步')).toBeInTheDocument();
});

it('shows transfer preview differences instead of training or a sample in older reports',async()=>{
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  const summary={mode:'train',hardware:{device:'cpu'},run_dir:'demo',trainable:null,
    restore:{mode:'transfer_preview',differences:['Shared 16 → 32']},
    canvas:{intent:'train',version:0,environment_steps:0,plan:[],trace:[],counts:[]}};
  vi.mocked(fetchOutput).mockResolvedValueOnce({type:'string',value:JSON.stringify(summary)} as Awaited<ReturnType<typeof fetchOutput>>);
  render(<RunResults id="a" />);
  fireEvent.click(screen.getByRole('button',{name:'运行结果与梯度'}));
  expect(await screen.findByText(/迁移预览/)).toBeInTheDocument();
  expect(screen.getByText('Shared 16 → 32')).toBeInTheDocument();
  expect(screen.queryByText(/在线训练|首个实际样本|null 个可训练参数/)).not.toBeInTheDocument();
  expect(screen.queryByRole('button',{name:'样本与奖励'})).not.toBeInTheDocument();
});

it('explains device fields in Simplified Chinese without changing values or unknown keys', async () => {
  const { useI18n } = await import('../../i18n');
  const previous = useI18n.getState().locale;
  useI18n.setState({ locale: 'zh-CN' });
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  vi.mocked(fetchOutput).mockResolvedValueOnce({ type: 'string', value: JSON.stringify({
    mode: 'eval', engine: 'explicit', run_dir: '实验数据',
    hardware: { device: 'cuda:2', gradient_devices: ['cuda:2'], Custom_GPU: 'MyModel' },
    bindings: { observation: { key: 'actor.obs', dtype: 'torch.float32' } },
  }) } as Awaited<ReturnType<typeof fetchOutput>>);
  const view = render(<RunResults id="a" />);
  try {
    fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
    fireEvent.click(await screen.findByText('设备与输入'));
    expect(screen.getByText('实际设备（device）').nextElementSibling).toHaveTextContent('cuda:2');
    expect(screen.getByText('梯度所在设备（gradient_devices）')).toBeInTheDocument();
    expect(screen.getByText('Custom_GPU').nextElementSibling).toHaveTextContent('MyModel');
    expect(screen.getByText('actor.obs')).toBeInTheDocument();
    expect(screen.getByText('torch.float32')).toBeInTheDocument();
  } finally {
    view.unmount();
    useI18n.setState({ locale: previous });
  }
});

it('shows localized recovery hints while preserving the training error and its node ID', async () => {
  const { useI18n } = await import('../../i18n');
  const previous = useI18n.getState().locale;
  useI18n.setState({ locale: 'zh-CN' });
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  const view = render(<RunResults id="oom" />);
  try {
    fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
    const message = await screen.findByRole('alert');
    expect(message).toHaveTextContent('显存不足');
    expect(message).toHaveTextContent('CUDA out of memory. Actor_02.out ' + 'x'.repeat(280));
  } finally {
    view.unmount();
    useI18n.setState({ locale: previous });
  }
});

it('browses the environment summary without changing policy inputs or treating missing cells as zero', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  const path = 'next/lidar/front/clearance';
  const variables = [...Array.from({ length: 6 }, (_, i) => ({
    name: 'state/' + i, available: true, reward_allowed: true,
  })), {
    name: path, source: 'provider', shape: [2, 2], dtype: 'float32', unit: 'm', frame: 'body',
    preview: [0, 1, 0, null], preview_valid: [true, true, false, true], available: true,
    reward_allowed: false, finite_count: 2, nonfinite_count: 1, missing_count: 1,
  }];
  vi.mocked(fetchOutput).mockResolvedValueOnce({ type: 'string', value: JSON.stringify({
    mode: 'eval', hardware: { device: 'cpu' }, run_dir: 'demo',
    environment: { schema: 1, variables, partial: true, variable_count: 100 },
  }) } as Awaited<ReturnType<typeof fetchOutput>>);
  const original = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  write.mockClear();
  try {
    render(<RunResults id="a" />);
    fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
    fireEvent.click(await screen.findByRole('button', { name: '环境数据' }));
    expect(screen.getByText(/7 \/ 100 个字段/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '下一页' }));
    expect(screen.getByText('0 · 1 · 缺失 · 非有限')).toBeInTheDocument();
    expect(screen.getByText('m / body')).toBeInTheDocument();
    expect(screen.getByText('2 / 1 / 1')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '复制字段路径' }));
    expect(await screen.findByText('已复制')).toBeInTheDocument();
    expect(writeText).toHaveBeenCalledWith(path);
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'LiDAR' } });
    expect(screen.getByText('1 个字段')).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('仅可作奖励'));
    expect(screen.getByText('没有匹配的环境变量。')).toBeInTheDocument();
    expect(write).not.toHaveBeenCalled();
  } finally {
    if (original) Object.defineProperty(navigator, 'clipboard', original);
    else Reflect.deleteProperty(navigator, 'clipboard');
  }
});

it('never maps a named signal to feature_weight or partially applies a mixed trial', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  for (const result of [
    { mode: 'eval', hardware: { device: 'cpu' }, run_dir: 'demo' },
    { reward: 1, terms: {
      'delta[0]': { raw: 2, weight: 1, value: 2 },
      clearance: { raw: 0.5, weight: -2, value: -1 },
    } },
  ]) {
    vi.mocked(fetchOutput).mockResolvedValueOnce({
      type: 'string', value: JSON.stringify(result),
    } as Awaited<ReturnType<typeof fetchOutput>>);
  }
  write.mockClear();
  render(<RunResults id="editable" />);
  fireEvent.click(screen.getByRole('button', { name: '运行结果与梯度' }));
  const apply = await screen.findByRole('button', { name: '应用到奖励节点' });
  const delta = screen.getByRole('spinbutton', { name: 'delta[0] 试算权重' });
  fireEvent.change(delta, { target: { value: '2' } });
  expect(apply).toBeEnabled();
  fireEvent.change(screen.getByRole('spinbutton', { name: 'clearance 试算权重' }), { target: { value: '-4' } });
  expect(screen.getByRole('status', { name: '试算奖励' })).toHaveTextContent('2');
  expect(screen.getByText(/附加项仅供试算/)).toBeInTheDocument();
  expect(apply).toBeDisabled();
  fireEvent.click(apply);
  expect(write).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: '恢复原权重' }));
  fireEvent.change(delta, { target: { value: '2' } });
  fireEvent.click(apply);
  expect(write.mock.calls).toEqual([['reward', { feature_weight: 2 }]]);
});
