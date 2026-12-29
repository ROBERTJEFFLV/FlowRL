import { useNodeDefStore } from '../../store/nodeDefStore';
import type { GraphOp } from '../../plugins/ops';
import type { NodeDefinition } from '../../types';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { apiFetch } from '../../api/_auth';
import { useTabStore } from '../../store/tabStore';
import * as workspace from '../../utils/workspaceLock';
import { CanvasShare } from './CanvasShare';

vi.mock('../../api/_auth', async importOriginal => ({
  ...await importOriginal<typeof import('../../api/_auth')>(), apiFetch: vi.fn(),
}));
const request = vi.mocked(apiFetch);
const store = useTabStore.getState;
const tab = () => store().getActiveTab();
const grant = { canvas_id: 'one', lease: 'private-lease' };
const payload = (index: number) => JSON.parse(String(request.mock.calls[index][1]?.body));
const actions = () => request.mock.calls.map(([url]) => url.split('/').pop());
async function click(name: string) {
  await act(async () => { fireEvent.click(screen.getByRole('button', { name })); });
}
async function show() {
  const mounted = render(<CanvasShare />);
  await click('AI 编辑');
  return mounted;
}

beforeEach(() => {
  vi.useFakeTimers();
  request.mockReset().mockImplementation(async url => Response.json(url.endsWith('/share') ? grant : { ok: true }));
  useTabStore.setState({ tabs: [], activeTabId: '' });
  store().addTab('top');
  store().addNode({
    node_name: 'RLInput', description: '', category: 'FlowRL', inputs: [], outputs: [], params: [],
  }, { x: 1, y: 1 });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

it('waits for consent, reports edits and saves, and never takes an undo step on a heartbeat', async () => {
  const original = tab();
  await show();
  expect(request).not.toHaveBeenCalled();
  await click('分享当前画布');
  expect(tab()).toBe(original);
  expect(screen.getByRole('status').textContent).toContain('正在分享');
  expect(document.body.textContent).not.toContain(grant.lease);
  expect(payload(0).snapshot.unsaved).toBe(true);
  await act(async () => { store().markTabSaved(tab().id, tab().revision); });
  expect(payload(1).snapshot.unsaved).toBe(false);
  await act(async () => { store().setNodeModule(tab().nodes[0].id, 'actor'); });
  expect(payload(2).snapshot.nodes[0].module_override).toBe('actor');
  const edited = tab();
  await click('关闭');
  await act(async () => vi.advanceTimersByTimeAsync(3000).then(() => {}));
  expect(actions()).toEqual(['share', 'update', 'update', 'update']);
  expect(tab()).toBe(edited);
  await click('AI 编辑');
  await click('停止分享');
  expect(actions()[4]).toBe('stop');
  expect(payload(4)).toEqual(grant);
  expect(request.mock.calls[4][1]?.keepalive).toBe(true);
  await act(async () => vi.advanceTimersByTimeAsync(14000).then(() => {}));
  expect(request).toHaveBeenCalledTimes(5);
});

it.each(['tab', 'nested', 'pagehide', 'unmount', 'lock'])('revokes on %s and never follows another tab', async reason => {
  let allowed = true;
  const listeners = new Set<() => void>();
  vi.spyOn(workspace, 'getWorkspaceLock').mockReturnValue({
    canWrite: () => allowed,
    subscribe(fn: () => void) { listeners.add(fn); return () => listeners.delete(fn); },
  } as unknown as workspace.WorkspaceLock);
  const mounted = await show();
  await click('分享当前画布');
  await act(async () => {
    if (reason === 'tab') store().addTab('other');
    if (reason === 'nested') useTabStore.setState({ tabs: [{ ...tab(), subgraphStack: [{} as never] }] });
    if (reason === 'pagehide') window.dispatchEvent(new Event('pagehide'));
    if (reason === 'unmount') mounted.unmount();
    if (reason === 'lock') { allowed = false; [...listeners].forEach(fn => fn()); }
  });
  expect(actions()).toEqual(['share', 'stop']);
  expect(payload(1)).toEqual(grant);
  if (reason === 'nested' || reason === 'lock') expect(screen.getByText('分享当前画布')).toHaveProperty('disabled', true);
});

it('revokes a late grant after cancellation without affecting a new share', async () => {
  let resolve!: (r: Response) => void;
  request.mockReturnValueOnce(new Promise<Response>(done => { resolve = done; }));
  await show();
  await click('分享当前画布');
  await click('停止分享');
  await click('分享当前画布');
  const old = { canvas_id: 'previous', lease: 'old' };
  await act(async () => resolve(Response.json(old)));
  expect(actions()).toEqual(['share', 'share', 'stop']);
  expect(payload(2)).toEqual(old);
  expect(screen.getByRole('status').textContent).toContain('正在分享');
});

it('coalesces pending edits and stops after a restart without re-sharing', async () => {
  await show();
  await click('分享当前画布');
  let resolve!: (r: Response) => void;
  request.mockReturnValueOnce(new Promise<Response>(done => { resolve = done; }));
  await act(async () => {
    for (const name of ['actor', 'critic', 'user:视觉']) store().setNodeModule(tab().nodes[0].id, name);
  });
  expect(actions()).toEqual(['share', 'update']);
  request.mockResolvedValueOnce(new Response('', { status: 409 }));
  await act(async () => resolve(Response.json({ ok: true })));
  expect(payload(2).snapshot.nodes[0].module).toBe('user:视觉');
  expect(screen.getByRole('status').textContent).toContain('失效');
  await act(async () => vi.advanceTimersByTimeAsync(14000).then(() => {}));
  expect(actions()).toEqual(['share', 'update', 'update', 'stop']);
});

it('resumes the original lease after a 66 second offline interval', async () => {
  await show();
  await click('分享当前画布');
  await act(async () => {
    window.dispatchEvent(new Event('offline'));
    await vi.advanceTimersByTimeAsync(66000);
  });
  expect(actions()).toEqual(['share']);
  expect(screen.getByRole('status').textContent).toContain('同步延迟');
  await act(async () => { window.dispatchEvent(new Event('online')); });
  expect(actions()).toEqual(['share', 'update']);
  expect(payload(1)).toMatchObject(grant);
  expect(screen.getByRole('status').textContent).toContain('正在分享');
});

it('only retries revocation when sharing was stopped offline', async () => {
  await show();
  await click('分享当前画布');
  await act(async () => { window.dispatchEvent(new Event('offline')); });
  request.mockRejectedValueOnce(new TypeError('offline'));
  await click('停止分享');
  await act(async () => {
    window.dispatchEvent(new Event('online'));
    await vi.advanceTimersByTimeAsync(66000);
  });
  expect(actions()).toEqual(['share', 'stop', 'stop']);
  expect(payload(2)).toEqual(grant);
  expect(screen.getByRole('status').textContent).toContain('未分享');
});

it('rejects a sensitive module name locally and sends no partial snapshot', async () => {
  store().setNodeModule(tab().nodes[0].id, 'user:my/path');
  await show();
  await click('分享当前画布');
  expect(request).not.toHaveBeenCalled();
  expect(screen.getByRole('status').textContent).toContain('敏感内容');
  expect(screen.getByRole('status').textContent).not.toContain('my/path');
});

it('ends consent before installing a new unbound graph in the very same tab', async () => {
  const previous = tab();
  store().loadGraphDocument({ nodes: [], edges: [], boundFile: null });
  await show();
  await click('分享当前画布');
  expect(payload(0).snapshot.nodes).toEqual([]);
  await act(async () => {
    store().loadGraphDocumentInto(previous.id, { nodes: previous.nodes, edges: [], boundFile: null });
    await vi.advanceTimersByTimeAsync(4000);
  });
  expect(tab().id).toBe(previous.id);
  expect(tab().nodes).toHaveLength(1);
  expect(actions()).toEqual(['share', 'stop']);
  expect(payload(1)).toEqual(grant);
});

const operations: GraphOp[] = [
  { op: 'add_node', node_type: 'RLInput', ref: 'newInput' },
  { op: 'add_node', node_type: 'RLDetach', ref: 'stop' },
  { op: 'set_module', node_id: 'stop', module: 'critic' },
  { op: 'connect', source: 'newInput', source_handle: 'vector', target: 'stop', target_handle: 'x' },
];

const script: NodeDefinition = {
  node_name:'PythonScript', description:'', category:'Utility', inputs:[], outputs:[],
  params:[
    {name:'code', param_type:'code', default:'', description:'', options:[], min_value:null, max_value:null},
    {name:'output_ports', param_type:'int', default:1, description:'', options:[], min_value:1, max_value:8},
  ],
};
const rewardNode: NodeDefinition = {
  node_name: 'FlowRLReward', description: '', category: 'FlowRL',
  inputs: [{name: 'signal', data_type:'ANY', description:'', optional: true}], outputs: [],
  params: [{name: 'reward_terms', param_type: 'string', default: '[]',
    description: '', options: [], min_value: null, max_value: null}],
};

async function propose(ops: GraphOp[] = operations, hidden = false) {
  const port = (name: string) => ({ name, data_type: 'ANY', description: '', optional: false });
  const base = { description: '', category: 'FlowRL', params: [] };
  useNodeDefStore.setState({ definitions: [
    script, rewardNode,
    { ...base, node_name: 'FlowRLEnvData', inputs: [], outputs: [port('signal')] },
    { ...base, node_name: 'RLInput', inputs: [], outputs: [port('vector')] },
    { ...base, node_name: 'RLDetach', inputs: [port('x')], outputs: [port('out')] },
  ] });
  const proposal = {
    plan_id: 'plan', canvas_id: grant.canvas_id, revision: tab().revision,
    operations: ops, diff: ['在价值分支插入节点'], warnings: ['静态检查不执行图'],
  };
  let delivered = true;
  request.mockImplementation(async (url, init) => {
    if (url.endsWith('/share')) return Response.json(grant);
    const body = JSON.parse(String(init?.body));
    if (body.receipt) delivered = false;
    return Response.json({ ok: true, pending: delivered ? proposal : null });
  });
  await show();
  await click('分享当前画布');
  if (hidden) await click('关闭');
  await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
}

function receipts() {
  return request.mock.calls.flatMap((_, i) => payload(i).receipt ? [payload(i)] : []);
}

it('displays pending operations without writing, confirms once, and undoes the whole transaction', async () => {
  const before = tab();
  await propose(operations, true);
  expect(actions()).toEqual(['share', 'update']);
  expect(screen.getByText(/AI 编辑 · 待审/)).toBeTruthy();
  await click('AI 编辑');
  expect(screen.getByText('在价值分支插入节点')).toBeTruthy();
  expect(screen.getByText('静态检查不执行图')).toBeTruthy();
  expect(payload(2).displayed_plan_id).toBe('plan');
  expect(tab()).toBe(before);
  expect(receipts()).toEqual([]);
  await click('确认应用');
  expect(tab().nodes).toHaveLength(before.nodes.length + 2);
  expect(tab().nodes[tab().nodes.length - 1]?.data.flowrlModule).toBe('critic');
  expect(tab().edges).toHaveLength(1);
  expect(tab().undoStack).toHaveLength(before.undoStack.length + 1);
  expect(tab().revision).toBe(before.revision + 1);
  expect(tab().savedRevision).toBe(before.savedRevision);
  expect(actions()[3]).toBe('check');
  expect(payload(3)).toMatchObject({...grant, plan_id: 'plan', snapshot: {revision: before.revision}});
  expect(payload(4)).toMatchObject({receipt: {plan_id: 'plan', status: 'applied'}, snapshot: {revision: tab().revision}});
  expect(receipts()).toHaveLength(1);
  await click('撤销本次修改');
  expect(tab().nodes.map(n => n.id)).toEqual(before.nodes.map(n => n.id));
  expect(tab().edges).toEqual(before.edges);
  expect(tab().undoStack).toHaveLength(before.undoStack.length);
  expect(receipts()).toHaveLength(1);
});

it('rejects without writing or asking for confirmation clearance', async () => {
  const before = tab();
  await propose();
  await click('拒绝');
  expect(tab()).toBe(before);
  expect(actions()).not.toContain('check');
  expect(receipts().map(p => p.receipt)).toEqual([{plan_id:'plan', status:'rejected'}]);
});

it('discards a batch with a bad operation even between two good ones', async () => {
  const before = tab();
  await propose([operations[0], {op:'set_module',node_id:'missing',module:'actor'}, operations[1]]);
  await click('确认应用');
  expect(tab()).toBe(before);
  expect(receipts().map(p => p.receipt.status)).toEqual(['failed']);
});

it('rechecks the graph after the async confirmation guard and never writes over a changed revision', async () => {
  const before = tab();
  await propose();
  let resolve!: (response: Response) => void;
  request.mockReturnValueOnce(new Promise<Response>(done => { resolve = done; }));
  await click('确认应用');
  await act(async () => { store().setNodeModule(tab().nodes[0].id, 'frontend'); });
  await act(async () => { resolve(Response.json({ok:true})); });
  expect(tab().nodes).toHaveLength(before.nodes.length);
  expect(tab().nodes[0].data.flowrlModule).toBe('frontend');
  expect(tab().undoStack).toHaveLength(before.undoStack.length + 1);
  expect(receipts().map(p => p.receipt.status)).toEqual(['conflict']);
});

it('never applies after consent was revoked during the final check', async () => {
  const before = tab();
  await propose();
  let resolve!: (response: Response) => void;
  request.mockReturnValueOnce(new Promise<Response>(done => { resolve = done; }));
  await click('确认应用');
  await click('停止分享');
  await act(async () => { resolve(Response.json({ok:true})); });
  expect(tab()).toBe(before);
  expect(actions().slice(-1)[0]).toBe('stop');
  expect(receipts()).toEqual([]);
});

it('does not mark a hidden proposal displayed until the panel is actually visible', async () => {
  const visibility = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden');
  await propose();
  expect(actions()).toEqual(['share','update']);
  vi.setSystemTime(Date.now() + 66000);
  visibility.mockReturnValue('visible');
  await act(async () => { document.dispatchEvent(new Event('visibilitychange')); });
  expect(actions().slice(2).every(a => a === 'update')).toBe(true);
  expect(payload(actions().length - 1)).toMatchObject({...grant, displayed_plan_id: 'plan'});
  expect(receipts()).toEqual([]);
  expect(screen.getByRole('button',{name:'确认应用'})).toBeTruthy();
});

it('requires a second manual confirmation after a network failure during the last check', async () => {
  const before = tab();
  await propose();
  request.mockRejectedValueOnce(new TypeError('network'));
  await click('确认应用');
  expect(screen.getByRole('status').textContent).toContain('同步延迟');
  await act(async () => { await vi.advanceTimersByTimeAsync(66000); });
  expect(actions().filter(x => x === 'check')).toHaveLength(1);
  expect(tab()).toBe(before);
  expect(receipts()).toEqual([]);
  await click('确认应用');
  expect(tab().revision).toBe(before.revision + 1);
  expect(receipts().map(p => p.receipt.status)).toEqual(['applied']);
});

it('retries an interrupted receipt without submitting or applying the batch twice', async () => {
  const before = tab();
  await propose();
  request.mockResolvedValueOnce(Response.json({ok:true})).mockRejectedValueOnce(new TypeError('offline'));
  await click('确认应用');
  await act(async () => { await vi.advanceTimersByTimeAsync(6000); });
  expect(actions().filter(x => x === 'check')).toHaveLength(1);
  expect(receipts().map(p => p.receipt)).toEqual(Array(2).fill({plan_id:'plan',status:'applied'}));
  expect(tab().revision).toBe(before.revision + 1);
  expect(tab().undoStack).toHaveLength(before.undoStack.length + 1);
});

it('does not re-share on a missing lease after a service restart', async () => {
  await propose();
  request.mockResolvedValueOnce(new Response('',{status:404}));
  await act(async () => { await vi.advanceTimersByTimeAsync(66000); });
  expect(actions().filter(a => a === 'share')).toHaveLength(1);
  expect(screen.queryByRole('button',{name:'确认应用'})).toBeNull();
  expect(screen.getByRole('status').textContent).toContain('失效');
});

const sampleCode = 'def run(inputs, params):\n    return {"out1": inputs["in1"]}';
const scriptPlan: GraphOp[] = [
  {op:'add_node',node_type:'PythonScript',ref:'first',params:{code:sampleCode, output_ports:2}},
  {op:'add_node',node_type:'PythonScript',ref:'second',params:{code:sampleCode}},
  {op:'connect',source:'first',source_handle:'out2',target:'second',target_handle:'in1'},
];

it('displays both proposed scripts and the exact wire, applies once and never sends code by default', async () => {
  const before = tab();
  await propose(scriptPlan);
  const view = screen.getByRole('region',{name:'脚本改动'});
  expect(view.querySelectorAll('pre code')).toHaveLength(2);
  expect(view.querySelector('pre code')?.textContent).toBe(sampleCode);
  expect(view.textContent).toContain('first.out2 → second.in1');
  expect(tab()).toBe(before);
  await click('确认应用');
  expect(tab().nodes).toHaveLength(before.nodes.length + 2);
  expect(tab().edges[0]).toMatchObject({sourceHandle:'out2', targetHandle:'in1'});
  expect(tab().nodes.find(n => n.id === tab().edges[0].source)?.data.params.code).toBe(sampleCode);
  expect(JSON.stringify(request.mock.calls)).not.toContain('def run');
  await click('撤销本次修改');
  expect(tab().nodes.map(n => n.id)).toEqual(before.nodes.map(n => n.id));
  expect(tab().edges).toEqual(before.edges);
});

it('discards a script edit if shrinking a port would implicitly cut a wire', async () => {
  const before = tab();
  await propose([...scriptPlan, {op:'set_params',node_id:'first',params:{output_ports:1}}]);
  await click('确认应用');
  expect(tab()).toBe(before);
  expect(receipts()[0].receipt.status).toBe('failed');
});

it('requires separate consent for existing code, revokes immediately, and starts each share with it off', async () => {
  useNodeDefStore.setState({definitions:[script]});
  store().addNode(script,{x:0,y:0});
  const id = tab().nodes[1].id;
  store().updateNodeParams(id,{code:sampleCode});
  await show();
  await click('分享当前画布');
  const checkbox = () => screen.getByRole('checkbox',{name:'允许读取已有脚本源码'});
  expect(checkbox()).toHaveProperty('checked',false);
  expect(JSON.stringify(payload(0))).not.toContain('def run');
  await act(async () => { fireEvent.click(checkbox()); });
  expect(payload(1).script_sources).toEqual({[id]:sampleCode});
  expect(JSON.stringify(payload(1).snapshot)).not.toContain('def run');
  await act(async () => { fireEvent.click(checkbox()); });
  expect(payload(2)).not.toHaveProperty('script_sources');
  await act(async () => { fireEvent.click(checkbox()); });
  await click('停止分享');
  await click('分享当前画布');
  expect(checkbox()).toHaveProperty('checked',false);
  expect(payload(5)).not.toHaveProperty('script_sources');
});

const clearance = {name:'净空', source:'next/lidar/clearance', weight:-0.25, op:'tanh'};
const terms = JSON.stringify([clearance]);

it('shows the complete proposed reward, waits for consent, and undoes exactly once', async () => {
  store().addNode(rewardNode, {x:0,y:0});
  const id = tab().nodes[1].id;
  store().updateNodeParams(id, {reward_terms:terms});
  const before = tab();
  const edited = {...clearance, weight:-0.5};
  await propose([{op:'set_params', node_id:id, params:{reward_terms:JSON.stringify([edited])}}]);
  const region = screen.getByRole('region', {name:'奖励改动'});
  expect(region.textContent).toContain('next/lidar/clearance');
  expect(region.textContent).toContain('-0.5');
  expect(tab()).toBe(before);
  await click('确认应用');
  expect(tab().undoStack).toHaveLength(before.undoStack.length + 1);
  expect(receipts()[0].snapshot.nodes[1].reward_terms).toEqual([edited]);
  await click('撤销本次修改');
  expect(tab().nodes[1].data.params.reward_terms).toBe(terms);
  expect(tab().undoStack).toHaveLength(before.undoStack.length);
});

it('does not replace an unreadable declaration with a valid proposal', async () => {
  store().addNode(rewardNode, {x:0,y:0});
  const id = tab().nodes[1].id;
  store().updateNodeParams(id, {reward_terms:'[bad'});
  const before = tab();
  await propose([{op:'set_params',node_id:id,params:{reward_terms:terms}}]);
  expect(payload(0).snapshot.nodes[1]).not.toHaveProperty('reward_terms');
  await click('确认应用');
  expect(receipts()[0].receipt.status).toBe('failed');
  expect(tab()).toBe(before);
});

it('refuses a signal connection when a named reward array would also be active', async () => {
  const before = tab();
  await propose([
    {op:'add_node',node_type:'FlowRLEnvData',ref:'feed'},
    {op:'add_node',node_type:'FlowRLReward',ref:'reward',params:{reward_terms:terms}},
    {op:'connect',source:'feed',source_handle:'signal',target:'reward',target_handle:'signal'},
  ]);
  await click('确认应用');
  expect(receipts()[0].receipt.status).toBe('failed');
  expect(tab()).toBe(before);
});
