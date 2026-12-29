import { beforeEach, expect, it } from 'vitest';
import type { GraphOp } from '../../plugins/ops';
import { useTabStore } from '../../store/tabStore';
import { useNodeDefStore } from '../../store/nodeDefStore';
import { resolveSerializedNodes } from '../../utils';
import type { NodeDefinition, ParamDefinition } from '../../types';
import { commitReview, reviewContent } from './canvasReview';

const param: ParamDefinition = {
  name:'b', param_type:'float', description:'', default:0, min_value:-10, max_value:10, options:[],
};
const definition = (node_name: string, params: ParamDefinition[] = []): NodeDefinition => {
  const port = (name:string) => ({name, data_type:'TENSOR', description:'', optional:false});
  return {node_name, category:'FlowRL', description:'', params, inputs:[port('x')], outputs:[port('out')]};
};
const defs = [definition('RLLayer'),definition('RLSum',[param]),definition('RLDetach')];
const store = useTabStore.getState;
const tab = () => store().getActiveTab();
const connect = (source:string, target:string):GraphOp => ({
  op:'connect', source, target, source_handle:'out', target_handle:'x',
});
const disconnect:GraphOp = {op:'remove_edge',source:'dense',source_handle:'out',target:'critic',target_handle:'x'};
function commit(operations:GraphOp[]) {
  const current = tab();
  return commitReview(current, {
    canvas_id:'current', plan_id:'one', revision:current.revision, warnings:[], diff:[], operations,
  }, reviewContent(current));
}

beforeEach(() => {
  useNodeDefStore.setState({definitions:defs});
  useTabStore.setState({tabs:[], activeTabId:''});
  store().addTab('test');
  store().loadGraphDocument({
    nodes:resolveSerializedNodes([
      ...['dense','actor','critic'].map(id => ({id,type:'RLLayer',data:{params:{label:id}}})),
      {id:'loss',type:'RLSum',data:{params:{b:-0.3}}},
    ],defs,[]),
    edges:['actor','critic'].map(target => ({
      id:'to-' + target,source:'dense', sourceHandle:'out',target,targetHandle:'x',
    })), boundFile:null,
  });
});

it('applies expanded insertion on the critic branch and a negative weight change as one undo', () => {
  const before = tab();
  expect(commit([
    disconnect, {op:'add_node',node_type:'RLDetach',ref:'stop'},
    connect('dense','stop'),connect('stop','critic'),
    {op:'set_params',node_id:'loss',params:{b:-0.6}},
  ])).toBe('applied');
  expect(tab().edges[0]).toBe(before.edges[0]);
  expect(tab().edges).toHaveLength(3);
  expect(tab().nodes.find(n => n.id === 'loss')?.data.params.b).toBe(-0.6);
  store().undo();
  expect(tab().nodes.map(n => n.data.params)).toEqual(before.nodes.map(n => n.data.params));
  expect(tab().edges).toEqual(before.edges);
});

it('checks final topology after expansion and refuses invalid batches without an undo frame', () => {
  const before = tab();
  for (const ops of [
    [connect('critic','dense')],
    [connect('actor','critic')],
    [connect('dense','actor')],
    [{op:'set_params',node_id:'loss',params:{b:-11}}],
    [disconnect,{op:'connect',source:'actor',source_handle:'missing',target:'critic',target_handle:'x'}],
    Array(97).fill({op:'set_module',node_id:'actor',module:'critic'}),
  ] as GraphOp[][]) {
    expect(commit(ops)).toBe('failed');
    expect(tab()).toBe(before);
  }
});

it('checks the final handles against the registry even if a cached definition still has a port', () => {
  const before = tab();
  useNodeDefStore.setState({definitions:[{...defs[0],outputs:[]},...defs.slice(1)]});
  expect(commit([{op:'set_module',node_id:'actor',module:'actor'}])).toBe('failed');
  expect(tab()).toBe(before);
});
