import { expect,it } from 'vitest';
import { runVersion } from '../../utils/flowrlRun';
import { firstDifference, type CanvasTrace, identityWarnings } from './TraceExplorer';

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
