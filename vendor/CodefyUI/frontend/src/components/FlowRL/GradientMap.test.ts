import { expect, it } from 'vitest';
import { measuredLines } from './GradientMap';

it('keeps a detached branch distinct from zero and ignores ambiguous measurements', () => {
  const wires = ['actor','value','zero','missing','duplicate'].map(id =>
    ({id,source:'enc',sourceHandle:'out',target:id,targetHandle:'x'}));
  const rows = [
    {target:'actor.x', norm:3, state:'已求导'},
    {target:'value.x', norm:null, state:'无路径'},
    {target:'zero.x', norm:0, state:'零梯度'},
    {target:'duplicate.x', norm:2, state:'已求导'},
    {target:'duplicate.x', norm:1, state:'已求导'},
  ].map(r=>({...r, source:'enc.out'}));
  const result=measuredLines(wires,rows);
  expect(result.size).toBe(3);
  expect(result.get('actor')!.style.strokeWidth).toBe(6);
  expect(result.get('value')!.style.strokeDasharray).not.toBe(result.get('zero')!.style.strokeDasharray);
});

it('never paints one subgraph copy with an identically named path in another',()=>{
  const edges = [{id:'edge',source:'a',target:'b',sourceHandle:'y',targetHandle:'x'}];
  const rows = [
    {source:'one/cell/a.y',target:'one/cell/b.x',norm:0.3,state:'已求导'},
    {source:'two/cell/a.y',target:'two/cell/b.x',norm:null,state:'无路径'},
  ];
  expect(measuredLines(edges,rows).size).toBe(0);
  expect(measuredLines(edges,rows,'one/cell/').get('edge')!.label).toContain('0.3');
  expect(measuredLines(edges,rows,'two/cell/').get('edge')!.label).toBe('无路径');
  expect(measuredLines(edges,[...rows,rows[0]],'one/cell/').size).toBe(0);
});
