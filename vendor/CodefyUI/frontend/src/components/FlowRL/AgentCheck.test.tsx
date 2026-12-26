import { expect, it } from 'vitest';
import { useTabStore } from '../../store/tabStore';
import { applyFix } from './AgentCheck';

it('repairs one reviewed endpoint, preserves history and refuses stale edits', () => {
  const store = useTabStore.getState();
  store.createTab({ activate:true });
  store.setNodes(['in','shared'].map((id, x) => ({
    id, position:{x,y:0}, data:{type:'RLInput', label:id, params:{}},
  })) as ReturnType<typeof store.getActiveTab>['nodes']);
  const fix = {source:'in', target:'shared', targetHandle:'x', sourceHandle:'vector', previous:'next'};
  store.onConnect({...fix, sourceHandle:'next'});
  const stamp = store.getActiveTab();
  expect(applyFix(stamp, {...fix, previous:'critic'})).toBe(false);
  expect(applyFix(stamp, fix)).toBe(true);
  expect(store.getActiveTab().edges.map(e=>e.sourceHandle)).toEqual(['vector']);
  expect(applyFix(stamp, fix)).toBe(false);
  store.undo();
  expect(store.getActiveTab().edges.map(e=>e.sourceHandle)).toEqual(['next']);
  expect(applyFix(stamp, fix)).toBe(false);
});
