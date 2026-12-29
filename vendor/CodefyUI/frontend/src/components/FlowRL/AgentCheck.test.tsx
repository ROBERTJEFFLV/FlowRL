import { expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import * as control from './ControlBar';
import { useTabStore } from '../../store/tabStore';
import { AgentCheck, applyFix } from './AgentCheck';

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

it('shows the contract error once with both precise endpoints and joint repair advice', async () => {
  const store = useTabStore.getState();
  store.createTab({ activate:true });
  store.setNodes(['sensor','consumer'].map((id, x) => ({
    id, position:{x,y:0}, data:{type:'RLContract', label:'接口', params:{}},
  })) as ReturnType<typeof store.getActiveTab>['nodes']);
  const call = vi.spyOn(control, 'post').mockResolvedValue({
    ok:false, next:'重新预检', omitted:0, issues:[{
      code:'flowrl_contract_unit', node_id:'consumer', source:'sensor', source_port:'out',
      target:'consumer', target_port:'x', detail:'rad/s 和 m/s 不兼容。',
      suggestion:'将两端改为相同物理量和单位。', message:'重复的完整提示',
    }],
  });
  try {
    render(<AgentCheck />);
    fireEvent.click(screen.getByRole('button',{name:'Agent 接线预检'}));
    expect(await screen.findByText('flowrl_contract_unit')).toBeTruthy();
    expect(screen.getByText('接口（sensor.out） → 接口（consumer.x）')).toBeTruthy();
    expect(screen.getByText('rad/s 和 m/s 不兼容。')).toBeTruthy();
    expect(screen.getByText(/将两端改为相同物理量和单位/)).toBeTruthy();
    expect(screen.queryByText('重复的完整提示')).toBeNull();
    expect(screen.queryByRole('button',{name:'应用此接线'})).toBeNull();
  } finally {
    call.mockRestore();
  }
});
