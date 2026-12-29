import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { Connection, Edge } from '@xyflow/react';
import type { AppNode } from '../../types';
import { livePorts } from '../../utils/livePorts';
import { occupantsOf } from '../../utils/occupiedInput';
import { isModuleOverride, MODULE_ROLES, type Architecture } from './architecture';
import { moduleTitle } from './ModuleOverview';
import css from './ModuleConnections.module.css';

interface Props {
  nodes: AppNode[];
  edges: Edge[];
  moduleId: string;
  graph: Architecture;
  readOnly: boolean;
  onConnect: (connection: Connection) => void;
  isValid: (connection: Connection) => boolean;
  onRemove: (id: string) => void;
  onAssign: (id: string, role: string) => void;
}

export function ModuleConnections(props: Props) {
  const [open, setOpen] = useState(false);
  const disabled = props.readOnly || !props.nodes.length;
  useEffect(() => { if (disabled) setOpen(false); }, [disabled]);
  return <>
    <button type="button" disabled={disabled} onClick={() => setOpen(true)}>接线与分组</button>
    {open && !disabled && createPortal(
      <Editor key={props.moduleId} {...props} close={() => setOpen(false)} />, document.body,
    )}
  </>;
}

function Editor({ nodes, edges, graph, isValid, onConnect, onRemove, onAssign, close }:
  Props & { close: () => void }) {
  const modal = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = modal.current!;
    if (dialog.showModal) dialog.showModal();
    else dialog.open = true;
    return () => dialog.close?.();
  }, []);
  const [source, setSource] = useState('');
  const [target, setTarget] = useState('');
  const [sourceHandle, setOutput] = useState('');
  const [targetHandle, setInput] = useState('');
  const [removeId, setRemoveId] = useState('');
  const [id, setId] = useState('');
  const [role, setRole] = useState('auto');
  const [name, setName] = useState('');
  const choices = nodes.filter(n => n.type !== 'noteNode');
  const byId = new Map(choices.map(n => [n.id, n]));
  const from = byId.get(source), to = byId.get(target);
  const trigger = from?.type === 'start' || from?.data.type === 'Start';
  const outputs = !from ? [] : trigger ? ['trigger'] : livePorts(from).outputs.map(p => p.name);
  const inputs = !to || to.type === 'start' || to.data.type === 'Start' ? []
    : trigger ? ['__trigger'] : livePorts(to).inputs.map(p => p.name);
  const wire = { source, target, sourceHandle, targetHandle };
  const ready = outputs.includes(sourceHandle) && inputs.includes(targetHandle);
  const valid = ready && source !== target && isValid(wire);
  const occupied = ready ? occupantsOf(edges, wire) : [];
  const group = role === 'user' ? 'user:' + name : role;
  const canAssign = byId.has(id) && (group === 'auto' || isModuleOverride(group))
    && group !== (byId.get(id)?.data.flowrlModule ?? 'auto');
  const canRemove = removeId && edges.filter(e => e.id === removeId).length === 1;
  const nodeOptions = choices.map(n => <option key={n.id} value={n.id}>
    {moduleTitle(graph.moduleByNode[n.id] ?? 'other')} · {n.data.label || n.data.type} · {n.id}
  </option>);
  const describe = (e: Edge) =>
    `${e.source}.${e.sourceHandle ?? ''} → ${e.target}.${e.targetHandle ?? ''}`;
  function chooseNode(nodeId: string) {
    setId(nodeId);
    const current = byId.get(nodeId)?.data.flowrlModule;
    const value = isModuleOverride(current) ? current : 'auto';
    setRole(value.startsWith('user:') ? 'user' : value);
    setName(value.startsWith('user:') ? value.slice(5) : '');
  }

  return <dialog ref={modal} aria-label="接线与分组" className={css.dialog}
    onCancel={close} onMouseDown={e => e.stopPropagation()}
    onKeyDown={e => { e.stopPropagation(); if (e.key === 'Escape') close(); }}>
    <header><strong>接线与分组</strong>
      <button type="button" onClick={close}>关闭</button>
    </header>
    <section>
      <div className={css.row}>
        <label>来源节点<select aria-label="来源节点" value={source} onChange={e => {
          setSource(e.target.value); setOutput(''); setInput('');
        }}><option value="">选择输出节点</option>{nodeOptions}</select></label>
        <label>输出端口<select aria-label="输出端口" value={sourceHandle}
          onChange={e => setOutput(e.target.value)}>
          <option value="">选择端口</option>{outputs.map(p => <option key={p}>{p}</option>)}
        </select></label>
      </div>
      <div className={css.row}>
        <label>目标节点<select aria-label="目标节点" value={target} onChange={e => {
          setTarget(e.target.value); setInput('');
        }}><option value="">选择输入节点</option>{nodeOptions}</select></label>
        <label>输入端口<select aria-label="输入端口" value={targetHandle}
          onChange={e => setInput(e.target.value)}>
          <option value="">选择端口</option>{inputs.map(p => <option key={p}>{p}</option>)}
        </select></label>
      </div>
      {ready && !valid && <span role="alert">重复连线或端口不兼容</span>}
      {valid && occupied.map(e => <span role="status" key={e.id}>已占用，替换前需确认 · {describe(e)}</span>)}
      <button disabled={!valid} type="button" onClick={() => {
        if (valid) { close(); onConnect(wire); }
      }}>连接</button>
    </section>
    <section>
      <label>已有连线<select aria-label="已有连线" value={removeId}
        onChange={e => setRemoveId(e.target.value)}>
        <option value="">按端口与连线 ID 选择</option>
        {edges.map(e => <option key={e.id} value={e.id}>{describe(e)} · {e.id}</option>)}
      </select></label>
      <button type="button" disabled={!canRemove} onClick={() => {
        if (canRemove) { close(); onRemove(removeId); }
      }}>删除选中连线</button>
    </section>
    <section>
      <div className={css.row}>
        <label>分组节点<select aria-label="分组节点" value={id} onChange={e => chooseNode(e.target.value)}>
          <option value="">选择节点</option>{nodeOptions}
        </select></label>
        <label>模块归属<select aria-label="模块归属" value={role} onChange={e => setRole(e.target.value)}>
          <option value="auto">自动推断</option>
          {MODULE_ROLES.map(r => <option key={r} value={r}>{moduleTitle(r)}</option>)}
          <option value="user">自定义分组</option>
        </select></label>
      </div>
      {role === 'user' && <label>自定义名称<input aria-label="自定义名称" value={name}
        placeholder="同名分组会合并" onChange={e => setName(e.target.value)} /></label>}
      {role === 'user' && !isModuleOverride(group) &&
        <span role="status">使用 1–48 个字符，首尾不能有空格。</span>}
      <button type="button" disabled={!canAssign} onClick={() => {
        if (canAssign) { close(); onAssign(id, group); }
      }}>应用分组</button>
    </section>
  </dialog>;
}
