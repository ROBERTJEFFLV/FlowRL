import { useState } from 'react';
import { useTabStore } from '../../store/tabStore';
import { post } from './ControlBar';
import styles from './AgentCheck.module.css';

type Fix = {
  source: string; sourceHandle: string; target: string; targetHandle: string; previous: string | null;
};
type Check = {
  ok: boolean; next: string; omitted: number;
  issues: Array<{message: string; node?: string; port?: string; repair?: Fix}>;
};
type Stamp = {id: string; revision: number};

// Reuse the editor's one-source rule, undo stack and downstream invalidation.
// Only a visible, unchanged, directly addressable connection can be repaired.
export function applyFix(snapshot: Stamp, fix: Fix) {
  const store = useTabStore.getState();
  const tab = store.getActiveTab();
  if (!tab || tab.readOnly || tab.status === 'running' || tab.subgraphStack.length ||
    snapshot.id !== tab.id || snapshot.revision !== tab.revision) return false;
  const {source, sourceHandle, target, targetHandle, previous} = fix;
  if (![source, target].every(id => tab.nodes.some(n => n.id === id && !n.data.bypassed))) return false;
  const current = tab.edges.filter(e => e.target === target && e.targetHandle === targetHandle);
  if (previous == null ? current.length > 0
    : current.length !== 1 || current[0].source !== source || current[0].sourceHandle !== previous) return false;
  store.onConnect({source, sourceHandle, target, targetHandle});
  return true;
}

export function AgentCheck() {
  const [state, setState] = useState<{stamp: Stamp; report: Check}>();
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState('');
  const active = useTabStore(s => s.tabs.find(t => t.id === s.activeTabId));
  const stale = state && (!active || state.stamp.id !== active.id || state.stamp.revision !== active.revision);
  const label = (id: string) => active?.nodes.find(n => n.id === id)?.data.label || id;
  const check = async () => {
    const store = useTabStore.getState();
    const tab = store.getActiveTab();
    const stamp = {id: tab.id, revision: tab.revision};
    setBusy(true);
    setNote('');
    setState(undefined);
    try {
      const report = await post<Check>('agent-check', store.getSerializedGraph());
      setState({stamp, report});
    } catch (e) {
      setNote(e instanceof Error ? e.message : '预检失败');
    } finally {
      setBusy(false);
    }
  };
  return <div className={styles.panel}>
    <div className={styles.row}>
      <button type="button" onClick={check} disabled={busy}>{busy ? '检查中…' : 'Agent 接线预检'}</button>
      <small>仅本机检查，不执行脚本或启动模拟器</small>
    </div>
    {stale && <small>图已改变，请重新预检。</small>}
    {state && !stale && <>
      <div className={styles.row}>
        <b>{state.report.ok ? '静态检查通过' : '待处理 ' + (state.report.issues.length + state.report.omitted) + ' 项'}</b>
        <button type="button" onClick={async () => {
          try {
            await navigator.clipboard.writeText(JSON.stringify(state.report));
            setNote('已复制节点 ID、邻近接线和静态诊断，未复制参数或脚本。');
          } catch { setNote('浏览器未允许复制，请用 --agent-check 查看 JSON。'); }
        }}>复制给 Agent</button>
      </div>
      {state.report.issues.map((issue, i) => {
        const f = issue.repair;
        return <div key={i} className={styles.issue}>
          {issue.node && <b>{label(issue.node)}{issue.port ? '.' + issue.port : ''}</b>}
          <div>{issue.message}</div>
          {f && !active?.subgraphStack?.length && <>
            <div>预览 · {label(f.source)}.{f.sourceHandle} → {label(f.target)}.{f.targetHandle}
              {f.previous && '（替换 .' + f.previous + '）'}</div>
            <button type="button" disabled={active?.readOnly || active?.status === 'running'}
              onClick={() => {
                const applied = applyFix(state.stamp, f);
                setNote(applied ? '已改一条连线。可在画布撤销，需重新预检。' : '接线已变化或不可编辑，请重新检查。');
              }}>应用此接线</button>
          </>}
        </div>;
      })}
      {state.report.omitted > 0 && <small>另有 {state.report.omitted} 项，修复后请重新检查。</small>}
      <small>{state.report.next}</small>
    </>}
    <div role="status">{note}</div>
  </div>;
}
