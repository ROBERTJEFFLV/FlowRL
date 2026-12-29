import { publicRewardTerms } from './rewardDeclarations';
import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { createPortal } from 'react-dom';
import { apiFetch, PROJECT_CHANGED_EVENT } from '../../api/_auth';
import { useNodeDefStore } from '../../store/nodeDefStore';
import { onDocumentEnd, useTabStore } from '../../store/tabStore';
import { getWorkspaceLock } from '../../utils/workspaceLock';
import { canvasSnapshot, scriptSources } from './canvasSnapshot';
import {
  commitReview, isReviewPlan, reviewContent, undoReview,
  type Receipt, type ReviewPlan, type ReviewStatus,
} from './canvasReview';
import css from './CanvasShare.module.css';

interface Grant { canvas_id: string; lease: string }
type Phase = 'idle' | 'pending' | 'active' | 'delayed' | 'expired' | 'blocked';
const DAY = 24 * 60 * 60 * 1000;
class ShareRefused extends Error {}
interface Session {
  close?: () => void;
  shareScripts?: (enabled: boolean) => void;
  displayed?: (plan: ReviewPlan) => void;
  decide?: (plan: ReviewPlan, approve: boolean) => void;
}
interface Review {
  plan?: ReviewPlan;
  busy?: boolean;
  status?: ReviewStatus;
  undoVersion?: number;
}
const messages = {
  applied: '已应用整批修改。尚未保存，可一次撤销。',
  rejected: '已拒绝，画布未改动。',
  failed: '操作校验失败，整批修改均未应用。',
  conflict: '画布或权限已变化，方案未应用。请重新预览。',
};
const subscribeNone = () => () => {};
const writable = () => getWorkspaceLock()?.canWrite() !== false;

async function post(action: 'share' | 'update' | 'stop' | 'check', body: unknown, signal?: AbortSignal) {
  const res = await apiFetch('/api/flowrl/canvas/' + action, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
    body: JSON.stringify(body), keepalive: action === 'stop',
  });
  if (res.status >= 400 && res.status < 500 && res.status !== 408 && res.status !== 429) {
    throw new ShareRefused('Canvas sharing refused');
  }
  if (!res.ok) throw new Error('Canvas sharing unavailable');
  if (action !== 'stop') return res.json();
}

// A stop can outlive its tab. Retain only the revocation credentials in
// memory, and only until the server acknowledges or the orphan expires.
function release(key: Grant) {
  const until = Date.now() + DAY;
  let retry: number;
  let sending = false;
  function clear() {
    window.removeEventListener('online', send);
    window.clearTimeout(retry);
  }
  async function send() {
    if (sending) return;
    if (Date.now() >= until) return clear();
    sending = true;
    window.clearTimeout(retry);
    try {
      await post('stop', key);
      clear();
    } catch (error) {
      if (error instanceof ShareRefused) return clear();
      retry = window.setTimeout(send, 15000);
    } finally {
      sending = false;
    }
  }
  window.addEventListener('online', send);
  void send();
}

// A lease belongs to one explicit click and one top-level tab. Never store
// its credentials in the document, browser storage, URL, or component markup.
function begin(tabId: string, ticket: Session, notify: (phase: Phase, revision?: number) => void,
    review: (state: Review) => void) {
  const initial = useTabStore.getState().getTab(tabId)!;
  let grant: Grant | undefined;
  let stopped = false;
  let pending = false;
  let queued = false;
  let acknowledged = Date.now();
  let offline = false;
  let includeScripts = false;
  let inflight: AbortController | undefined;
  let plan: ReviewPlan | undefined;
  let original = '';
  let displayed: string | undefined;
  let decision: boolean | undefined;
  let receipt: Receipt | undefined;

  function current() {
    const store = useTabStore.getState();
    const tab = store.getTab(tabId);
    if (!tab || store.activeTabId !== tabId || tab.subgraphStack.length ||
        tab.projectOrigin !== initial.projectOrigin || !writable()) return;
    return tab;
  }

  function stop(reason: Phase = 'idle') {
    if (stopped) return;
    stopped = true;
    clearInterval(timer);
    offTab();
    offDocument();
    offDefinitions();
    offLock?.();
    window.removeEventListener('pagehide', close);
    window.removeEventListener('offline', disconnect);
    window.removeEventListener('online', resume);
    window.removeEventListener('pageshow', resume);
    document.removeEventListener('visibilitychange', visible);
    window.removeEventListener(PROJECT_CHANGED_EVENT, close);
    inflight?.abort();
    if (grant) release(grant);
    review({});
    notify(reason);
  }
  const close = () => stop();
  const expire = () => stop('expired');
  function delayed() {
    if (stopped) return;
    // The next sync may retry a receipt, never a user's confirmation.
    if (decision !== undefined) {
      decision = undefined;
      review({plan});
    }
    notify('delayed', current()?.revision);
  }
  function disconnect() {
    offline = true;
    if (grant) {
      inflight?.abort();
      delayed();
    }
  }
  function resume() {
    offline = false;
    void publish();
  }
  function visible() {
    if (document.visibilityState === 'visible') resume();
  }

  function finish(status: ReviewStatus) {
    receipt = { plan_id: plan!.plan_id, status };
    plan = undefined;
    original = '';
    decision = displayed = undefined;
    review({ status, undoVersion: status === 'applied' ? current()?.revision : undefined });
  }

  async function decide(key: Grant, candidate: ReviewPlan, signal: AbortSignal) {
    if (!decision) return finish('rejected');
    const before = current();
    if (!before || candidate.canvas_id !== key.canvas_id || before.revision !== candidate.revision ||
        reviewContent(before) !== original) return finish('conflict');
    const snapshot = canvasSnapshot(before, useNodeDefStore.getState().definitions);
    // Nothing from a prior grant may apply after a tab change, cancellation
    // or service restart, even if the HTTP response arrives very late.
    try {
      const reply = await post('check', { ...key, plan_id: candidate.plan_id, snapshot }, signal);
      if (stopped) return;
      if (signal.aborted || offline || !decision) throw new Error('Confirmation interrupted');
      if (reply?.ok !== true) return finish('conflict');
    } catch (error) {
      if (error instanceof ShareRefused) {
        if (!stopped) finish('conflict');
        return;
      }
      throw error;
    }
    const tab = current();
    if (!tab || plan !== candidate) return finish('conflict');
    try {
      finish(commitReview(tab, candidate, original));
    } catch {
      finish('failed');
    }
  }

  // Serialize checks, commits and updates. A synchronous tab notification
  // from a commit must never publish the new revision ahead of its receipt.
  async function publish() {
    if (stopped) return;
    if (!current()) return close();
    if (Date.now() - acknowledged >= DAY) return expire();
    if (offline) return;
    if (pending) { queued = true; return; }
    pending = true;
    inflight = new AbortController();
    const controller = inflight;
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    try {
      if (grant && plan && decision !== undefined) await decide(grant, plan, inflight.signal);
      if (stopped) return;
      const tab = current();
      if (!tab) return close();
      let snapshot;
      try {
        snapshot = canvasSnapshot(tab, useNodeDefStore.getState().definitions);
      } catch {
        return stop('blocked');
      }
      if (!grant) {
        // Do not abort a pending start. If consent is withdrawn while the
        // grant is in transit we still need its lease to revoke it.
        const reply = await post('share', { snapshot });
        if (typeof reply?.canvas_id !== 'string' || !reply.canvas_id ||
            typeof reply.lease !== 'string' || !reply.lease) return expire();
        grant = { canvas_id: reply.canvas_id, lease: reply.lease };
        if (stopped) return release(grant);
      } else {
        const sent = receipt;
        const reply = await post('update', {
          ...grant, snapshot, displayed_plan_id: displayed, receipt: sent,
          script_sources: includeScripts ? scriptSources(tab, useNodeDefStore.getState().definitions) : undefined,
        }, inflight.signal);
        if (stopped || controller.signal.aborted) return;
        if (reply?.ok !== true) return expire();
        if (receipt === sent) receipt = undefined;
        const next: ReviewPlan | null = reply.pending;
        if (next && !isReviewPlan(next, grant.canvas_id)) return expire();
        if (plan && plan.plan_id !== next?.plan_id) {
          original = '';
          decision = displayed = plan = undefined;
          review({status: 'conflict'});
        }
        if (next && next.plan_id !== sent?.plan_id && !plan && next.revision === tab.revision) {
          plan = next;
          original = reviewContent(tab);
          review({ plan });
        }
      }
      if (!current()) return close();
      acknowledged = Date.now();
      notify('active', tab.revision);
    } catch (error) {
      if (error instanceof ShareRefused || !grant) expire();
      else delayed();
    } finally {
      window.clearTimeout(timeout);
      pending = false;
      if (!stopped && queued) {
        queued = false;
        void publish();
      }
    }
  }

  ticket.shareScripts = enabled => {
    if (stopped || !grant || includeScripts === enabled) return;
    includeScripts = enabled;
    void publish();
  };
  ticket.displayed = candidate => {
    if (stopped || plan !== candidate || displayed === candidate.plan_id) return;
    displayed = candidate.plan_id;
    void publish();
  };
  ticket.decide = (candidate, approve) => {
    if (stopped || offline || plan !== candidate || decision !== undefined) return;
    decision = approve;
    review({ plan, busy: true });
    void publish();
  };
  ticket.close = close;
  const timer = window.setInterval(() => void publish(), 3000);
  const offDocument = onDocumentEnd(id => { if (id === tabId) close(); });
  const offTab = useTabStore.subscribe((state, previous) => {
    const tab = current();
    if (!tab) return close();
    const before = previous.tabs.find(t => t.id === state.activeTabId);
    if (tab === before) return;
    if (!before || (tab.currentGraphFile !== before.currentGraphFile && tab.revision !== before.revision)) {
      return close();
    }
    if (tab.revision !== before.revision || tab.savedRevision !== before.savedRevision ||
        tab.savedFile !== before.savedFile || tab.currentGraphFile !== before.currentGraphFile) void publish();
  });
  const offDefinitions = useNodeDefStore.subscribe((state, prev) => {
    if (state.definitions !== prev.definitions) void publish();
  });
  const offLock = getWorkspaceLock()?.subscribe(() => { if (!writable()) close(); });
  window.addEventListener('pagehide', close);
  window.addEventListener('offline', disconnect);
  window.addEventListener('online', resume);
  window.addEventListener('pageshow', resume);
  document.addEventListener('visibilitychange', visible);
  window.addEventListener(PROJECT_CHANGED_EVENT, close);
  void publish();
}

function ProposedRewards({plan}: {plan: ReviewPlan}) {
  const changes = plan.operations.flatMap((op, index) => {
    if ((op.op !== 'add_node' && op.op !== 'set_params') || op.params?.reward_terms === undefined) return [];
    const terms = publicRewardTerms(op.params.reward_terms);
    return [{index, node: op.op === 'add_node' ? op.ref : op.node_id, terms}];
  });
  if (!changes.length) return null;
  return <section aria-label="奖励改动">
    {changes.map(({index, node, terms}) => <div key={index}>
      <strong>修改后的奖励项 · {node}</strong>
      {!terms ? <p>奖励声明无效，无法应用。</p> :
        terms.length ? <pre>{JSON.stringify(terms, null, 2)}</pre> : <p>附加奖励项将清空。</p>}
    </div>)}
  </section>;
}

function ProposedScripts({plan}: {plan: ReviewPlan}) {
  const sources = plan.operations.flatMap((op, index) => {
    if ((op.op !== 'add_node' && op.op !== 'set_params') || typeof op.params?.code !== 'string') return [];
    return [{index, node: op.op === 'add_node' ? op.ref : op.node_id, code: op.params.code}];
  });
  const wires = plan.operations.flatMap((op, index) => {
    if (op.op !== 'connect' && op.op !== 'remove_edge') return [];
    return [<li key={index}>{op.op === 'connect' ? '连接' : '断开'} {op.source}.{op.source_handle} → {op.target}.{op.target_handle}</li>];
  });
  if (!sources.length) return null;
  return <section aria-label="脚本改动">
    <p className={css.warning}>请逐行核对新代码。确认仅修改图，不会执行脚本。</p>
    {sources.map(({index, node, code}) => <div key={index}>
      <strong>完整新代码 · {node}</strong><pre><code>{code}</code></pre>
    </div>)}
    <strong>接线</strong>
    {wires.length ? <ul>{wires}</ul> : <p>本批次没有单独的接线操作。</p>}
  </section>;
}

export function CanvasShare() {
  const [open, setOpen] = useState(false);
  const [allowScripts, setAllowScripts] = useState(false);
  const [phase, setPhase] = useState<Phase>('idle');
  const [revision, setRevision] = useState<number>();
  const [review, setReview] = useState<Review>({});
  const { plan } = review;
  const delayed = phase === 'delayed';
  const active = phase === 'active' || phase === 'pending' || delayed;
  const session = useRef<Session | undefined>(undefined);
  const dialog = useRef<HTMLDialogElement>(null);
  const tabId = useTabStore(s => s.activeTabId);
  const name = useTabStore(s => s.tabs.find(t => t.id === s.activeTabId)?.name);
  const nested = useTabStore(s => Boolean(s.tabs.find(t => t.id === s.activeTabId)?.subgraphStack.length));
  const editable = useTabStore(s => {
    const tab = s.getTab(s.activeTabId);
    return tab && !tab.readOnly && tab.status !== 'running';
  });
  const unlocked = useSyncExternalStore(getWorkspaceLock()?.subscribe ?? subscribeNone, writable);

  useEffect(() => () => {
    const sessionToEnd = session.current;
    session.current = undefined;
    sessionToEnd?.close?.();
  }, []);
  useEffect(() => {
    const element = dialog.current;
    if (!open || !element) return;
    if (element.showModal) element.showModal();
    else element.open = true;
    return () => element.close?.();
  }, [open]);
  useEffect(() => {
    if (!open || !plan) return;
    function displayed() {
      if (plan && document.visibilityState === 'visible') session.current?.displayed?.(plan);
    }
    displayed();
    document.addEventListener('visibilitychange', displayed);
    return () => document.removeEventListener('visibilitychange', displayed);
  }, [open, plan]);

  function start() {
    const store = useTabStore.getState();
    const tab = store.getTab(tabId);
    if (session.current || !tab || store.activeTabId !== tabId || tab.subgraphStack.length || !writable()) return;
    const ticket: Session = {};
    session.current = ticket;
    setAllowScripts(false);
    setPhase('pending');
    begin(tabId, ticket, (next, version) => {
      if (session.current !== ticket) return;
      setPhase(next);
      setRevision(version);
      if (next !== 'active' && next !== 'pending' && next !== 'delayed') session.current = undefined;
    }, next => { if (session.current === ticket) setReview(next); });
  }

  return <>
    <button type="button" className={css.trigger} aria-label="AI 编辑" aria-expanded={open}
      aria-haspopup="dialog" data-sharing={active} onClick={() => setOpen(true)}>
      AI 编辑{plan ? ' · 待审' : active && ' · 分享中'}{(phase === 'expired' || phase === 'blocked') && ' · 已失效'}
    </button>
    {open && createPortal(
      <dialog ref={dialog} aria-label="AI 编辑" className={css.dialog} data-review={!!plan}
        onCancel={() => setOpen(false)} onKeyDown={e => {
          e.stopPropagation();
          if (e.key === 'Escape') setOpen(false);
        }}>
        <header><strong>AI 编辑</strong><button type="button" onClick={() => setOpen(false)}>关闭</button></header>
        <p>当前标签页 <b>{name}</b></p>
        <p>本机 MCP 可查看顶层画布结构、公开奖励项和未保存的修改。默认隐藏脚本、路径和敏感字段。只有你确认的提案才会修改画布，确认不会运行或保存文件。</p>
        <p>关闭此面板会继续分享。切换标签页、换图、进入子图或关闭页面时会停止分享。断网期间旧快照仍可读取，连续 24 小时未同步会失效。离线停止分享后会在本页重连时重试撤销。</p>
        <div role="status">
          {!unlocked ? '工作区已锁定' : nested ? '请先返回顶层画布' :
            phase === 'pending' ? '正在连接本机服务…' :
            delayed ? '同步延迟，等待重连。恢复后仍需手动确认待审提案。' :
            phase === 'active' ? '正在分享 · 修订 ' + revision :
            phase === 'blocked' ? '无法分享此画布，请检查节点、端口和分组名称是否含路径或敏感内容。' :
            phase === 'expired' ? '分享已失效，请检查本机服务后重新分享。' : '未分享'}
        </div>
        {(phase === 'active' || delayed) && <div className={css.consent}>
          <label><input type="checkbox" checked={allowScripts} disabled={delayed && !allowScripts}
            onChange={e => {
              setAllowScripts(e.target.checked);
              session.current?.shareScripts?.(e.target.checked);
            }} /> 允许读取已有脚本源码</label>
          <small>仅本次分享有效。勾选后，本机 MCP 可读取本画布 PythonScript 的完整代码。请先移除敏感信息。离线时撤销将在重连后生效。</small>
        </div>}
        {plan && <section className={css.review} aria-label="待审提案">
          <strong>待审提案 · 修订 {plan.revision} · 共 {plan.operations.length} 项</strong>
          {plan.warnings.map((line, i) => <p key={i} className={css.warning}>{line}</p>)}
          <ol>{plan.diff.map((line, i) => <li key={i}>{line}</li>)}</ol>
          <ProposedRewards plan={plan} />
          <ProposedScripts plan={plan} />
          <details><summary>查看具体操作与参数</summary>
            <pre>{JSON.stringify(plan.operations, (key, value) => key === 'code' ? '见上方完整新代码' : value, 2)}</pre>
          </details>
          {!editable && <p>当前画布只读或正在运行，无法应用。</p>}
          <div className={css.actions}>
            <button type="button" disabled={delayed || review.busy} onClick={() => session.current?.decide?.(plan, false)}>拒绝</button>
            <button type="button" disabled={delayed || review.busy || !editable || !unlocked}
              onClick={() => session.current?.decide?.(plan, true)}>确认应用</button>
          </div>
        </section>}
        {review.status && <p aria-live="polite">{messages[review.status]}</p>}
        {review.undoVersion !== undefined && revision === review.undoVersion &&
          <button type="button" disabled={!unlocked || !editable}
            onClick={() => { if (undoReview(tabId, review.undoVersion!)) setReview({}); }}>撤销本次修改</button>}
        {active ? <button type="button" onClick={() => session.current?.close?.()}>停止分享</button> :
          <button type="button" disabled={!tabId || nested || !unlocked} onClick={start}>分享当前画布</button>}
      </dialog>, document.body,
    )}
  </>;
}
