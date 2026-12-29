import { useEffect, useRef, useState } from 'react';
import { apiFetch } from '../../api/_auth';
import { codeSvg, downloadDiagram, type CodeSection as Section } from '../../utils/exportArchitecture';
import css from './NodeSource.module.css';

type Props = { nodeType: string; variant?: string; section?: string };
type Result = { error: string } | { sections: Section[] };

async function readSource(nodeType: string, variant: string | undefined, signal: AbortSignal): Promise<Result> {
  try {
    const res = await apiFetch('/api/flowrl/architecture/source', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
      body: JSON.stringify({ node_type: nodeType, variant }),
    });
    const body = await res.json().catch(() => null);
    if (res.status === 401 || res.status === 403) return { error: '本机会话未获授权，请刷新页面。' };
    if (res.status === 404 && body?.detail === 'node_unregistered') return { error: '节点未注册。' };
    if (res.status === 404 || res.status === 405) return { error: '后端缺少源码接口，请更新并重启后端。' };
    if (res.status === 422 && body?.detail === 'source_unavailable') return { error: '源码无法定位。' };
    if (res.status === 422) return { error: '节点类型或变体不受支持。' };
    if (!res.ok) return { error: `源码服务错误（HTTP ${res.status}）。` };
    if (body?.node_type !== nodeType || !Array.isArray(body.sections) || !body.sections.length ||
        !body.sections.every((s: Section) => s && typeof s.title === 'string' && typeof s.path === 'string'
          && Number.isInteger(s.line) && s.line > 0 && typeof s.code === 'string' && s.code.trim())) {
      return { error: '源码响应缺失或格式异常。' };
    }
    return { sections: body.sections };
  } catch {
    return { error: '网络中断，无法连接本机源码服务。' };
  }
}

export function NodeSource(props: Props) {
  // Remount when the implementation changes so the old code never flashes under a new title.
  return <Request key={JSON.stringify([props.nodeType, props.variant])} {...props} />;
}

function Request({ nodeType, variant, section }: Props) {
  const [result, setResult] = useState<Result>();
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    void readSource(nodeType, variant, controller.signal).then(next => {
      if (!controller.signal.aborted) setResult(next);
    });
    return () => controller.abort();
  }, [nodeType, variant, attempt]);

  return <section aria-label="节点源码" className={css.panel}>
    <strong>节点源码 · {nodeType}</strong>
    {nodeType === 'PythonScript' && <span>脚本内容请在项目编辑器中修改。</span>}
    {!result ? <span role="status">读取源码中…</span> : 'error' in result ?
      <><span role="alert">{result.error}</span>
        <button type="button" onClick={() => { setResult(undefined); retry(n => n + 1); }}>重试</button></>
      : <Reader key={section} nodeType={nodeType} sections={result.sections} focus={section} />}
  </section>;
}

function Reader({ nodeType, sections, focus }: { nodeType: string; sections: Section[]; focus?: string }) {
  const [failed, setFailed] = useState(false);
  const [index, setIndex] = useState(() => Math.max(0, sections.findIndex(s =>
    s.title.toLowerCase().includes((focus ?? '').toLowerCase()))));
  const [expanded, setExpanded] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = dialog.current;
    if (!expanded || !node) return;
    if (node.showModal) node.showModal();
    else node.open = true;
    return () => node.close?.();
  }, [expanded]);

  const part = sections[index];
  async function download(format: 'svg' | 'png') {
    setFailed(false);
    try {
      await downloadDiagram(codeSvg(nodeType, part), 'FlowRL-code-' + part.line, format);
    } catch {
      setFailed(true);
    }
  }
  const view = <>
    <div className={css.bar}>
      <select aria-label="代码区段" value={index} onChange={e => setIndex(Number(e.target.value))}>
        {sections.map((s, i) => <option key={i} value={i}>{s.title}</option>)}
      </select>
      <button type="button" onClick={() => setExpanded(!expanded)}>{expanded ? '收起源码' : '展开源码'}</button>
    </div>
    <small>{part.path}:{part.line}</small>
    <details key={'export-' + index}>
      <summary style={{ cursor: 'pointer' }}>导出此代码块</summary>
      <div className={css.bar}>
        <button type="button" onClick={() => download('svg')}>SVG</button>
        <button type="button" onClick={() => download('png')}>PNG</button>
      </div>
      {failed && <span role="alert">代码块导出失败，请重试。</span>}
    </details>
    <pre tabIndex={0} key={index}><code>{part.code}</code></pre>
  </>;
  return expanded ? <dialog className={css.large} ref={dialog} aria-label="完整源码"
    onCancel={() => setExpanded(false)}
    onKeyDown={e => { e.stopPropagation(); if (e.key === 'Escape') setExpanded(false); }}>{view}</dialog> : view;
}
