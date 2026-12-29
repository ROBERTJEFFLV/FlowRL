import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { EnvironmentCatalog } from '../../utils/environmentCatalog';
import ui from './EnvironmentData.module.css';

const PAGE_SIZE = 6;

export function EnvironmentData({ catalog }: { catalog: EnvironmentCatalog }) {
  const [query, search] = useState('');
  const [allowed, filter] = useState(false);
  const [index, select] = useState(0);
  const [copied, feedback] = useState<{ name: string; ok: boolean }>();
  const needle = query.trim().toLowerCase();
  const rows = catalog.variables.filter(v => (!allowed || v.reward)
    && [v.name, v.source, v.unit, v.frame].some(s => s.toLowerCase().includes(needle)));
  const current = rows[index] ? index : 0;
  const row = rows[current];
  const offset = current - current % PAGE_SIZE;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(row.name);
      feedback({ name: row.name, ok: true });
    } catch {
      feedback({ name: row.name, ok: false });
    }
  };

  return <section className={ui.panel} aria-label="环境变量">
    <div className={ui.toolbar}>
      <input type="search" placeholder="搜索字段、来源、单位或参考系" aria-label="搜索环境变量" value={query}
        onChange={event => { search(event.target.value); select(0); }} />
      <label><input type="checkbox" checked={allowed}
        onChange={event => { filter(event.target.checked); select(0); }} /> 仅可作奖励</label>
      <span>{rows.length} 个字段</span>
    </div>
    {catalog.total > catalog.variables.length &&
      <p>当前摘要展示 {catalog.variables.length} / {catalog.total} 个字段。完整目录见本次运行的 environment.json。</p>}
    {row ? <div className={ui.grid}>
      <div>
        <div className={ui.list}>
          {rows.slice(offset, offset + PAGE_SIZE).map((v, j) =>
            <button type="button" key={v.name} aria-pressed={offset + j === current}
              onClick={() => select(offset + j)} title={v.name}>
              <code>{v.name}</code><small>{!v.available ? '缺失' : v.reward ? '可作奖励' : '仅查看'}</small>
            </button>)}
        </div>
        <div className={ui.paging}>
          <button type="button" disabled={!offset} onClick={() => select(offset - PAGE_SIZE)}>上一页</button>
          <span>{offset / PAGE_SIZE + 1} / {Math.ceil(rows.length / PAGE_SIZE)}</span>
          <button type="button" disabled={offset + PAGE_SIZE >= rows.length}
            onClick={() => select(offset + PAGE_SIZE)}>下一页</button>
        </div>
      </div>
      <div className={ui.info}>
        <code>{row.name}</code>
        <div className={ui.toolbar}>
          <button type="button" onClick={copy}>复制字段路径</button>
          <span role="status">{copied?.name === row.name && (copied.ok ? '已复制' : '请手动复制路径')}</span>
        </div>
        <dl>
          <dt>奖励</dt><dd>{row.reward ? '可作奖励' : row.available ? '不可作奖励' : '字段不可用'}</dd>
          <dt>来源</dt><dd>{row.source}</dd>
          <dt>形状与类型</dt><dd>{row.shape} · {row.dtype}</dd>
          <dt>单位 / 参考系</dt><dd>{row.unit} / {row.frame}</dd>
          <dt>有限 / 非有限 / 缺失</dt><dd>{row.finite ?? '—'} / {row.invalid ?? '—'} / {row.missing ?? '—'}</dd>
          <dt>最小 / 最大 / 均值</dt><dd>{row.min ?? '—'} / {row.max ?? '—'} / {row.mean ?? '—'}</dd>
        </dl>
        <p>首次环境步预览（最多 8 个值）</p>
        <code>{row.preview.join(' · ') || '暂无数值'}</code>
      </div>
    </div> : <p>没有匹配的环境变量。</p>}
  </section>;
}

export function EnvironmentDialog({ catalog, label }: { catalog: EnvironmentCatalog; label: string }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, show] = useState(false);
  useEffect(() => {
    if (open) dialog.current?.showModal();
  }, [open]);
  return <>
    <button type="button" className={ui.trigger} onClick={() => show(true)}>{label}</button>
    {open && createPortal(<dialog ref={dialog} aria-label={label} className={ui.dialog}
      onClose={() => show(false)}>
      <div className={ui.heading}><strong>{label}</strong>
        <button type="button" onClick={() => dialog.current?.close()}>关闭</button>
      </div>
      <EnvironmentData catalog={catalog} />
    </dialog>, document.body)}
  </>;
}
