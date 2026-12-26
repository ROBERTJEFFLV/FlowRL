import { useEffect, useState } from 'react';
import { post } from '../FlowRL/ControlBar';
import styles from './ShapeCheck.module.css';

interface Report {
  error?: string;
  count: number;
  forward?: string;
  output?: number[];
  rows: Array<{ id: string; name: string; input: number[]; output?: number[]; count: number }>;
}

export function useShapeCheck(spec: string, value: string) {
  const [done, setDone] = useState<{ spec: string; report: Report }>();
  useEffect(() => {
    if (!value) return;
    let cancelled = false;
    const timer = setTimeout(() => {
      const shape = value
        .trim()
        .split(/[,×xX\s]+/)
        .map(Number);
      if (!shape.every((n) => Number.isSafeInteger(n) && n > 0)) {
        setDone({ spec, report: { error: '请输入正整数尺寸，如 1×84×84', count: 0, rows: [] } });
        return;
      }
      post<Report>('model', { spec: JSON.parse(spec), shape })
        .then((report) => {
          if (!cancelled) setDone({ spec, report });
        })
        .catch((e) => {
          if (!cancelled) setDone({ spec, report: { error: String(e), count: 0, rows: [] } });
        });
    }, 250);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [spec, value]);
  return value && done?.spec === spec ? done.report : undefined;
}

export function ShapeCheck({ report, select }: { report?: Report; select: (id: string) => void }) {
  return (
    <aside aria-label="逐层检查" className={styles.report}>
      <b>逐层检查　{report ? `${report.count ?? '—'} 参数` : '推导中…'}</b>
      <small>点选行以修改该层 · 省略批次维</small>
      {report?.rows.map((row, i) => (
        <button type="button" key={row.id} onClick={() => select(row.id)}>
          <span>
            {i + 1}　{row.name}
          </span>
          <span>{row.count}</span>
          <code>
            {row.input.join('×')} → {row.output?.join('×') ?? '不匹配'}
          </code>
        </button>
      ))}
      {report?.error && <span role="alert">{report.error}</span>}
      {report?.output && !report.error && (
        <strong>
          输出 {report.output.join('×')}　
          {report.forward ? report.forward + ' 数值前向通过' : '仅形状检查'}
        </strong>
      )}
      <small>样例前向使用全 1 输入和常数权重。真实输入由运行节点提供。</small>
    </aside>
  );
}
