import type { Edge } from '@xyflow/react';
import type { AppNode } from '../../types';
import { MathText } from '../shared/MathText';
import styles from './NodeFormula.module.css';

export interface FormulaContext { node: AppNode; nodes: AppNode[]; edges: Edge[] }
export interface Formula { lines: string[]; note?: string; sources?: string[] }
type Provider = (context: FormulaContext) => Formula | null;
const extensions = new Map<string, Provider>();
const builtins = new Set(['RLSum', 'RLGAE', 'RLClip', 'RLReturn', 'RLDetach', 'RLSoftUpdate']);

/** Only trusted application modules can install providers. A graph never supplies code. */
export function registerNodeFormula(type: string, provider: Provider) {
  if (!type || builtins.has(type) || extensions.has(type)) throw new Error('公式名称无效或已注册');
  extensions.set(type, provider);
  return () => { if (extensions.get(type) === provider) extensions.delete(type); };
}

const tex = String.raw;
const typeOf = (n: AppNode) => n.data.definition?.node_name || n.data.type;
const unavailable = (note: string): Formula => ({ lines: [], note });
const numeric = (value: unknown, fallback: number) => {
  if (value === undefined) return fallback;
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new TypeError();
  return value;
};
const literal = (v: number) => String(v).replace(/e\+?(-?\d+)$/, '\\times 10^{$1}');

// FlowRL uses elapsed_ratio for both discounts. The two masks deliberately differ.
const timing = 'q 为 elapsed_ratio，固定步长取 1。';
function advantage(node: AppNode, clip: boolean): Formula {
  const p = node.data.params;
  const gamma = numeric(p.gamma, 0.99), lam = numeric(p.lam, 0.95);
  if (gamma < 0 || gamma > 1 || lam < 0 || lam > 1) return unavailable('gamma 和 lam 应在 [0, 1] 内。');
  const lines = [
    tex`\gamma_t=(${literal(gamma)})^{q_t},\quad\lambda_t=(${literal(lam)})^{q_t}`,
    tex`\delta_t=r_t+\gamma_t(1-\mathrm{terminated}_t)V'_t-V_t`,
    tex`A_t=\delta_t+\gamma_t\lambda_t(1-D_t)A_{t+1}`,
    tex`T_t=A_t+V_t`,
  ];
  if (clip) lines.push(
    tex`\hat A=\frac{A-\bar A}{\max(\sigma_{\rm pop}(A),10^{-6})}`,
    tex`\rho=\exp(\log\pi-\log\pi_{\rm old}),\quad\epsilon=${literal(numeric(p.clip, 0.2))}`,
    tex`c=\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)`,
    tex`L_{\rm policy}=-\mathbb E[\min(\rho\hat A,c\hat A)]`,
    tex`L_{\rm value}=\mathbb E[\operatorname{SmoothL1}(V_\theta,T)]`,
    tex`L_{\rm entropy}=-\mathbb E[H(\pi)]`,
  );
  return { lines, note: timing + 'D 为 done，下一步为填充时也截断递推。只有 terminated 屏蔽下一状态价值。'
    + (clip ? '仅对有效样本归一化并计算三项损失，系数均为 1。' : '') };
}

/** Pure projection of the current tab. Never interpolate names, scripts or IDs into LaTeX. */
export function nodeFormula(context: FormulaContext, providers: ReadonlyMap<string, Provider> = new Map()): Formula | null {
  const { node, nodes, edges } = context;
  const type = typeOf(node);
  if (!builtins.has(type) && !providers.has(type)) return null;
  if (node.data.bypassed) return unavailable('已旁路，当前节点不执行。');
  try {
    if (!builtins.has(type)) return providers.get(type)!(context);
    const p = node.data.params;
    const incoming = edges.filter(e => e.target === node.id);
    const byId = new Map(nodes.map(n => [n.id, n]));
    const inputs = new Map<string, Edge>();
    for (const e of incoming) {
      if (!e.targetHandle || !e.sourceHandle || !byId.has(e.source) || inputs.has(e.targetHandle))
        return unavailable('连线缺失或重复，无法确认公式。');
      if (byId.get(e.source)?.data.bypassed) return unavailable('上游已旁路，请核对实际输入。');
      inputs.set(e.targetHandle, e);
    }
    const sources = incoming.map(e => `${e.targetHandle} ← ${e.source}.${e.sourceHandle}`);
    const missing = (...ports: string[]) => unavailable('请连接 ' + ports.filter(h => !inputs.has(h)).join('、') + '。');
    switch (type) {
      case 'RLSum': {
        const terms: string[] = [];
        for (const [key, fallback] of Object.entries({ a: 1, b: 0.5, c: 0.01, d: 1 })) {
          const edge = inputs.get(key);
          if (!edge) continue;
          const weight = numeric(p[key], fallback);
          const port = edge.sourceHandle!;
          const symbol = typeOf(byId.get(edge.source)!) === 'RLClip' && ['policy', 'value', 'entropy'].includes(port)
            ? tex`L_{\rm ${port}}` : tex`x_{${key}}`;
          const sign = weight < 0 ? '-' : terms.length ? '+' : '';
          terms.push(tex`${sign}${literal(Math.abs(weight))}\,${symbol}`);
        }
        return terms.length ? { lines: ['L=' + terms.join('')], sources } : missing('a');
      }
      case 'RLGAE':
      case 'RLClip':
        return inputs.has('batch') ? { ...advantage(node, type === 'RLClip'), sources } : missing('batch');
      case 'RLReturn': {
        const ports = ['reward', 'terminated', 'next'];
        if (!ports.every(k => inputs.has(k))) return missing(...ports);
        const gamma = numeric(p.gamma, 0.99);
        if (gamma < 0 || gamma > 1) return unavailable('gamma 应在 [0, 1] 内。');
        return { lines: [tex`y=\operatorname{stopgrad}\left(\mathrm{reward}+(${literal(gamma)})^{q}(1-\mathrm{terminated})\,\mathrm{next}\right)`],
          sources, note: timing + '掩码来自 terminated 输入端口。' };
      }
      case 'RLDetach': {
        if (!inputs.has('x')) return missing('x');
        const base = tex`s=\operatorname{stopgrad}(x)`;
        if (p.mode === 'detach' || p.mode === undefined) return { lines: [base, 'y=s'], sources };
        if (p.mode !== 'scale') return unavailable('未知梯度模式，请查看源码。');
        const factor = numeric(p.factor, 0.5);
        return { lines: [base, tex`y=s+(${literal(factor)})(x-s)`, tex`\frac{\partial y}{\partial x}=${literal(factor)}\,I`], sources };
      }
      case 'RLSoftUpdate': {
        if (!inputs.has('previous') || !inputs.has('target')) return missing('previous', 'target');
        const tau = numeric(p.tau, 0.005), start = numeric(p.start_at, 1), every = numeric(p.every, 1);
        if (tau < 0 || tau > 1 || ![start, every].every(v => Number.isInteger(v) && v >= 1))
          return unavailable('请检查 tau、start_at 与 every。');
        const lines = [tex`\tau=${literal(tau)},\quad t=${start}+${every}k,\quad k=0,1,\ldots`];
        for (const key of ['target', 'second']) {
          const edge = inputs.get(key);
          if (!edge) continue;
          if (typeOf(byId.get(edge.source)!) !== 'RLTarget' || edge.sourceHandle !== 'model')
            return unavailable(key + ' 需要连接 RLTarget.model。');
          lines.push(tex`\bar\theta_{\rm ${key}}\gets (1-\tau)\bar\theta_{\rm ${key}}+\tau\theta_{\rm ${key}}`);
        }
        return { lines, sources, note: '仅在实际更新批次写入目标权重。' + (tau > 0 ? '同步复制源网络缓冲区。' : '缓冲区保持不变。') };
      }
    }
    return null;
  } catch {
    return unavailable('无法解析公式，请查看源码与参数。');
  }
}

export function NodeFormula(props: FormulaContext) {
  const formula = nodeFormula(props, extensions);
  if (!formula) return null;
  return <section className={styles.panel} aria-label="执行公式">
    <strong>执行公式</strong>
    {formula.lines.map((line, i) => <MathText key={i} as="div" text={'$$' + line + '$$'} />)}
    {formula.note && <small>{formula.note}</small>}
    {formula.sources?.map((source, i) => <code key={i}>{source}</code>)}
  </section>;
}
