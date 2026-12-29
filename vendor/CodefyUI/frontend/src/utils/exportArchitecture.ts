import type { Edge, XYPosition } from '@xyflow/react';
import type { AppNode } from '../types';
import { projectLayer } from '../components/FlowRL/architectureView';
import type { Architecture } from '../components/FlowRL/architecture';
import { moduleTitle, overviewLayout, overviewRoute, WIDTH, CARD, HEIGHT } from '../components/FlowRL/ModuleOverview';
import { escapeXml as esc, graphToSvg, svgDimensions, svgToPngBlob } from './exportDiagram';

export interface CodeSection { title: string; path: string; line: number; code: string }

// All dimensions and colours must survive rasterisation without page CSS.
const textWidth = (s: string) => [...s].reduce((w, ch) => w + (ch.charCodeAt(0) < 128 ? 9 : 16), 0);
function page(title: string, width: number, height: number, content: string) {
  width = Math.max(width, textWidth(title) * 1.4 + 60);
  return `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" font-family="sans-serif" fill="#192f49">` +
    `<title>${esc(title)}</title><rect width="100%" height="100%" fill="white"/>` +
    `<text x="24" y="35" font-size="20" font-weight="bold">${esc(title)}</text>${content}</svg>`;
}

function overview(graph: Architecture) {
  const { points, height } = overviewLayout(graph);
  const parts = ['<defs><marker id="arr" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">' +
    '<path d="M0 0L6 3L0 6Z" fill="#537498"/></marker></defs><g transform="translate(0 44)" text-anchor="middle">'];
  const badges: string[] = [];
  graph.links.forEach((link, i) => {
    const a = points.get(link.source)!, b = points.get(link.target)!;
    const { d, x, y } = overviewRoute(a, b, i);
    const dashed = a.row !== b.row || b.x <= a.x ? ' stroke-dasharray="5 4"' : '';
    parts.push(`<path d="${d}" fill="none" stroke="#537498" stroke-width="1.5"${dashed} marker-end="url(#arr)"/>`);
    badges.push(`<circle cx="${x}" cy="${y}" r="10" fill="#e3eef9"/><text x="${x}" y="${y + 4}" font-size="11">${link.edges.length}</text>`);
  });
  parts.push(...badges);
  for (const m of graph.modules) {
    const { x, y } = points.get(m.id)!;
    const title = moduleTitle(m.id);
    const fit = textWidth(title) > CARD - 12 ? ` textLength="${CARD - 12}" lengthAdjust="spacingAndGlyphs"` : '';
    parts.push(`<rect x="${x - CARD / 2}" y="${y - HEIGHT / 2}" width="${CARD}" height="${HEIGHT}" rx="9" fill="#f1f7ff" stroke="#4775a6"/>` +
      `<text x="${x}" y="${y - 14}" font-weight="bold" font-size="13"${fit}>${esc(title)}</text>` +
      `<text x="${x}" y="${y + 6}" font-size="12">${m.nodes.length} 节点</text>` +
      `<text x="${x}" y="${y + 23}" font-size="11">入 ${m.incoming.length}　出 ${m.outgoing.length}</text>`);
  }
  return page('FlowRL · 网络架构总览', WIDTH, height + 44, parts.join('') + '</g>');
}

export function architectureSvg(nodes: AppNode[], edges: Edge[], requested?: string, nested = false,
  positions?: ReadonlyMap<string, XYPosition>) {
  const view = projectLayer(nodes, edges, requested, nested, positions);
  if (view.layer === 'all') return graphToSvg(nodes, edges);
  if (view.layer === 'overview') return overview(view.graph);
  const diagram = graphToSvg(view.nodes, view.edges, { layout: positions?.size ? 'preserve' : 'auto' });
  const { width, height } = svgDimensions(diagram);
  const module = view.graph.modules.find(m => m.id === view.layer)!;
  const labels = new Map(nodes.map(n => [n.id, n.data.label || n.id]));
  const rows = [...module.incoming, ...module.outgoing].map(index => {
    const e = edges[index];
    const endpoint = (id: string, port?: string | null) =>
      `${moduleTitle(view.graph.moduleByNode[id])} / ${labels.get(id)}.${port ?? '∅'}`;
    return endpoint(e.source, e.sourceHandle) + '  →  ' + endpoint(e.target, e.targetHandle);
  });
  const w = rows.reduce((n, row) => Math.max(n, textWidth(row) + 90), width);
  const body = `<g transform="translate(0 45)">${diagram.slice(diagram.indexOf('<svg'))}</g>`;
  const boundary = rows.length ? `<g transform="translate(18 ${height + 48})">` +
    `<rect width="${w - 36}" height="${40 + rows.length * 22}" rx="8" stroke="#4775a6" stroke-dasharray="5 4" fill="#f4f8ff"/>` +
    '<text x="14" y="22" font-size="14" font-weight="bold">跨模块连接</text>' +
    rows.map((row, i) => `<text x="14" y="${44 + i * 22}" font-size="13">${esc(row)}</text>`).join('') + '</g>' : '';
  return page('FlowRL · ' + moduleTitle(view.layer) + ' · 模块内部', w,
    height + 66 + (rows.length ? 40 + rows.length * 22 : 0), body + boundary);
}

export function codeSvg(nodeType: string, part: CodeSection) {
  const rows = part.code.split('\n');
  const location = part.path + ':' + part.line;
  const width = rows.reduce((w, line) => Math.max(w, textWidth(line) + 120), Math.max(500, textWidth(location) + 48));
  return page('代码块 · ' + nodeType + ' · ' + part.title, width, 100 + 20 * rows.length,
    `<g font-family="monospace" font-size="13" xml:space="preserve"><text x="24" y="61" fill="#537498">${esc(location)}</text>` +
    rows.map((line, i) => `<text x="24" y="${88 + 20 * i}" fill="#537498">${part.line + i}</text>` +
      `<text x="78" y="${88 + 20 * i}">${esc(line)}</text>`).join('') + '</g>');
}

export async function downloadDiagram(svg: string, stem: string, format: 'svg' | 'png') {
  const { width, height } = svgDimensions(svg);
  // Keep long code listings within common browser canvas size and memory limits.
  const scale = Math.min(2, 16000 / Math.max(width, height), Math.sqrt(32e6 / (width * height)));
  const blob = format === 'png' ? await svgToPngBlob(svg, scale) : new Blob([svg], { type: 'image/svg+xml' });
  const url = URL.createObjectURL(blob);
  try {
    const a = document.createElement('a');
    a.href = url;
    a.download = stem + '.' + format;
    a.click();
  } finally {
    URL.revokeObjectURL(url);
  }
}
