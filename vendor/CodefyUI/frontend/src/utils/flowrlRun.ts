import type { SubgraphDefinition } from '../types';

// Session-local comparison only. Take the secret-stripped graph at submit time
// and omit layout, names, note cards and the IDs assigned to new wires.
type Network = {
  nodes: Array<{ id: string; type: string; data?: { params?: unknown; bypassed?: boolean; internalParams?: unknown } }>;
  edges: Array<{ source: string; sourceHandle: string; target: string; targetHandle: string }>;
};

export function runVersion(graph: Network & { subgraphs?: SubgraphDefinition[]; presets?: unknown; settings?: unknown }) {
  const network = ({ nodes, edges }: Network) => [
    nodes.filter((n) => n.type !== 'note').map(({ id, type, data }) =>
      [id, type, data?.params, data?.internalParams, data?.bypassed]),
    edges.map(({ source, sourceHandle, target, targetHandle }) =>
      JSON.stringify([source, sourceHandle, target, targetHandle])).sort(),
  ];
  return JSON.stringify([
    network(graph),
    graph.subgraphs?.map((s) => [s.id, network(s), s.interface]),
    graph.presets, graph.settings,
  ]);
}
