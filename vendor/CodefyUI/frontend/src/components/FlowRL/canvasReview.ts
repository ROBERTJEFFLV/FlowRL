import { publicRewardTerms } from './rewardDeclarations';
import { commitWorkspaceOperations } from '../../plugins/api';
import { applyGraphOps, type ApplyOutcome, type GraphOp } from '../../plugins/ops';
import { useNodeDefStore } from '../../store/nodeDefStore';
import { useTabStore, type TabState } from '../../store/tabStore';
import { getWorkspaceLock } from '../../utils/workspaceLock';
import { isValidConnection } from '../../utils';
import { canvasSnapshot, sharedPorts } from './canvasSnapshot';

export interface ReviewPlan {
  canvas_id: string;
  plan_id: string;
  revision: number;
  operations: GraphOp[];
  diff: string[];
  warnings: string[];
}
export type ReviewStatus = 'applied' | 'rejected' | 'failed' | 'conflict';
export interface Receipt { plan_id: string; status: ReviewStatus }

const allowed = new Set(['add_node', 'connect', 'remove_edge', 'remove_node', 'move_node', 'set_params', 'set_module']);

export function isReviewPlan(plan: ReviewPlan, canvas: string): boolean {
  const lines = (x: unknown) => Array.isArray(x) && x.every(s => typeof s === 'string');
  return plan?.canvas_id === canvas && typeof plan.plan_id === 'string' && !!plan.plan_id &&
    Number.isSafeInteger(plan.revision) && lines(plan.diff) && lines(plan.warnings) &&
    Array.isArray(plan.operations) && plan.operations.length > 0 && plan.operations.length <= 96 &&
    plan.operations.every(op => allowed.has(op?.op));
}

// Compare the exact private document as well as the shared projection. This
// value lives only while reviewing. Do not send it to the service or log it.
export function reviewContent(tab: TabState) {
  const snapshot = canvasSnapshot(tab, useNodeDefStore.getState().definitions);
  return JSON.stringify([
    snapshot.nodes, snapshot.edges,
    tab.nodes.map(n => [n.position, n.data.params, n.data.label, n.data.bypassed]),
  ]);
}

function editable(tab: TabState) {
  return useTabStore.getState().activeTabId === tab.id && !tab.readOnly &&
    !tab.subgraphStack.length && tab.status !== 'running' && getWorkspaceLock()?.canWrite() !== false;
}

// Dynamic ports must still exist in the final graph, using the currently
// loaded registry. Imported opaque nodes may keep their original wires.
function validFinalGraph(tab: TabState, candidate: ApplyOutcome) {
  const { nodes, edges } = candidate;
  if (nodes.length > 2048 || edges.length > 8192) return false;
  const definitions = new Map(useNodeDefStore.getState().definitions.map(d => [d.node_name, d]));
  const prior = new Set(tab.edges);
  const old = new Map(tab.nodes.map(n => [n.id, n.data.params?.reward_terms]));
  const graph = new Map(nodes.map(n => {
    const type = n.data.type, definition = definitions.get(type);
    const ports = sharedPorts(type, definition, n.data.params);
    const terms = type === 'FlowRLReward' ? publicRewardTerms(n.data.params?.reward_terms) : undefined;
    return [n.id, { type, ports, terms, after: [] as string[], count: 0 }];
  }));
  if (graph.size !== nodes.length) return false;
  for (const n of nodes) {
    if (n.data.type === 'FlowRLReward' && n.data.params?.reward_terms !== old.get(n.id) &&
        (!graph.get(n.id)?.terms || !publicRewardTerms(old.get(n.id)))) return false;
  }
  const seen = new Set<string>();
  const occupied = new Set<string>();
  for (const edge of edges) {
    const a = graph.get(edge.source), b = graph.get(edge.target);
    if (!a || !b) return false;
    a.after.push(edge.target);
    b.count++;
    const out = edge.sourceHandle, input = edge.targetHandle;
    const key = JSON.stringify([edge.source, out, edge.target, input]);
    if (seen.has(key)) return false;
    seen.add(key);
    if (out === 'trigger' || input === '__trigger') {
      if (a.type !== 'Start' || b.type === 'Start' || out !== 'trigger' || input !== '__trigger') return false;
      continue;
    }
    if (input) {
      const port = JSON.stringify([edge.target, input]);
      if (occupied.has(port)) return false;
      occupied.add(port);
    }
    if (!a.ports || !b.ports) {
      if (!prior.has(edge)) return false;
      continue;
    }
    if ((a.type === 'FlowRLEnvData' && out === 'signal') || (b.type === 'FlowRLReward' && input === 'signal')) {
      if (a.type !== 'FlowRLEnvData' || out !== 'signal' || b.type !== 'FlowRLReward' ||
          input !== 'signal' || b.terms?.length !== 0) return false;
    }
    const from = a.ports.outputs.find(p => p.name === out);
    const to = b.ports.inputs.find(p => p.name === input);
    if (!from || !to || !isValidConnection(from.data_type, to.data_type)) return false;
  }
  // RLLoop is a node with an internal rollout. Actual wires are acyclic.
  const roots = [...graph.values()].filter(n => n.count === 0);
  for (const node of roots) {
    for (const id of node.after) {
      const next = graph.get(id)!;
      if (--next.count === 0) roots.push(next);
    }
  }
  return roots.length === nodes.length;
}

// Called synchronously after the lease check. The plugin reducer also
// supports implicit replacement and port pruning for hand edits. A reviewed
// plan may only remove an edge with an explicit operation.
export function commitReview(tab: TabState, plan: ReviewPlan, content: string): ReviewStatus {
  if (!editable(tab) || tab.revision !== plan.revision || content !== reviewContent(tab)) return 'conflict';
  const ops = plan.operations;
  if (!ops.length || ops.length > 96 || ops.some(op => !allowed.has(op.op) ||
      ((op.op === 'add_node' || op.op === 'set_params') && op.params && 'reward_context' in op.params) ||
      ((op.op === 'connect' || op.op === 'remove_edge') && (!op.source_handle || !op.target_handle)))) return 'failed';
  const candidate = applyGraphOps(tab, useNodeDefStore.getState().definitions, ops);
  if (candidate.results.length !== ops.length || candidate.results.some(r =>
    !r.ok || r.replaced_edge_ids?.length || r.removed_edge_ids?.length)) return 'failed';
  if (!validFinalGraph(tab, candidate)) return 'failed';
  const result = commitWorkspaceOperations('flowrl-canvas-review', {
    tabId: tab.id, expectedRevision: plan.revision, atomic: true, operations: ops,
  });
  return result.committed ? 'applied' : result.conflict ? 'conflict' : 'failed';
}

export function undoReview(tabId: string, revision: number) {
  const store = useTabStore.getState();
  const tab = store.getTab(tabId);
  if (!tab || !editable(tab) || tab.revision !== revision || !tab.undoStack.length) return false;
  store.undo();
  return true;
}
