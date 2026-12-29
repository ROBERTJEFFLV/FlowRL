/** A read-only projection of a real tab or exported graph. No display identifiers
 * are ever used as execution endpoints. All edge references index the input. */
export const MODULE_ROLES = [
  'input', 'frontend', 'fusion', 'actor', 'critic', 'sampling',
  'rollout', 'loss', 'update', 'run', 'other',
] as const;
export type ModuleRole = (typeof MODULE_ROLES)[number];

export function isModuleOverride(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  if (MODULE_ROLES.some(role => role === value)) return true;
  const name = value.slice(5);
  return value.startsWith('user:') && name.length > 0 && name.length <= 48 &&
    name.trim() === name && !/[\u0000-\u001f\u007f]/u.test(name);
}

interface NodeLike {
  id: string;
  type?: string;
  data?: { type?: string; params?: { [key: string]: unknown }; flowrlModule?: unknown };
}
interface Wire {
  id?: string;
  source: string;
  target: string;
  sourceHandle?: string | null;
  targetHandle?: string | null;
}
export interface ArchitectureModule {
  id: string;
  nodes: string[];
  incoming: number[];
  outgoing: number[];
}
export interface ModuleLink { source: string; target: string; edges: number[] }
export interface ModelReference {
  definition: string;
  owner: string;
  aliases: string[];
  calls: string[];
  targetOf?: string;
}

const fixedRoles = new Map<string, ModuleRole>([
  ['RLInput', 'input'], ['FlowRLEnv', 'input'], ['FlowRLEnvData', 'input'], ['FlowRLTarget', 'input'],
  ['RLState', 'input'], ['RLCrop', 'frontend'], ['RLJoin', 'fusion'],
  ['RLSample', 'sampling'], ['RLReplay', 'sampling'],
  ['RLLoopFields', 'rollout'], ['RLLoop', 'rollout'], ['RLImagine', 'rollout'],
  ['RLPendulum', 'rollout'], ['RLAction', 'rollout'],
  ['RLClip', 'loss'], ['RLSum', 'loss'], ['RLReturn', 'loss'],
  ['RLGAE', 'loss'], ['RLProbability', 'loss'], ['FlowRLReward', 'loss'],
  ['FlowRLTracking', 'loss'], ['FlowRLAuxLoss', 'loss'],
  ['RLOptimize', 'update'], ['RLSoftUpdate', 'update'], ['RLParameters', 'update'],
  ['FlowRLPPO', 'update'], ['FlowRLRun', 'run'], ['Start', 'run'],
]);
const features = new Set([
  'RLLayer', 'RLCall', 'RLJoin', 'RLDetach', 'RLCrop', 'RLMath', 'RLFunction',
  'RLGRU', 'RLLSTM', 'RLDelay', 'RLGRUFields', 'RLLSTMFields',
]);

export function groupArchitecture<E extends Wire>(nodes: readonly NodeLike[], edges: readonly E[]) {
  const types = new Map(nodes.map(n => [n.id, n.data?.type ?? n.type ?? '']));
  const inputs = new Map<string, Map<string, E>>();
  for (const { id } of nodes) inputs.set(id, new Map());
  for (const e of edges) {
    if (types.has(e.source)) inputs.get(e.target)?.set(e.targetHandle ?? '', e);
  }

  // Definitions with distinct output handles may return different model objects.
  // For a shared definition the first wrapper represents the alias set for display;
  // the runtime chooses its owner upon first use (CanvasLearner._network_owner).
  const byDefinition = new Map<string, ModelReference>();
  const refs = new Map<string, ModelReference>();
  const models: ModelReference[] = [];
  for (const { id } of nodes) {
    const type = types.get(id)!;
    if (!['RLLayer', 'RLNetwork', 'RLGRU', 'RLLSTM', 'RLTarget'].includes(type)) continue;
    const src = type === 'RLNetwork' ? inputs.get(id)?.get('network') : undefined;
    const key = src && JSON.stringify([src.source, src.sourceHandle]);
    const shared = key ? byDefinition.get(key) : undefined;
    if (shared) {
      shared.aliases.push(id);
      refs.set(id, shared);
      continue;
    }
    const ref: ModelReference = { definition: src?.source ?? id, owner: id, aliases: [], calls: [] };
    refs.set(id, ref);
    if (key) byDefinition.set(key, ref);
    models.push(ref);
  }

  // Follow share chains without recursing on unfinished or cyclic drafts.
  for (const { id } of nodes) {
    const type = types.get(id)!;
    if (type !== 'RLGRU' && type !== 'RLLSTM') continue;
    let owner = id;
    const seen = new Set<string>();
    while (!seen.has(owner)) {
      seen.add(owner);
      const wire = inputs.get(owner)?.get('share');
      if (wire?.sourceHandle !== 'model' || types.get(wire.source) !== type) break;
      owner = wire.source;
    }
    if (owner !== id && !inputs.get(owner)?.has('share')) {
      refs.set(id, refs.get(owner)!);
      refs.get(owner)!.aliases.push(id);
    }
  }
  for (const { id } of nodes) {
    const type = types.get(id);
    const wire = inputs.get(id)?.get('model');
    const source = wire?.sourceHandle === 'model' ? refs.get(wire.source) : undefined;
    if (type === 'RLTarget' && source) {
      // A target is a copy with its own weights, never another invocation of the source.
      const target = refs.get(id)!;
      target.targetOf = source.owner;
      target.definition = source.definition;
    } else if (type === 'RLCall') {
      source?.calls.push(id);
    } else if (type === 'RLLayer' || type === 'RLGRU' || type === 'RLLSTM') {
      refs.get(id)!.calls.push(id);
    }
  }

  // Propagate consumption backwards through tensor edges. A model reference
  // must not pull a sampling head into a second invocation's loss/loop branch.
  const uses = new Map<string, Set<ModuleRole>>();
  const queue: [string, ModuleRole][] = [];
  const mark = (id: string, role: ModuleRole) => {
    if (!features.has(types.get(id) ?? '')) return;
    const set = uses.get(id) ?? new Set<ModuleRole>();
    if (set.has(role)) return;
    set.add(role);
    uses.set(id, set);
    queue.push([id, role]);
  };
  for (const n of nodes) {
    const kind = n.data?.params?.kind;
    if (types.get(n.id) === 'RLLayer' && (kind === 'actor' || kind === 'critic')) mark(n.id, kind);
  }
  for (const e of edges) {
    const target = types.get(e.target) ?? '';
    const port = e.targetHandle;
    if (target === 'RLSample' && (port === 'actor' || port === 'critic')) mark(e.source, port);
    else if ((target === 'RLLoop' && port === 'cost') ||
             (target === 'RLOptimize' && port === 'loss')) mark(e.source, 'loss');
    else if (target === 'RLJoin') mark(e.source, 'frontend');
    else if (fixedRoles.get(target) === 'rollout' || fixedRoles.get(target) === 'loss')
      mark(e.source, fixedRoles.get(target)!);
  }
  for (const [id, role] of queue) {
    if (types.get(id) === 'RLJoin') continue;
    for (const e of inputs.get(id)!.values()) {
      if (e.sourceHandle !== 'model' && e.targetHandle !== 'fn') mark(e.source, role);
    }
  }
  const moduleByNode = Object.create(null) as Record<string, string>;
  for (const { id } of nodes) {
    const type = types.get(id)!;
    const roles = uses.get(id);
    const fallback = features.has(type) ? 'frontend' : 'other';
    moduleByNode[id] = fixedRoles.get(type) ??
      (roles?.size === 1 ? [...roles][0] : fallback);
  }
  const owners = models.filter(m => refs.get(m.owner) === m);
  for (const ref of owners) {
    const type = types.get(ref.owner);
    if (type !== 'RLNetwork' && type !== 'RLTarget') continue;
    const roles = new Set(ref.calls.map(id => moduleByNode[id]));
    const role = roles.size === 1 ? [...roles][0] : 'frontend';
    for (const id of [ref.owner, ...ref.aliases]) moduleByNode[id] = role;
    if (type === 'RLNetwork') moduleByNode[ref.definition] = role;
  }

  const groups = new Map<string, ArchitectureModule>();
  for (const n of nodes) {
    const override = n.data?.flowrlModule;
    if (isModuleOverride(override)) moduleByNode[n.id] = override;
    const id = moduleByNode[n.id];
    if (!groups.has(id)) groups.set(id, { id, nodes: [], incoming: [], outgoing: [] });
    groups.get(id)!.nodes.push(n.id);
  }
  const pairs = new Map<string, ModuleLink>();
  edges.forEach((e, i) => {
    const source = moduleByNode[e.source], target = moduleByNode[e.target];
    if (!source || !target || source === target) return;
    groups.get(source)!.outgoing.push(i);
    groups.get(target)!.incoming.push(i);
    const key = JSON.stringify([source, target]);
    if (!pairs.has(key)) pairs.set(key, { source, target, edges: [] });
    pairs.get(key)!.edges.push(i);
  });
  const modules = [...groups.values()].sort((a, b) =>
    MODULE_ROLES.indexOf(a.id as ModuleRole) - MODULE_ROLES.indexOf(b.id as ModuleRole));
  return { modules, moduleByNode, links: [...pairs.values()], models: owners, edges };
}

export type Architecture = ReturnType<typeof groupArchitecture>;
