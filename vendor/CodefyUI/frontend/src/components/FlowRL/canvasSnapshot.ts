import { publicRewardTerms } from './rewardDeclarations';
import { tabHasUnsavedWork, type TabState } from '../../store/tabStore';
import type { NodeDefinition, PortDefinition } from '../../types';
import { livePorts } from '../../utils/livePorts';
import { groupArchitecture, isModuleOverride, MODULE_ROLES } from './architecture';

const identifier = /^[\p{L}\p{N}_.:-]{1,256}$/u;
const privateText = /[\\/]|(?:password|passwd|secret|token|api[_-]?key|authorization|密码|密钥)\s*[:=]|(?:^|[^\w])(?:sk-|ghp_|github_pat_)[a-z0-9_-]{8,}/iu;

function checked(value: string) {
  // Don't rewrite IDs. Redaction could merge two nodes or misdirect a wire.
  if (typeof value !== 'string' || !identifier.test(value) || privateText.test(value)) {
    throw new Error('画布标识含路径、敏感内容或不支持的字符，无法分享。');
  }
  return value;
}

function publicPort({ name, data_type }: PortDefinition) {
  return { name: checked(name), data_type: checked(data_type) };
}

// Numeric parameter names from flowrl_mcp.designer._PORTS. Never spread
// arbitrary plugin data or infer permission from a value being numeric.
const publicNumbers = new Map<string, string[]>([
  ['FlowRLEnv', ['num_envs']], ['FlowRLRun', ['eval_steps']],
  ['FlowRLReward', ['index', 'base_weight', 'feature_weight', 'end_weight', 'custom_weight']],
  ['FlowRLEnvData', ['index', 'weight', 'offset', 'scale']],
  ['RLLayer', ['width']], ['RLSample', ['steps', 'updates']],
  ['RLClip', ['gamma', 'lam', 'clip']], ['RLSum', ['a', 'b', 'c', 'd']],
  ['RLOptimize', ['lr', 'clip', 'repeats']], ['RLDetach', ['factor']],
  ['RLMath', ['k']], ['RLLoop', ['horizon', 'bptt']],
  ['RLGRU', ['hidden', 'bptt', 'sequence']], ['RLLSTM', ['hidden', 'bptt', 'sequence']],
  ['RLReplay', ['capacity', 'size', 'sequence']], ['RLGAE', ['gamma', 'lam']],
  ['RLReturn', ['gamma']], ['RLImagine', ['horizon', 'bptt']],
]);

// A separate opt-in only for the exact registered built-in. Never resolve
// file references or read a cached definition, plugin, label or other field.
export function scriptSources(tab: TabState, definitions: NodeDefinition[]): Record<string, string> {
  if (tab.subgraphStack.length || !definitions.some(d => d.node_name === 'PythonScript')) return {};
  return Object.fromEntries(tab.nodes.flatMap(({id, data}) => {
    if (data.type !== 'PythonScript' || typeof data.params?.code !== 'string') return [];
    return [[checked(id), data.params.code]];
  }));
}

export function sharedPorts(type: string, definition: NodeDefinition | undefined, params: Record<string, unknown>) {
  if (!definition || /:(PythonScript|RLFunction)$/.test(type)) return;
  const ports = livePorts({ data: { type, definition, label: '', params } });
  if (type === 'PythonScript') return {
    inputs: ports.inputs.filter(p => /^in[1-8]$/.test(p.name)),
    outputs: ports.outputs.filter(p => /^out[1-8]$/.test(p.name)),
  };
  if (type === 'RLFunction') return {
    inputs: ports.inputs.filter(p => ['fn', 'a', 'b'].includes(p.name)),
    outputs: ports.outputs.filter(p => ['out', 'second'].includes(p.name)),
  };
  return ports;
}

/** Share only the currently edited top-level graph. Never spread a node,
 * its data, an edge or a registry definition into the returned object. */
export function canvasSnapshot(tab: TabState, definitions: NodeDefinition[]) {
  if (tab.subgraphStack?.length) throw new Error('请返回顶层画布后再分享。');
  const registry = new Map(definitions.map(d => [d.node_name, d]));
  const { modules, moduleByNode } = groupArchitecture(tab.nodes, tab.edges);
  const visible = new Map<string, { inputs: Set<string>; outputs: Set<string> }>();
  const nodes = tab.nodes.map(({ id, data }) => {
    const type = checked(data.type);
    const override = isModuleOverride(data.flowrlModule) ? data.flowrlModule : null;
    if (override && privateText.test(override)) {
      throw new Error('模块名称含路径或敏感内容，无法分享。');
    }
    // Imported or cached data.definition is not evidence of registration.
    const definition = registry.get(type);
    const ports = sharedPorts(type, definition, data.params);
    const inputs = ports?.inputs.map(publicPort) ?? [];
    const outputs = ports?.outputs.map(publicPort) ?? [];
    if (ports) {
      visible.set(id, {
        inputs: new Set(['__trigger', ...inputs.map(p => p.name)]),
        outputs: new Set(['trigger', ...outputs.map(p => p.name)]),
      });
    }
    const fields: Record<string, number> = {};
    for (const key of ports ? publicNumbers.get(type) ?? [] : []) {
      const value = data.params?.[key];
      if (typeof value === 'number' && Number.isFinite(value)) fields[key] = value;
    }
    const terms = ports && type === 'FlowRLReward' ? publicRewardTerms(data.params?.reward_terms) : undefined;
    return { id: checked(id), type, module: moduleByNode[id], module_override: override, inputs, outputs,
      ...(terms ? { reward_terms: terms } : {}),
      ...(Object.keys(fields).length ? { fields } : {}) };
  });
  const edges = tab.edges.map(({ id, source, target, sourceHandle, targetHandle }) => ({
    id: checked(id), source: checked(source), target: checked(target),
    sourceHandle: sourceHandle && visible.get(source)?.outputs.has(sourceHandle) ? sourceHandle : null,
    targetHandle: targetHandle && visible.get(target)?.inputs.has(targetHandle) ? targetHandle : null,
  }));
  return {
    revision: tab.revision, saved_revision: tab.savedRevision ?? null, unsaved: tabHasUnsavedWork(tab),
    nodes, edges, module_roles: [...MODULE_ROLES], modules,
  };
}
