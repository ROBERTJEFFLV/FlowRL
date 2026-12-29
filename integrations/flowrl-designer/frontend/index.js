// Self-contained ES module for CodefyUI's public plugin API. Never save or run.
const nodes = new Set((
  "Start FlowRLEnv FlowRLRun RLInput RLLayer RLSample RLClip RLSum RLOptimize RLDetach " +
  "RLMath RLCall RLAction RLLoop RLLoopFields RLPendulum RLGRU RLLSTM RLReplay RLGAE " +
  "RLProbability RLReturn RLJoin RLImagine"
).split(" "));
const ops = new Set(["add_node", "set_params", "set_module", "remove_node", "connect", "remove_edge"]);
// The plugin is shipped as a standalone module. Keep this contract in sync
// with architecture.ts via tests/fixtures/module_roles.json.
const roles = new Set("input frontend fusion actor critic sampling rollout loss update run other".split(" "));
function isModuleOverride(value) {
  if (typeof value !== "string") return false;
  if (roles.has(value)) return true;
  const name = value.slice(5);
  return value.startsWith("user:") && name.length > 0 && name.length <= 48 &&
    name.trim() === name && !/[\u0000-\u001f\u007f]/u.test(name);
}
const environments = new Set(["CartPole-v1", "TorchRL-Pendulum-v0"]);
const safeKeys = new Set((
  "env_id num_envs audit eval_steps kind width freeze steps updates gamma lam clip a b c d " +
  "lr repeats optimizer mode factor op k deterministic horizon bptt hidden sequence capacity size axis"
).split(" "));

export async function openCandidate(api, plan, file) {
  if (plan.schema !== "flowrl.graphops.1" || !Array.isArray(plan.operations) ||
      !plan.operations.length || plan.operations.length > 96) throw Error("无效的候选方案");
  let graph = {nodes: [], edges: []};
  if (plan.graph !== null) {
    if (!file || file.size > 256 * 1024) throw Error("请选取原始导出文件（最大 256 KiB）");
    const bytes = await file.arrayBuffer();
    const hash = await crypto.subtle.digest("SHA-256", bytes);
    const revision = Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("");
    if (revision !== plan.revision) throw Error("原图版本不匹配，请重新生成方案");
    graph = JSON.parse(new TextDecoder().decode(bytes));
  }
  const groupingOnly = plan.operations.every(change => change?.op === "set_module");
  if (plan.display_only && !groupingOnly) throw Error("展示方案仅允许修改模块归属");
  if (!Array.isArray(graph.nodes) || !Array.isArray(graph.edges) ||
      graph.subgraphs?.length || graph.presets?.length || graph.segmentGroups?.length) {
    throw Error("仅支持扁平强化学习图");
  }
  const types = new Map();
  for (const n of graph.nodes) {
    if (!n || typeof n.id !== "string" || !n.id || types.has(n.id) ||
        typeof n.type !== "string" || !n.type) throw Error("节点类型或 ID 无效");
    types.set(n.id, n.type);
    if (!nodes.has(n.type)) {
      if (n.type === "PythonScript" || n.type === "RLFunction") throw Error("不支持脚本");
      if (!groupingOnly) throw Error("含未知节点的图仅可修改模块归属");
      continue; // Unknown nodes stay opaque, including any same-named fields.
    }
    const p = n.data?.params ?? {};
    if (p.window || p.fixed_batch || p.checkpoint ||
        (n.type === "FlowRLEnv" && ((p.backend ?? "gym") !== "gym" || !environments.has(p.env_id)))) {
      throw Error("不支持外部绑定或未获准的环境");
    }
  }
  const used = new Set(types.keys());
  for (const change of plan.operations) {
    if (!ops.has(change?.op)) throw Error("不支持的画布操作");
    if (change.op === "set_module") {
      if (Object.keys(change).some(k => !["op", "node_id", "module"].includes(k)) ||
          !types.has(change.node_id) ||
          (change.module !== "auto" && !isModuleOverride(change.module))) {
        throw Error("模块归属或节点引用无效");
      }
      continue;
    }
    if (change.op === "add_node") {
      if (!nodes.has(change.node_type) || used.has(change.ref) ||
          typeof change.ref !== "string" || !/^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,95}$/.test(change.ref) ||
          ["__proto__", "constructor", "prototype"].includes(change.ref)) throw Error("类型或引用无效");
      used.add(change.ref);
      types.set(change.ref, change.node_type);
    }
    if (change.op === "remove_node") types.delete(change.node_id);
    for (const [key, value] of Object.entries(change.params ?? {})) {
      if (!safeKeys.has(key) || !["string", "number", "boolean"].includes(typeof value) ||
          (key === "env_id" && !environments.has(value)) ||
          (key === "mode" && (types.get(change.node_id ?? change.ref) !== "RLDetach" ||
                                !["scale", "detach"].includes(value)))) {
        throw Error("参数不属于设计工具允许的范围");
      }
    }
  }
  const [tab] = api.workspace.openGraphs([{title: "FlowRL · 候选", graph, persist: false}]);
  if (tab.error) throw Error(tab.error);
  const result = api.workspace.applyOperations({
    tabId: tab.tabId, expectedRevision: tab.revision, atomic: true,
    operations: groupingOnly ? [...plan.operations] : [...plan.operations, {op: "auto_layout"}],
  });
  if (!result.committed) {
    throw Error(result.conflict || result.results.find(x => !x.ok)?.error || "无有效修改");
  }
  return result;
}

export default function activate(api) {
  if (api.apiVersion < 5) throw Error("需要 CodefyUI 插件 API 5 或更新版本");
  api.ui.addToolbarButton({
    id: "import-plan", icon: "RL", tooltip: "在新标签中打开 FlowRL MCP 方案",
    onClick() {
      const dialog = document.createElement("dialog");
      const note = document.createElement("p");
      note.textContent = "只粘贴已审阅的 editor_plan。已有图请选取原始导出文件，空白方案无需文件。";
      const input = document.createElement("textarea");
      input.rows = 14;
      input.cols = 65;
      const file = document.createElement("input");
      file.type = "file";
      file.accept = ".json";
      const apply = document.createElement("button");
      apply.textContent = "打开临时候选图";
      const cancel = document.createElement("button");
      cancel.textContent = "取消";
      cancel.onclick = () => dialog.close();
      apply.onclick = async () => {
        apply.disabled = true;
        try {
          const plan = JSON.parse(input.value);
          await openCandidate(api, plan, file.files[0]);
          dialog.close();
          api.ui.toast(plan.display_only ? "仅展示分组，未执行原生预检。原图未修改。"
            : "请复查临时画布并执行接线预检。原图未修改。", "info");
        } catch (err) {
          note.textContent = err.message;
          apply.disabled = false;
        }
      };
      dialog.append(note, input, document.createElement("br"), file, apply, cancel);
      dialog.onclose = () => dialog.remove();
      document.body.append(dialog);
      dialog.showModal();
    },
  });
}
