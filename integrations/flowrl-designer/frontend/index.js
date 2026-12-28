// Self-contained ES module for CodefyUI's public plugin API. Never save or run.
const nodes = new Set((
  "Start FlowRLEnv FlowRLRun RLInput RLLayer RLSample RLClip RLSum RLOptimize RLDetach " +
  "RLMath RLCall RLAction RLLoop RLLoopFields RLPendulum RLGRU RLLSTM RLReplay RLGAE " +
  "RLProbability RLReturn RLJoin RLImagine"
).split(" "));
const ops = new Set(["add_node", "set_params", "remove_node", "connect", "remove_edge"]);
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
  if (graph.subgraphs?.length || graph.presets?.length || graph.segmentGroups?.length ||
      !graph.nodes.every(n => nodes.has(n.type))) throw Error("只支持内置的扁平强化学习图");
  const types = new Map(graph.nodes.map(n => [n.id, n.type]));
  for (const change of plan.operations) {
    if (!ops.has(change.op)) throw Error("不支持的画布操作");
    if (change.op === "add_node") {
      if (!nodes.has(change.node_type) || types.has(change.ref)) throw Error("类型或引用无效");
      types.set(change.ref, change.node_type);
    }
    for (const [key, value] of Object.entries(change.params ?? {})) {
      if (!safeKeys.has(key) || !["string", "number", "boolean"].includes(typeof value) ||
          (key === "env_id" && !["CartPole-v1", "TorchRL-Pendulum-v0"].includes(value)) ||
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
    operations: [...plan.operations, {op: "auto_layout"}],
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
          await openCandidate(api, JSON.parse(input.value), file.files[0]);
          dialog.close();
          api.ui.toast("请复查临时画布并执行接线预检。原图未修改。", "info");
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
