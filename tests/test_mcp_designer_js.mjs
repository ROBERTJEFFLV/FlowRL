// Contract test for the editor adapter. The actual editor is a separate GUI check.
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
const source = await readFile(new URL("../integrations/flowrl-designer/frontend/index.js", import.meta.url));
const {default: activate, openCandidate} = await import("data:text/javascript;base64," + source.toString("base64"));
let opened = 0;
let applied;
let lastGraph;
const host = {
  apiVersion: 7,
  ui: { addToolbarButton(options) { assert.equal(options.id, "import-plan"); } },
  workspace: {
    openGraphs([entry]) {
      assert.equal(entry.persist, false);
      lastGraph = entry.graph;
      opened++;
      return [{tabId: "new", revision: 7}];
    },
    applyOperations(options) { applied = options; return {committed: true}; },
  },
};
activate(host);
const plan = {schema: "flowrl.graphops.1", graph: null,
  operations: [{op: "add_node", ref: "cut", node_type: "RLDetach"}]};
await openCandidate(host, plan);
assert.equal(applied.atomic, true);
assert.equal(applied.tabId, "new");
assert.equal(applied.expectedRevision, 7);
assert.equal(applied.operations.at(-1).op, "auto_layout");
await assert.rejects(openCandidate(host, {...plan, operations: [{op: "clear_graph"}]}));
await assert.rejects(openCandidate(host, {...plan, operations: [{op: "add_node", node_type: "PythonScript"}]}));
const file = new Blob([JSON.stringify({nodes: [], edges: []})]);
const based = {...plan, graph: "P0.json", revision: "wrong"};
await assert.rejects(openCandidate(host, based, file), /版本/);
assert.equal(opened, 1);
based.revision = Buffer.from(await crypto.subtle.digest("SHA-256", await file.arrayBuffer())).toString("hex");
await openCandidate(host, based, file);
assert.equal(opened, 2);

const cases = JSON.parse(await readFile(new URL("./fixtures/module_roles.json", import.meta.url), "utf8"));
const group = (node_id, module) => ({op: "set_module", node_id, module});
const input = {op: "add_node", ref: "input", node_type: "RLInput"};
const link = {op: "connect", source: "input", source_handle: "vector", target: "cut", target_handle: "x"};
const mixed = [input, ...plan.operations, group("cut", "actor"), link, group("cut", "user:策略头")];
let calls = opened;
await openCandidate(host, {...plan, operations: mixed});
assert.equal(opened, calls + 1);
assert.equal(applied.atomic, true);
assert.deepEqual(applied.operations, [...mixed, {op: "auto_layout"}]);

async function fromGraph(graph, operations, extra = {}) {
  const file = new Blob([JSON.stringify(graph)]);
  const revision = Buffer.from(await crypto.subtle.digest("SHA-256", await file.arrayBuffer())).toString("hex");
  return openCandidate(host, {...based, revision, operations, ...extra}, file);
}

const actorLab = JSON.parse(await readFile(new URL("../docs/ActorLab.json", import.meta.url), "utf8"));
const actor = actorLab.nodes.find(n => n.type === "RLLayer").id;
assert.deepEqual(cases.valid.filter(value => !value.startsWith("user:")), cases.roles);
for (const value of [...cases.valid, "auto"]) {
  const operations = [group(actor, value)];
  await fromGraph(actorLab, operations);
  assert.deepEqual(applied.operations, operations); // No layout step for a display-only change.
  assert.deepEqual(lastGraph, actorLab);
}
calls = opened;
for (const value of cases.invalid) {
  await assert.rejects(fromGraph(actorLab, [group(actor, value)]), /归属/);
}
for (const operations of [
  [group("later", "actor"), {...input, ref: "later"}],
  [input, input], [{...input, ref: actor}], [{...input, ref: "__proto__"}],
  [{op: "remove_node", node_id: actor}, group(actor, "auto")],
  [{op: "remove_node", node_id: actor}, {...input, ref: actor}],
  [{...group(actor, "auto"), params: {width: 32}}],
  [group(actor, "actor"), {op: "set_params", node_id: actor, params: {script: "blocked"}}],
]) await assert.rejects(fromGraph(actorLab, operations));
assert.equal(opened, calls);

const opaque = {id: "unknown", type: "ResearchFeature", position: {x: 19, y: 31},
  data: {params: {privateSetting: "local", window: 5}, flowrlModule: "critic"}};
const unknown = {...actorLab, nodes: [...actorLab.nodes, opaque]};
const display = [group(opaque.id, "user:实验"), group(opaque.id, "auto")];
await fromGraph(unknown, display, {display_only: true});
assert.deepEqual(applied.operations, display);
assert.deepEqual(lastGraph, unknown);
calls = opened;
for (const change of [
  input, {...link, source: opaque.id}, {...link, op: "remove_edge"},
  {op: "remove_node", node_id: opaque.id},
  {op: "set_params", node_id: opaque.id, params: {width: 8}},
  {op: "set_params", node_id: actor, params: {width: 8}},
]) await assert.rejects(fromGraph(unknown, [...display, change]), /未知节点/);
await assert.rejects(fromGraph(actorLab, [input], {display_only: true}), /展示/);
for (const type of ["PythonScript", "RLFunction"]) {
  await assert.rejects(fromGraph({nodes: [{...opaque, type}], edges: []}, display), /脚本/);
}
for (const params of [{window: "{}"}, {fixed_batch: "batch.pt"}, {checkpoint: "model.pt"}]) {
  await assert.rejects(fromGraph({nodes: [{...opaque, type: "FlowRLRun", data: {params}}], edges: []}, display), /绑定/);
}
assert.equal(opened, calls);
host.workspace.applyOperations = () => ({committed:false, conflict:"revision_mismatch"});
await assert.rejects(openCandidate(host, plan), /revision_mismatch/);
