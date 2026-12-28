// Contract test for the editor adapter. The actual editor is a separate GUI check.
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
const source = await readFile(new URL("../integrations/flowrl-designer/frontend/index.js", import.meta.url));
const {default: activate, openCandidate} = await import("data:text/javascript;base64," + source.toString("base64"));
let opened = 0;
let applied;
const host = {
  apiVersion: 7,
  ui: { addToolbarButton(options) { assert.equal(options.id, "import-plan"); } },
  workspace: {
    openGraphs([entry]) {
      assert.equal(entry.persist, false);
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
host.workspace.applyOperations = () => ({committed:false, conflict:"revision_mismatch"});
await assert.rejects(openCandidate(host, plan), /revision_mismatch/);
