import assert from "node:assert/strict";
import { test } from "node:test";

import { answerLabel } from "../../netlab_ui/static/project-answer.js";
import { recordRelationship } from "../../netlab_ui/static/project-evidence.js";

const sha = letter => `sha256:${letter.repeat(64)}`;
const path = "/work/capacity.yaml";

test("the previous answer names the version it was computed from", () => {
  const source = { id: "f1", name: "capacity.yaml", sha256: sha("a") };
  const label = (saved, dirty = false) => answerLabel(source, { saved: { id: "f1", sha256: sha("a"), ...saved }, dirty });
  assert.equal(label({}), "Answer of capacity.yaml, version aaaaaaaa. The open file is the same.");
  assert.equal(label({ sha256: sha("b") }), "Answer of capacity.yaml, version aaaaaaaa. The open file is version bbbbbbbb.");
  assert.match(label({}, true), /The draft has unsaved changes\.$/);
  assert.match(label({ id: "f2" }), /Another file is open\.$/);
  assert.equal(answerLabel(null), "These records do not name a file.");
});

function relation({ row = "capacity-1", study = "a", step = "c", model = "d", shown = "capacity-1", inputs = ["c"] }) {
  const record = { id: "r", row, record_revision: "1", content_sha256: "2", provenance: {
    model: { sha256: sha(model) },
    input_files: [{ kind: "study", path, sha256: sha(study) }],
    build: { input_files: step ? [{ kind: "step", path: "/work/sites.csv", sha256: sha(step), step: 0, parameter: "file" }] : [] },
  } };
  return recordRelationship(record, { dirty: false, saved: { id: "f1", kind: "model", source: path, sha256: sha("a") },
    preview: { source: { id: "f1", kind: "model", source: path, sha256: sha("a") }, row: shown, document_sha256: sha("d"),
      inputs: inputs.map(item => ({ source: "/work/sites.csv", sha256: sha(item) })), libraries: [], results: [] } });
}

test("a record of a study is compared with the open study by its file, its inputs and its own row", () => {
  assert.equal(relation({}).state, "match");
  const other = relation({ row: "capacity-2", model: "e" });
  assert.equal(other.state, "match");
  assert.match(other.text, /The preview shows row capacity-1 of the study\.$/);
  assert.equal(relation({ model: "e" }).state, "different");
  assert.equal(relation({ study: "b" }).state, "different");
  assert.equal(relation({ step: "e" }).state, "different");
  assert.equal(relation({ inputs: [] }).state, "unknown");
});
