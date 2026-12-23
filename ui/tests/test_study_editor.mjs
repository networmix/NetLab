import assert from "node:assert/strict";
import { test } from "node:test";

import { answerLabel } from "../../netlab_ui/static/project-answer.js";

const sha = letter => `sha256:${letter.repeat(64)}`;

test("the previous answer names the version it was computed from", () => {
  const source = { id: "f1", name: "capacity.yaml", sha256: sha("a") };
  const label = (saved, dirty = false) => answerLabel(source, { saved: { id: "f1", sha256: sha("a"), ...saved }, dirty });
  assert.equal(label({}), "Answer of capacity.yaml, version aaaaaaaa. The open file is the same.");
  assert.equal(label({ sha256: sha("b") }), "Answer of capacity.yaml, version aaaaaaaa. The open file is version bbbbbbbb.");
  assert.match(label({}, true), /The draft has unsaved changes\.$/);
  assert.match(label({ id: "f2" }), /Another file is open\.$/);
  assert.equal(answerLabel(null), "These records do not name a file.");
});
