// What a run of the page asks from the server, and how the changes of a draft are said.
import assert from "node:assert/strict";
import test from "node:test";
import { sentence } from "../../../netlab_ui/static/pages/model/changes.js";
import { chosen, missing, settings, standard } from "../../../netlab_ui/static/pages/model/run.js";

const questions = [{ name: "lost", type: "placement" }, { name: "time", type: "loss_over_time" }], plain = { valid: true, questions, study: false };

test("a run without options asks all questions and keeps delivery and recovery for time questions", () => {
  assert.deepEqual(settings(plain, standard), {
    questions: [], settings: { time_outputs: { delivery: true, tables_at: [], recovery: true } },
  });
  assert.deepEqual(settings({ ...plain, study: true }, standard), {});
});

test("the options of a run reach the server, and a study keeps what its file says", () => {
  const options = { questions: ["time"], solve: 30, build: 5, loads: true, delivery: false, timeLoads: true };
  assert.deepEqual(settings(plain, options), {
    timeout: 30, build_timeout: 5, questions: ["time"], settings: { outputs: { loads: true }, time_outputs: { delivery: false, tables_at: [], loads: true } },
  });
  assert.deepEqual(settings({ ...plain, study: true }, options), { timeout: 30, build_timeout: 5 });
});

test("a chosen question that the model has no longer is not asked", () => {
  assert.deepEqual(chosen(plain, { ...standard, questions: ["time", "gone"] }), ["time"]);
  assert.equal(chosen(plain, { ...standard, questions: ["gone"] }), null);
  assert.equal(missing({ valid: true, questions: [] }) === null, false);
});

test("a change names its object, its field and both values", () => {
  const label = (kind, field) => `${kind}.${field}`, change = { kind: "links", address: "ab", field: "capacity", before: 10, after: 20 };
  assert.equal(sentence({ ...change, status: "changed" }, label), "Link ab, links.capacity: 10 → 20");
  assert.equal(sentence({ ...change, status: "changed", before: null }, label), "Link ab, links.capacity: not set → 20");
  assert.equal(sentence({ kind: "nodes", address: "A/r[1]", status: "added", field: null }, label), "Node A/r[1] added");
  assert.equal(sentence({ kind: "domains", address: "net", status: "removed" }, label), "Routing net deleted");
});
