// What a new part of a model says, and that a new domain never refuses traffic by itself.
import assert from "node:assert/strict";
import test from "node:test";

import {
  addDemand, addDomain, addFailure, addOther, addQuestion, addRule, addStep, failureNames,
} from "../../../netlab_ui/static/editing/additions.js";
import { changes } from "../../../netlab_ui/static/editing/changes.js";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { accepted, model } from "./netlab.mjs";

const two = "network:\n  nodes: {A: {}, B: {}}\n  links: {ab: {ends: [A, B], capacity: 1}}\n";
const admission = async text => (await accepted(text)).domains.map(one => one.admission);

test("every way to a first domain writes admission: none", async () => {
  const view = await accepted(two);
  const ways = {
    domain: draft => addDomain(draft), demand: draft => addDemand(draft, view, true),
    question: draft => { draft.put(["demands", "x"], { source: "A", destination: "B", rate: 1 }); addQuestion(draft, view, "placement"); },
    traffic: draft => changes.traffic(draft, { total: 1 }),
  };
  for (const [name, add] of Object.entries(ways)) {
    const draft = new Draft(two);
    add(draft);
    assert.deepEqual(await admission(draft.text), ["none"], name);
  }
});

test("a domain that the file has stays as it is", async () => {
  const draft = new Draft(`${two}domains: {own: {nodes: '**', forwarding: {routing: shortest_paths, admission: controlled}}}\n`);
  addDemand(draft, await accepted(draft.text), false);
  assert.deepEqual(await admission(draft.text), ["controlled"]);
});

test("each kind of failure and question is accepted", async () => {
  const draft = new Draft(model("fibre")), view = await accepted(draft.text);
  for (const kind of ["link", "node", "cable", "place", "mix"]) addFailure(draft, view, kind);
  assert.deepEqual(draft.value(["failures", "one-cable"]).physical.length, 4, "cables of several kinds are listed by name");
  for (const type of ["max_scale", "placement", "max_flow"]) addQuestion(draft, view, type);
  const seen = await accepted(draft.text);
  assert.ok(["one-link-2", "one-node", "one-cable", "one-place", "mix"].every(name => seen.failures.includes(name)), seen.failures);
  assert.deepEqual(draft.value(["questions", "lost-traffic"]),
    { type: "placement", demands: "x", failures: "mix", scale: "growth", iterations: 1000, seed: 1 });
  addRule(draft);
  assert.deepEqual(draft.rules, [{ nodes: "**", set: { "attrs.name": "value" } }]);
  assert.equal(addOther(draft, view, "components"), "Router");
});

test("a step takes its place before the steps that need it, and the only file that fits", () => {
  const step = (name, more = {}) => ({ name, fields: [], ...more });
  const file = { name: "file", types: ["file"], needed: true };
  const steps = [step("geography", { fields: [file] }), step("sites", { start: { pops: 2 } }), step("traffic", { start: { seed: 1 } }), step("add")];
  const draft = new Draft("recipe:\n  - sites: {pops: 1}\n  - add: {demands: {x: {source: A, destination: B, rate: 1}}}\nstudy: {vars: {seed: [1, 2]}}\n");
  const view = { demands: [] }, files = [{ name: "map.json" }, { name: "notes.csv" }];
  assert.equal(addStep(draft, view, { spec: steps[2], steps, files }), 1);
  assert.equal(addStep(draft, view, { spec: steps[0], steps, files }), 0);
  assert.deepEqual(draft.value(["recipe"]).slice(0, 3), [{ geography: { file: "map.json" } }, { sites: { pops: 1 } }, { traffic: { seed: "$seed" } }]);
});

test("a new question names failures and a scale that NetLab knows by that name", async () => {
  const text = `${two}demands: {d: {source: A, destination: B, rate: 1}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
failures: {g: {failures: {one: {links: ab}}}, cut: {count: 1}, 'cut[$p]': {links: ab}}
questions: {q: {count: 1}, 'q[$p]': {type: max_scale, demands: d, resolution: 0.1}}
`, draft = new Draft(text), view = await accepted(text), name = addQuestion(draft, view, "placement");
  assert.deepEqual(draft.value(["questions", name]), { type: "placement", demands: "d", failures: "g/one" });
  assert.deepEqual(failureNames(draft, view), ["g/one", "cut[1]"]);
  await accepted(draft.text);
});
