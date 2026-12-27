// The times of recovery, from a model that has none.
import assert from "node:assert/strict";
import test from "node:test";
import { changes } from "../../../netlab_ui/static/editing/changes.js";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { modelView } from "../../../netlab_ui/static/editing/view.js";
import { timesOf } from "../../../netlab_ui/static/pages/model/times.js";
import { drawing } from "./netlab.mjs";

const model = routing => `network: {nodes: {a: {asn: 1}, b: {asn: 1}}, links: {ab: {ends: [a, b], capacity: 10}, ba: {ends: [b, a], capacity: 10, delay: 3}}}
domains: {net: {nodes: '**', forwarding: {routing: ${routing}, admission: none}}}
demands: {d: {source: a, destination: b, rate: 1}}
failures: {one: {links: '**', any: 1}}
questions: {lost: {type: placement, demands: d, failures: one}}
`;
const read = async text => { const draft = new Draft(text); return timesOf(draft, modelView(await drawing(text), draft)); };

test("the form asks for what the routing uses, in the unit of the model", async () => {
  const plain = await read(model("shortest_paths").replace(", delay: 3", "")), overBgp = await read(model("bgp"));
  assert.deepEqual([plain.unit, plain.start], ["s", { notice: "1", compute: "10", install: "1", follow: "60" }]);
  assert.equal(overBgp.unit, "s", "the file has a delay already, which is in seconds");
  assert.deepEqual([overBgp.start.decide, overBgp.start.delay, overBgp.facts.undelayed], ["0.1", "0.01", [["network", "links", "ab"]]]);
});

test("NetLab accepts the model with its times, and the form shows them again", async () => {
  const text = model("shortest_paths").replace(", delay: 3", ""), { start, facts, setAdmission } = await read(text), draft = new Draft(text);
  changes.times(draft, { ...facts, ...Object.fromEntries(Object.entries(start).map(([name, value]) => [name, Number(value)])), compute: 7, repair: true, failures: ["one"], setAdmission });
  const again = await read(draft.text), next = new Draft(draft.text);
  assert.deepEqual([again.unit, again.start.compute, again.repair], ["s", "7", true]);
  changes.times(next, { ...again.facts, notice: 1, compute: 8, install: 1, follow: 90, repair: true, failures: undefined, setAdmission });
  const questions = Object.values(next.section("questions"));
  assert.deepEqual([questions.length, questions[1].horizon, next.value(["domains", "net", "spf_delay"])], [2, 90, 8]);
  assert.ok(!(await drawing(next.text)).refused);
});

test("a value says whether the model has it, and questions stay as they are without a simulated time", async () => {
  const text = model("shortest_paths").replace(", delay: 3", "").replace("nodes: '**', forwarding", "nodes: '**', spf_delay: 7, forwarding"), { start, stated, facts } = await read(text), draft = new Draft(text);
  assert.deepEqual([start.compute, ["notice", "compute", "install", "follow"].map(stated)], ["7", [false, true, false, false]]);
  changes.times(draft, { ...facts, notice: 1, compute: 8, install: 1, repair: false });
  assert.deepEqual([draft.value(["domains", "net", "spf_delay"]), Object.keys(draft.section("questions"))], [8, ["lost"]]);
});
