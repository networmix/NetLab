// The page with all settings of a model.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/next/editing/draft.js";
import { readFields } from "../../../netlab_ui/static/next/editing/schema.js";
import { modelView } from "../../../netlab_ui/static/next/editing/view.js";
import { settingsOf } from "../../../netlab_ui/static/next/pages/model/settings.js";
import { drawing, languageFields, studied } from "./netlab.mjs";

const schema = readFields(await languageFields());
const source = `units: {rate: Gb/s}
network: {nodes: {a: {}, b: {}, c: {}}, links: {ab: {ends: [a, b], capacity: 10}, bc: {ends: [b, c], capacity: 10}}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
demands: {d: {source: a, destination: b, rate: $load}}
failures: {mix: {modes: [{weight: $mix_weight, failures: [{links: '**', any: 1}]}, {weight: 1, failures: [{nodes: '**', any: 1}]}]}}
questions: {q: {type: placement, demands: d, failures: mix, iterations: 2500, seed: 1}}
vars: {load: 1200, mix_weight: 3}
`;
const at = (parts, address) => Object.fromEntries((parts.find(one => one.address === address)?.rows ?? []).map(([name, ...rest]) => [name, rest]));

test("every part is listed with its values in the words and units of the panel", async () => {
  const draft = new Draft(source), parts = settingsOf(draft, modelView(await drawing(source), draft), schema, true);
  assert.deepEqual(parts.map(one => one.address), ["domains/net", "demands/d", "failures/mix", "questions/q", "vars/load", "vars/mix_weight", "units"]);
  assert.deepEqual(at(parts, "domains/net").Routing, ["Shortest paths"]);
  assert.deepEqual(at(parts, "demands/d").Rate, ["1,200 Gb/s"], "a variable is shown by its value");
  assert.deepEqual(Object.keys(at(parts, "failures/mix")), ["75%", "25%"]);
  assert.deepEqual([at(parts, "questions/q").Question, at(parts, "questions/q").Iterations], [["Lost traffic"], ["2,500"]]);
});

test("a value that differs between runs is shown for each variant", async () => {
  const text = `${source.replace("load: 1200, ", "")}study: {vars: {growth: {Today: {load: 1}, Later: {load: 2}}}}\n`, draft = new Draft(text);
  const { rows } = await studied(text), parts = settingsOf(draft, modelView({ ...await drawing(source), rows }, draft), schema, true);
  assert.deepEqual(at(parts, "demands/d").Rate, [[["Today", "1 Gb/s"], ["Later", "2 Gb/s"]]]);
  assert.deepEqual(at(parts, "metrics").Runs, ["2"]);
});

test("a variant without a value of its own shows the default that it takes", async () => {
  const text = `${source.replace("load: 1200", "load: 7")}study: {vars: {growth: {Today: {seed: 1}, Later: {seed: 2, load: 9}}}}\n`, draft = new Draft(text);
  assert.deepEqual(at(settingsOf(draft, modelView(await drawing(source), draft), schema), "demands/d").Rate, [[["Today", "7 Gb/s"], ["Later", "9 Gb/s"]]]);
});
