// The page with all settings of a model.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { readFields } from "../../../netlab_ui/static/editing/schema.js";
import { emptyAnswer, modelView } from "../../../netlab_ui/static/editing/view.js";
import { settingsOf } from "../../../netlab_ui/static/pages/model/settings.js";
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
  assert.deepEqual([at(parts, "questions/q").Type, at(parts, "questions/q")["Random cases"], at(parts, "questions/q")["Traffic scale"]], [["Lost traffic"], ["2,500"], ["1", true]]);
  assert.deepEqual([at(parts, "domains/net").Nodes, at(parts, "questions/q").Demands], [["3 nodes"], ["d, 1 demand"]], "a selection has the number of its elements");
  assert.deepEqual(at(parts, "failures/mix"), { "75%": ["1 × links"], "25%": ["1 × nodes"] });
});

test("a field that the file leaves out has the default that NetLab-Model states", async () => {
  const text = source.replace(", failures: mix, iterations: 2500, seed: 1", ""), draft = new Draft(text), parts = settingsOf(draft, modelView(await drawing(text), draft), schema, true);
  const asked = at(parts, "questions/q");
  assert.deepEqual([asked.Failures, asked["Random cases"], asked["Random seed"], asked["Traffic scale"]], [["Not set", "the healthy case only"], ["Not set", "an exact study"], ["Not set", "an exact study"], ["1", true]]);
  assert.deepEqual(at(parts, "domains/net").Allocation, ["equal", true], "a rule for some routings is said for the one that is chosen");
  assert.deepEqual([at(parts, "domains/net")["Source allocation"], at(parts, "demands/d").Priority], [undefined, undefined], "a rule for several cases is in the tooltip of the field");
  // Without a mode this demand is accepted, but another one may be refused: that is no default.
  assert.equal(at(parts, "demands/d").Mode, undefined);
});

test("a default that depends on the routing is the one that NetLab-Model takes with it", async () => {
  const listed = routing => {
    const text = source.replace("routing: shortest_paths", `routing: ${routing}`).replace("vars: {", "vars: {fixed: pinned, "), draft = new Draft(text), net = at(settingsOf(draft, modelView({ ...emptyAnswer() }, draft), schema, true), "domains/net");
    return [net.Allocation, net["Source allocation"]];
  };
  assert.deepEqual(listed("centralized_te"), [undefined, ["optimized", true]], "a controller reads no allocation, and NetLab-Model refuses one");
  assert.deepEqual(listed("pinned"), [["equal", true], undefined]);
  assert.deepEqual(listed("$fixed"), [["equal", true], undefined]);
  assert.deepEqual([listed("bgp"), listed("open_r")], [[undefined, undefined], [undefined, undefined]]);
  assert.deepEqual(listed("centralized_te, source_allocation: equal")[1], ["Equal"], "a value of the file stays");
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

test("an attribute with the name of a field stands beside it", () => {
  const forms = ["capex: 650000, power: 900, attrs.capex: 7, attrs.power: 3", "attrs.capex: 7, attrs.power: 3, capex: 650000, power: 900", "capex: 650000, power: 900, attrs: {capex: 7, power: 3}", "attrs: {capex: 7, power: 3}, capex: 650000, power: 900"];
  for (const form of forms) {
    const draft = new Draft(`components: {Big: {${form}}, Small: {attrs.capex: 8}}\n`), { columns, rows } = settingsOf(draft, modelView({ ...emptyAnswer() }, draft), schema, true).find(one => one.table).table;
    assert.deepEqual(columns.map(([label, unit]) => [label, unit]), [["Cost", ""], ["Power, typical", "W"], ["Power, maximum", "W"], ["Capex (attribute)", ""], ["Power (attribute)", ""]], form);
    assert.deepEqual(rows.map(([name, , all]) => [name, ...all]), [["Big", "650,000", "900", "–", "7", "3"], ["Small", "–", "–", "–", "8", "–"]], form);
  }
  const draft = new Draft(source.replace("rate: $load", "rate: $load, attrs.rate: 5, attrs.team: core"));
  assert.deepEqual(Object.entries(at(settingsOf(draft, modelView({ ...emptyAnswer() }, draft), schema, true), "demands/d")).filter(([name]) => /^(rate|team)/i.test(name)), [["Rate", ["1,200 Gb/s"]], ["rate (attribute)", ["5"]], ["team", ["core"]]]);
});

test("the size of a selection that differs between runs is not said for all of them", async () => {
  const text = `${source.replace("demands: d,", "demands: $asked,").replace("load: 1200", "load: 1200, asked: d")}study: {vars: {asked: [d, '**']}}\n`, draft = new Draft(text);
  assert.deepEqual(at(settingsOf(draft, modelView(await drawing(source), draft), schema, true), "questions/q").Demands, ["d, **"]);
});

test("equipment stands in one table, and the steps that a recipe does not use are named", () => {
  const draft = new Draft("components: {R: {capex: 650000, attrs.ports: 32}, O: {capex: 900, power: 12}}\nrecipe: [{sites: {pops: 1, dc_at: []}}]\n");
  const parts = settingsOf(draft, modelView({ ...emptyAnswer() }, draft), schema, true), { columns, rows } = parts.find(one => one.table).table;
  assert.deepEqual(columns.map(([label]) => label), ["Cost", "Power, typical", "Power, maximum", "Ports"]);
  assert.deepEqual(rows.map(([name, , all]) => [name, ...all]), [["R", "650,000", "–", "–", "32"], ["O", "900", "12", "–", "–"]]);
  assert.deepEqual(parts.slice(0, 2).map(one => one.title), ["Sites", "Steps not used"]);
  assert.ok(parts[1].rows.some(([name]) => name === "Site links") && !parts[1].rows.some(([name]) => name === "Sites"));
});
