// Values that differ between runs. NetLab reads every text, so that a comparison made on the page also runs.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { addOption, addSeeds, axesOf, compareWith, fix, removeAxis, removeOption, renameAxis, renameOption, rowLike, settle, vary } from "../../../netlab_ui/static/editing/vary.js";
import { listed, typed } from "../../../netlab_ui/static/pages/model/values.js";
import { bindMetric, chosenMetrics, dropUnusedBindings, metricChoices, setMetrics, suggestMetrics } from "../../../netlab_ui/static/editing/metrics.js";
import { reportChoices, studied } from "./netlab.mjs";

const plain = `# two nodes
network:
  nodes: {A: {}, B: {}}
  links: {ab: {ends: [A, B], capacity: 10, delay: 1}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
demands: {d: {source: A, destination: B, rate: 12}}
failures: {cut: {links: ab, any: 1}, mix: {modes: [{weight: 1, failures: [{links: ab, any: 1}]}]}}
questions: {lost: {type: placement, demands: d, failures: cut}}
`;
const capacity = ["network", "links", "ab", "capacity"], delay = ["network", "links", "ab", "delay"];
const rows = async draft => { const said = await studied(draft.text); assert.equal(said.refused, undefined, `${said.refused}\n${draft.text}`); return said.rows; };

test("a list of values gives a run for each", async () => {
  const draft = new Draft(plain);
  assert.equal(vary(draft, capacity, 10, { values: [8, 10, 16] }), "capacity");
  assert.equal(draft.value(capacity), "$capacity");
  assert.deepEqual(await rows(draft), [{ capacity: 8 }, { capacity: 10 }, { capacity: 16 }]);
  compareWith(draft, "capacity", 8);
  renameAxis(draft, axesOf(draft)[0], "wire");
  assert.deepEqual([draft.value(capacity), draft.value(["study", "baseline"])], ["$wire", { wire: 8 }]);
  assert.deepEqual((await rows(draft))[2], { wire: 16 });
  fix(draft, "wire");
  assert.equal(draft.text, `${plain.replace("capacity: 10", "capacity: 8")}`);
});

test("variants set several fields, and the first one is the baseline", async () => {
  const draft = new Draft(plain), name = vary(draft, capacity, 10, { options: ["Now", "Later"] });
  vary(draft, delay, 1, { axis: name });
  const [axis] = axesOf(draft);
  assert.deepEqual([axis.options, axis.vars.length], [["Now", "Later"], 2]);
  assert.deepEqual(draft.value(["study", "baseline"]), { [name]: "Now" });
  addOption(draft, axis, "Never", "Now");
  renameOption(draft, axesOf(draft)[0], "Now", "Today");
  assert.deepEqual(axesOf(draft)[0].options, ["Today", "Later", "Never"]);
  assert.deepEqual(await rows(draft), [{ [name]: "Today" }, { [name]: "Later" }, { [name]: "Never" }]);
  compareWith(draft, name, "Never");
  removeOption(draft, axesOf(draft)[0], "Never");
  assert.deepEqual(draft.value(["study", "baseline"]), { [name]: "Today" });
  removeAxis(draft, name);
  assert.equal(draft.text, plain);
});

test("variants and seeds are combined, and every part with a seed takes the list", async () => {
  const draft = new Draft(plain);
  assert.equal(addSeeds(new Draft(plain), [1, 2]), false, "nothing takes a seed");
  draft.put(["questions", "random"], { type: "placement", demands: "d", failures: "mix", iterations: 10, seed: 1 });
  assert.equal(addSeeds(draft, [1, 2, 3]), true);
  vary(draft, capacity, 10, { options: ["a", "b"] });
  assert.equal((await rows(draft)).length, 6);
  assert.equal(draft.value(["questions", "random", "seed"]), "$seed");
});

test("the metrics bring the settings that NetLab needs, and take them away again", async () => {
  const draft = new Draft(plain);
  vary(draft, capacity, 10, { options: ["a", "b"] });
  const first = (await reportChoices(draft.file)).metrics;
  bindMetric(draft, first.bac, metricChoices(draft, first, "bac").fit[0]);
  setMetrics(draft, ["bac", "delivered"]);
  await rows(draft);
  assert.deepEqual(draft.value(["study", "bw_levels"]), [0.9, 0.95, 0.99, 0.999]);
  draft.put(["questions", "random"], { type: "placement", demands: "d", failures: ["cut", "mix"], iterations: 10, seed: 1 });
  const available = (await reportChoices(draft.file)).metrics;
  const { alternatives } = metricChoices(draft, available, "cost_power");
  bindMetric(draft, available.cost_power, alternatives.find(([name, part]) => name === "random" && part === "mix"));
  setMetrics(draft, ["bac", "delivered", "cost_power"]);
  await rows(draft);
  assert.equal(draft.value(["study", "placement"]), "random");
  assert.equal(draft.value(["study", "failure_study"]), "mix");
  dropUnusedBindings(draft, available, chosenMetrics(draft), []);
  setMetrics(draft, []);
  await rows(draft);
  assert.deepEqual(Object.keys(draft.value(["study"])), ["vars", "baseline"]);
});

test("a recipe says up to which step its variants are the same", async () => {
  const start = plain.replace(/domains:[^]*/, "");
  const draft = new Draft(`${start}recipe:\n  - augment: {links: [{match: {capacity: 10}, factor: 2}]}\n  - add:\n      ${plain.match(/domains:[^]*/)[0].trim().replaceAll("\n", "\n      ")}\n`);
  vary(draft, ["demands", "d", "rate"], 12, { options: ["small", "large"] });
  setMetrics(draft, ["delivered"]);
  assert.equal(draft.value(["study", "shared_through"]), "augment");
  await rows(draft);
  vary(draft, capacity, 10, { axis: axesOf(draft)[0].name });
  assert.equal(draft.value(["study", "shared_through"]), "start");
});

test("a written boundary stays until its step is no longer shared or unique", () => {
  const model = `recipe:
  - ports: {ports_per_card: {}}
  - equipment: {}
  - add: {demands: {flow: {rate: $rate}}}
study:
  vars: {rate: [10, 20]}
  baseline: {rate: 10}
  metrics: [delivered]
`;
  const boundary = ["study", "shared_through"];
  for (const stated of ["ports", "{step: ports}", "start"]) {
    const text = `${model}  shared_through: ${stated} # intended boundary\n`;
    const draft = new Draft(text);
    settle(draft);
    assert.equal(draft.text, text);
  }
  const duplicate = new Draft(model.replace("  - equipment: {}", "  - ports: {}\n  - equipment: {}") + "  shared_through: ports\n");
  settle(duplicate);
  assert.equal(duplicate.value(boundary), "equipment");
  const varied = new Draft(model.replace("ports_per_card: {}", "port_size: $rate") + "  shared_through: ports\n");
  settle(varied);
  assert.equal(varied.value(boundary), "start");
});

test("a boundary without metrics survives recipe edits, even without a baseline", () => {
  const text = `recipe:
  - ports: {ports_per_card: {}}
  - equipment: {}
study:
  shared_through: {step: ports} # chosen by hand
`;
  for (const baseline of ["", "  vars: {rate: [10, 20]}\n  baseline: {rate: 10}\n"]) {
    const draft = new Draft(text + baseline);
    draft.remove(["recipe", 1]);
    const edited = draft.text;
    settle(draft);
    assert.equal(draft.text, edited);
  }
  const invalid = new Draft(text);
  invalid.remove(["recipe", 0]);
  settle(invalid);
  assert.equal(invalid.value(["study", "shared_through"]), "equipment");
});

test("deleting the boundary leaves the same shared prefix with or without metrics", () => {
  const text = `recipe:
  - ports: {ports_per_card: {}}
  - equipment: {}
  - add: {demands: {flow: {rate: $rate}}}
study:
  vars: {rate: [10, 20]}
  baseline: {rate: 10}
  shared_through: equipment
`;
  for (const metrics of ["", "  metrics: [delivered]\n"]) {
    const draft = new Draft(text + metrics);
    draft.remove(["recipe", 1]);
    settle(draft);
    assert.equal(draft.value(["study", "shared_through"]), "ports");
  }
});

test("a report can share a step that reads a value equal in all variants", () => {
  const draft = new Draft(`recipe:
  - ports: {port_size: $size}
  - equipment: {}
  - add: {demands: {flow: {rate: $rate}}}
study:
  vars: {design: {near: {rate: 10, size: 2}, far: {rate: 20, size: 2}}}
  baseline: {design: near}
  metrics: [delivered]
  shared_through: ports   # chosen by hand
`);
  const original = draft.text;
  settle(draft);
  assert.equal(draft.text, original);
});

test("the variant on the screen stays when the comparisons change", () => {
  const rows = (...all) => all.map(coordinates => ({ coordinates })), old = { design: "b" };
  assert.equal(rowLike(rows({ design: "a" }, { design: "b" }), old, 0), 1);
  assert.equal(rowLike(rows({ design: "a", seed: 1 }, { design: "a", seed: 2 }, { design: "b", seed: 1 }), old, 1), 2, "another comparison came");
  assert.equal(rowLike(rows({ design: "a" }, { design: "c" }), old, 1), 1, "the variant has another name");
  assert.equal(rowLike(rows({ shape: "a" }, { shape: "b" }), old, 1), 1, "the comparison has another name");
  assert.equal(rowLike(rows({ seed: 1 }), old, 1), 0, "the comparison is gone");
  assert.equal(rowLike([], old, 1), 0);
});

test("one value for all runs is that of the baseline, also when it is a default of the file", async () => {
  const start = plain.replace("capacity: 10", "capacity: $wire").replace("rate: 12", "rate: $load"), tail = "study: {vars: {load: [12, 14], design: {Large: {wire: 20}, Small: {}}}, metrics: [delivered], baseline: {";
  const listed = new Draft(`${start}vars: {wire: 5}\n${tail}load: 14}}\n`), named = new Draft(`${start}vars: {wire: 5}\n${tail}design: Small}}\n`);
  assert.equal((await rows(listed)).length, 4, "NetLab gives a variant without the variable the default");
  fix(listed, "load");
  fix(named, "wire");
  assert.deepEqual([listed.value(["demands", "d", "rate"]), named.value(capacity)], [14, 5]);
  assert.equal((await rows(listed)).length, 2);
  assert.equal((await rows(named)).length, 2);
});

test("a list of values that a person sees is read again as the same values", () => {
  for (const [values, shown] of [
    [["10", "20"], "'10', '20'"],
    [["007", "x"], "'007', x"],
    [["a,b", "c"], "'a,b', c"],
    [[1, "true", "dc 1", 0.5, false], "1, 'true', dc 1, 0.5, false"],
    [["", " a ", "null"], "'', ' a ', 'null'"],
    [["it's", "'q'", "a: b"], "it's, '''q''', 'a: b'"],
    [["*", "dc%/x"], "*, dc%/x"],
  ]) {
    assert.equal(typed(values), shown);
    assert.deepEqual(listed(shown), values);
  }
  for (const values of [["a\\b, c", "d"], ['"r', '"a, b"', "'s"], ["# z", "[1", "{a", "- b"]]) assert.deepEqual(listed(typed(values)), values);
  assert.deepEqual(listed("'10', 20,new,"), ["10", 20, "new"]);
  assert.deepEqual([listed("5"), listed("5, 5"), listed("")], [null, null, null]);
});

const sample = { type: "placement", demands: "d", failures: "mix", iterations: 3, seed: 1 };
const suggest = async (draft, off = new Set()) => {
  const { metrics, refused } = await reportChoices(draft.file);
  assert.equal(refused, undefined, `${refused}\n${draft.file}`);
  suggestMetrics(draft, metrics, off);
  await rows(draft);
};

test("adding sampled metrics offers a different question without changing the existing choice", async () => {
  const draft = new Draft(plain.replace("demands: d, failures: cut", "demands: d"));
  vary(draft, capacity, 10, { options: ["Now", "Later"] });
  draft.put(["study", "placement"], "lost");
  setMetrics(draft, ["delivered"]);
  draft.put(["questions", "sample"], sample);
  await suggest(draft);
  assert.deepEqual(chosenMetrics(draft), ["delivered"]);
  assert.equal(draft.value(["study", "placement"]), "lost");
  const { metrics } = await reportChoices(draft.file);
  const { fit, alternatives } = metricChoices(draft, metrics, "bac");
  assert.deepEqual(fit, []);
  assert.deepEqual(alternatives, [["sample", "mix"]]);
  bindMetric(draft, metrics.bac, alternatives[0]);
  setMetrics(draft, [...chosenMetrics(draft), "bac"]);
  await rows(draft);
  assert.equal(draft.value(["study", "placement"]), "sample");
});

test("a metric taken off stays off when sampling disappears and comes back", async () => {
  const draft = new Draft(plain), off = new Set(["bac"]);
  vary(draft, capacity, 10, { options: ["Now", "Later"] });
  draft.put(["questions", "sample"], { ...sample, failures: "cut" });
  await suggest(draft);
  assert.deepEqual(chosenMetrics(draft), ["bac", "draw_losses"]);
  setMetrics(draft, ["draw_losses"]);
  draft.clear(["questions", "sample", "iterations"]);
  draft.clear(["questions", "sample", "seed"]);
  await suggest(draft, off);
  draft.put(["questions", "sample", "iterations"], 5);
  draft.put(["questions", "sample", "seed"], 1);
  await suggest(draft, off);
  assert.deepEqual(chosenMetrics(draft), ["draw_losses"]);
  draft.remove(["questions", "sample"]);
  await suggest(draft, off);
  draft.put(["questions", "sample"], { ...sample, failures: "cut" });
  await suggest(draft, off);
  assert.deepEqual(chosenMetrics(draft), ["draw_losses"]);
});

test("defaults use the effective question and failure bindings of every variant", async () => {
  const draft = new Draft(plain);
  const design = vary(draft, capacity, 10, { options: ["Now", "Later"] });
  draft.put(["questions", "sample"], { ...sample, iterations: "$n", failures: "$events" });
  draft.put(["vars", "events"], "mix");
  draft.put(["vars", "n"], 4);
  draft.put(["study", "vars", design, "Later", "n"], 7);
  draft.put(["study", "vars", design, "Later", "events"], "cut");
  await suggest(draft);
  assert.deepEqual(chosenMetrics(draft), ["bac", "draw_losses"]);
  assert.equal(draft.value(["study", "placement"]), "sample");
  assert.equal(draft.pair(["study", "failure_study"]), null, "NetLab infers each row's one failure study");
});

test("a sampled first row alone does not suggest metrics", async () => {
  const draft = new Draft(plain), design = vary(draft, capacity, 10, { options: ["Now", "Later"] });
  draft.put(["questions", "sample"], "$question_input");
  draft.put(["vars", "question_input"], sample);
  draft.put(["study", "vars", design, "Later", "question_input"], { type: "placement", demands: "d", failures: "cut" });
  await suggest(draft);
  assert.deepEqual(chosenMetrics(draft), []);
});
