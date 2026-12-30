// What the page of a study makes of the answer: rounded numbers, and one line for all runs that are left out alike.
import assert from "node:assert/strict";
import test from "node:test";
import { dataTable } from "../../../netlab_ui/static/data-table.js";
import { readFields } from "../../../netlab_ui/static/editing/schema.js";
import { chosenTab } from "../../../netlab_ui/static/frame/tabs.js";
import { asked, distribution, readLimit } from "../../../netlab_ui/static/pages/study/cases.js";
import { curves, stepAt, tickLabels } from "../../../netlab_ui/static/pages/study/curve.js";
import { caseLink, comparison, comparisonExplanation, least, leftOut, networkDifferences, pairedReadings, readingTable } from "../../../netlab_ui/static/pages/study/compare.js";
import { added, limits, noteOf, tightest } from "../../../netlab_ui/static/pages/study/growth.js";
import { described, effectText, medianOf, over, readKey, written } from "../../../netlab_ui/static/pages/study/names.js";
import { parts, tableOf, theirVariant } from "../../../netlab_ui/static/pages/study/page.js";
import { runAbove } from "../../../netlab_ui/static/pages/study/run-of.js";
import { writeAddress } from "../../../netlab_ui/static/frame/address.js";
import { tupleKey } from "../../../netlab_ui/static/identity.js";
import { rowsPanel } from "../../../netlab_ui/static/pages/study/rows.js";
import { often, profile, sources } from "../../../netlab_ui/static/pages/study/loss.js";
import { behind, fileOf, finished, holds, isStudy, planOf } from "../../../netlab_ui/static/pages/study/running.js";
import { createVisit, patient } from "../../../netlab_ui/static/frame/visit.js";
import { timedComparison } from "../../../netlab_ui/static/pages/study/timed.js";
import { up as upOfRun } from "../../../netlab_ui/static/pages/run/page.js";
import { quantityText } from "../../../netlab_ui/static/quantity.js";
import { equipment } from "../../../netlab_ui/static/pages/study/equipment.js";
import { studyWalk } from "../../../netlab_ui/static/pages/case/study-walk.js";
import { caseOf, csvName } from "../../../netlab_ui/static/pages/tables/page.js";

class Node {
  constructor(tag) { Object.assign(this, { tag, attributes: {}, children: [], dataset: {}, style: {} }); }
  setAttribute(name, value) { this.attributes[name] = value; }
  append(...nodes) { this.children.push(...nodes); }
  addEventListener() {}
  matches() { return false; }
  querySelectorAll() { return []; }
  find(tag) { return this.children.flatMap(one => one instanceof Node ? [...one.tag === tag ? [one] : [], ...one.find(tag)] : []); }
  get textContent() { return this.children.map(one => one.textContent ?? String(one)).join(""); }
}
globalThis.document = { createElement: tag => new Node(tag), createElementNS: (_, tag) => new Node(tag) };

const share = { metric: "bac.bw_at_99", share: true, units: [] };
const point = (row, included, reason) => ({ row, coordinates: [], included, value: included ? { approx: 1 } : null, reason });
const metric = (name, points, more = {}) => ({ metric: name, label: name, units: [], variants: [{ variant: { type: "str", value: "a" }, points }], ...more });

test("near medians are rounded, and a difference of shares below 0.05 percentage points is not written", () => {
  assert.equal(medianOf(share, { median: { exact: "7596400001/10000000000", approx: 0.7596400001 }, text: "75.96400001%" }), "76.0%");
  assert.equal(medianOf({ metric: "alpha_star", units: [] }, { median: { approx: 1.53 }, text: "1.53" }), "1.530×");
  // A scale that fits brings its text, so that it never reads as the next one.
  assert.equal(medianOf({ metric: "alpha_star", units: [] }, { median: { exact: "10009/10000", approx: 1.0009, text: "1.0009" } }), "1.0009×");
  assert.equal(medianOf(share, { median: null, text: "none (0 of 5)" }), "none (0 of 5)");
  const effect = (normalization, approx) => ({ normalization, estimate: { approx }, text: "exact" });
  assert.deepEqual([0.0895, -0.0895, 0.0005, 0, 5.283e-10, 0.00049].map(one => effectText(effect("difference", one), true)), ["+9.0 pp", "−9.0 pp", "+0.1 pp", "", "", ""]);
  assert.deepEqual([0.0895, 0.0012].map(one => effectText(effect("difference", one), false)), ["+0.0895", "+0.0012"]);
  assert.equal(effectText(effect("log_ratio", 1.77812), false), "×1.778");
  assert.equal(effectText({ normalization: "ratio", estimate: null, text: "none" }, false), "none");
});

test("a metric takes its share from its name or from the report", () => {
  assert.equal(described(share, {}).share, 0.99);
  assert.equal(described({ metric: "bac.bw_at_99_9" }, {}).share.toFixed(6), "0.999000");
  assert.equal(described({ metric: "cost_power.cost_per_reliable_delivery" }, { reliable_level: 0.95 }).share, 0.95);
  assert.deepEqual(described({ metric: "bac.area" }, {}), { group: "bandwidth", id: "bac_area", first: true, share: undefined });
});

test("a value of a variable comes back from the address with its type", () => {
  for (const [type, value] of [["int", "1"], ["str", "a:b|c/d"], ["float", 1], ["bool", false], ["null", null]]) {
    assert.deepEqual(readKey(written({ type, value })), { type, value });
  }
  for (const address of ["str:a:b|c/d", '["int",1]', '["float","1"]', '["bool","true"]', '["null",0]', '["str","x",1]']) {
    assert.equal(readKey(address), null);
  }
});

test("four variants have columns beside each other at 1280 pixels, and rows on a phone", () => {
  assert.ok(least([1, 2, 3, 4]) <= 1280 - 64);
  assert.ok(least([1, 2]) > 390);
});

test("a step holds up to its share of the cases", () => {
  const steps = [[0.5, 1, 1, 1], [0.9, 0.4, 0.4, 0.4], [1, 0, 0, 0]];
  assert.deepEqual([0, 0.5, 0.51, 0.9, 1].map(one => stepAt(steps, one)[2]), [1, 1, 0.4, 0.4, 0]);
});

test("nearby distribution marks get distinct text", () => {
  const marks = [1.00000001, 1.00000002, 1.00000003];
  assert.deepEqual(tickLabels(marks, (value, digits) => value.toPrecision(digits)), marks.map(String));
});

test("runs that are left out for one reason take one line", () => {
  const rows = ["r1", "r2", "r3"].map(row => ({ row, issues: [] })), answer = metrics => ({ variants: [{ rows }], metrics });
  const lines = metrics => leftOut(answer(metrics)).find("tr").slice(1).map(one => one.children.map(cell => cell.textContent));
  const why = "The question states no limit";
  assert.deepEqual(lines([metric("one", ["r1", "r2", "r3"].map(row => point(row, false, why))), metric("two", [point("r1", true), point("r2", true), point("r3", false, "No answer")])]),
    [["All", why, "One"], ["r3", "No answer", "Two"]]);
  assert.equal(leftOut(answer([metric("one", [point("r1", true)])])), "");
  // A run has the name of its variant and what tells it apart, as in the readings above. Its row is in the tooltip.
  const runs = [{ row: "r1", point: "load normal", issues: [] }, { row: "r2", point: "load high · seed 2", issues: [] }];
  const [, line] = leftOut({ axis: "cut", variants: [{ label: "one", rows: runs }], metrics: [metric("one", [point("r1", true), point("r2", false, why)])] }).find("tr");
  assert.deepEqual([line.children[0].textContent, line.children[0].attributes.title], ["cut one · load high · seed 2", "r2"]);
});

test("a run that a study or a table opened is named by the record, in the words of the page above", async () => {
  const asked = [], row = { variant_label: "one", point: "load high · seed 2", coordinates: { cut: "one", load: "high", seed: 2 } };
  const visit = { request: async (path, body) => { asked.push([path, body]); return { axis: "cut", rows: [row] }; } };
  const find = async name => ({ id: name, kind: name.endsWith("plan.json") ? "plan" : "run" });
  const said = above => runAbove({ above, revision: "rev", question: "q" }, visit, find);
  const fixed = tupleKey([["load", JSON.stringify(["str", "high"])]]);
  assert.equal(await said(writeAddress("study", { record: "a.plan.json", revision: "p", tab: "loss", axis: "cut", axis_values: fixed })), "cut one · load high · seed 2");
  assert.deepEqual(asked[0], ["/screens/table", { plan: "a.plan.json", plan_revision: "p", table: "runs", include_axes: true, limit: 1,
    selection: { question: "q", axis: "cut", coordinate_values: { load: { type: "str", value: "high" } }, records: ["rev"] } }]);
  // A table keeps its own selection. Of that only the coordinates decide the name, and not a filter for one variant.
  await said(writeAddress("tables", { record: "a.run.json", revision: "p", selection: JSON.stringify({ axis: "load", variant_keys: ["1"] }) }));
  const { selection, ...target } = asked[1][1];
  assert.deepEqual([target.record, target.record_revision, target.study_rows], ["a.run.json", "p", true]);
  assert.deepEqual(JSON.parse(JSON.stringify(selection)), { question: "q", axis: "load", records: ["rev"] });
  // Results and a run of its own have no variant.
  assert.deepEqual([await said(undefined), await said("#/results?record=a.run.json")], [null, null]);
  Object.assign(row, { coordinates: {} });
  assert.equal(await said(writeAddress("tables", { record: "a.run.json" })), null);
});

test("a record that cannot be used has a short reason", () => {
  const row = (name, state) => {
    const message = `${name} at length`, reading = state ? { state, message } : null;
    return { row: name, issues: [{ message, reading }] };
  };
  const rows = [
    row("r1", "Different record"), row("r2", "Unreadable record"), row("r3"),
    row("r5", "Record missing"), row("r6"), { row: "r4", issues: [] },
  ];
  assert.deepEqual(leftOut({ variants: [{ rows }], metrics: [] }).find("tr").slice(1).map(one => one.children[1].textContent),
    ["Different record", "Unreadable record", "r3 at length", "Record missing", "r6 at length"]);
});

test("a number says over how many of the planned runs it stands", () => {
  assert.equal(over({ used: 1, planned: 3 }).textContent, " 1 of 3 runs");
  assert.equal(over({ used: 3, planned: 3 }), "");
});

test("a typed limit is exact, and the address keeps it", () => {
  assert.equal(readLimit("100/3", "percent"), "100/300");
  assert.equal(readLimit("1e-14", "percent"), "1/10000000000000000");
  assert.deepEqual(["90", "99,9 %", "0.5"].map(one => readLimit(one, "percent")), ["90/100", "999/1000", "5/1000"]);
  assert.deepEqual(["5", "1.25", "", "-1", "x"].map(one => readLimit(one, "number")), ["5/1", "125/100", null, null, null]);
  const answer = { question: "q", study: null }, limit = JSON.stringify(["le", "5/1", "Gb/s"]);
  assert.deepEqual(asked({}, answer), { selection: { question: "q" } });
  assert.deepEqual(asked({ metric: "loss", limit }, answer).limits, [{ metric: "loss", op: "le", exact: "5/1", unit: "Gb/s" }]);
  assert.deepEqual(asked({ metric: "loss", limit: "none" }, answer).limits, []);
});

test("the kinds of failure have rows for the variants where columns do not fit", () => {
  const share = approx => ({ exact: String(approx), approx, unit: null }), variant = ["a", "b", "c", "d"], variants = variant.map(label => ({ label, variant_key: label, rows: [] }));
  const series = variant.map(one => ({ variant: one, variant_key: one, seed: null, weight_kind: "chance", runs: { used: 1, planned: 1 }, points: [], steps: [], measured_weight: share(1), unmeasured_share: share(0), past: { runs: { used: 1, planned: 1 }, share: { ...share(0.25), ...one === "d" ? { bound: "at_least" } : {} }, unmeasured_weight: share(one === "d" ? 0.5 : 0), unmeasured_share: share(one === "d" ? 0.5 : 0), table_query: one } }));
  const found = { distribution: { metric: "loss", label: "Loss", display: "number", curve: "above", unit: null, limit: null, past: { label: "Cases losing traffic" }, series }, limits: [], metrics: [{ distribution: "loss", label: "Loss" }],
    failure_kinds: [{ variant: "a", variant_key: "a", kinds: ["cut"], label: "cut", weight_kind: "chance", share: share(0.25), table_query: "cut a" }, { variant: "d", variant_key: "d", kinds: ["cut"], label: "cut", weight_kind: "chance", share: { reason: "threshold-undecided", state: "Undecided", message: "The recorded values do not settle the threshold." } }] };
  const drawn = width => distribution(found, variants, { width, move() {}, table: query => `#${query}` });
  assert.deepEqual(drawn(800).find("tr").map(one => one.textContent), ["Failedabcd", "cut25.0%0%0%Undecided", "All25.0%25.0%25.0%at least 25.0%"]);
  assert.deepEqual(drawn(358).find("tr").map(one => one.textContent), ["cut", "a25.0%", "b0%", "c0%", "dUndecided", "All", "a25.0%", "b25.0%", "c25.0%", "dat least 25.0%"]);
  assert.equal(drawn(800).find("a")[0].attributes.href, "#cut a");
});

test("the Distribution axis, Limit, and failure tables use the same lost volume", () => {
  const unit = ["kb/s", "s"], runs = { used: 1, planned: 1 };
  const quantity = (approx, unit = null) => ({ approx, exact: `${approx}/1`, unit });
  const point = approx => ({ value: quantity(approx, unit), lower: quantity(1), upper: quantity(1) });
  const series = { variant_key: "a", seed: null, weight_kind: "chance", runs, points: [point(0), point(4836)],
    unmeasured_share: quantity(0), past: { runs, share: quantity(1), unmeasured_weight: quantity(0), table_query: "all" } };
  const focus = { variant_key: "a", weight_kind: "chance", kinds: ["cut"] };
  const label = "Cases with loss > 3600, all demands", template = "Cases with loss > {amount}, all demands";
  const found = { progress: { running: false }, selection: {},
    distribution: { metric: "loss", label: "Loss", display: "number", curve: "loss_bounds", unit, limit: 0,
      past: { label, label_template: template }, series: [series] },
    limits: [{ input: "3600", ...quantity(3600, unit) }], metrics: [{ distribution: "loss", label: "Loss" }],
    failure_kinds: [{ ...focus, label: "Cut", share: quantity(1) }],
    participants: { focus, label: "Cut", rows: [{ label: "A – B", address: "ab", failed_count: 1,
      shares: { past: quantity(1), alone: quantity(1) }, past_share: quantity(1) }] } };
  const page = distribution(found, [{ label: "a", variant_key: "a", rows: [] }], { width: 800, move() {}, table: value => value });
  const picker = page.find("label").find(one => one.find("input").length);
  const field = picker.find("input")[0].attributes.value, axis = page.find("svg").find(one => one.attributes.class === "curves loss-bounds").find("text").at(-1).textContent;
  assert.equal(axis, "Lost volume (kb)");
  assert.equal(picker.find("span").at(-1).textContent, "kb");
  assert.equal(field, "3600");
  const heading = `Cases with loss > ${field} kb, all demands`;
  assert.equal(page.find("caption")[0].textContent, heading);
  assert.equal(page.find("table")[0].attributes["aria-label"], heading);
  assert.equal(page.find("table")[1].find("th")[1].textContent, heading);
});

test("a kind of failure opens its elements, and says when there are more", () => {
  const share = approx => ({ exact: String(approx), approx, unit: null }), kinds = ["cut"], cell = variant => ({ variant, variant_key: variant, kinds, weight_kind: "chance", label: "cut", share: share(0.5), table_query: "cut" });
  const variants = ["a", "b"].map(label => ({ label, variant_key: label, rows: [] })), series = ["a", "b"].map(variant => ({ variant, variant_key: variant, seed: null, weight_kind: "chance", runs: { used: 0, planned: 3 }, points: [], steps: [], measured_weight: share(0), unmeasured_share: share(1), past: { runs: { used: 3, planned: 3 }, share: share(0.5), unmeasured_weight: share(0), table_query: "all" } }));
  const rows = Array.from({ length: 21 }, (_, i) => ({ label: i ? `A – ${i}` : "A – 1", address: `x${i}`, failed_count: 1, shares: { past: share(0.25), alone: share(0) }, past_share: share(1), table_query: `row ${i}` }));
  const found = { distribution: { metric: "loss", label: "Loss", display: "number", curve: "above", unit: null, limit: null, past: { label: "Cases losing traffic" }, series }, limits: [], metrics: [{ distribution: "loss", label: "Loss" }],
    failure_kinds: ["a", "b"].map(cell), participants: { ...cell("b"), focus: { variant_key: "b", weight_kind: "chance", kinds }, rows } };
  const inside = every => distribution(found, variants, { width: 800, move() {}, table: query => query, every }).find("table").find(one => one.attributes["aria-label"] === "Failed elements").find("tr").slice(1);
  const page = distribution(found, variants, { width: 800, move() {}, table: value => value });
  assert.match(page.find("table")[0].textContent, /3 of 3 runs/);
  assert.doesNotMatch(page.find("table")[0].textContent, /0 of 3 runs/);
  assert.match(page.find("section").at(-1).textContent, /3 of 3 runs/);
  assert.match(page.textContent, /0 of 3 runs/);
  assert.deepEqual([inside(false).length, inside(true).length], [20, 21]);
  assert.deepEqual(inside(false).slice(0, 3).map(one => one.textContent), ["A – 1 x025.0%0%100%", "A – 1 x125.0%0%100%", "A – 225.0%0%100%"]);
  assert.deepEqual(asked({ kind: JSON.stringify(["b", "chance", kinds]) }, { question: "q" }).focus, found.participants.focus);
});

test("two variants with one label keep their own shares and links", () => {
  const share = approx => ({ exact: String(approx), approx, unit: null }), keys = ["20", '"20"'], cell = (variant_key, part) => ({ variant: 20, variant_key, kinds: [], weight_kind: "chance", label: "No failure", share: share(part), table_query: `rows of ${variant_key}` });
  const variants = keys.map(variant_key => ({ label: "20", variant_key, rows: [] })), series = keys.map(variant_key => ({ variant: 20, variant_key, seed: null, weight_kind: "chance", runs: { used: 1, planned: 1 }, points: [], steps: [], measured_weight: share(1), unmeasured_share: share(0), past: { runs: { used: 1, planned: 1 }, share: share(0.5), unmeasured_weight: share(0), table_query: "all" } }));
  const found = { distribution: { metric: "loss", label: "Loss", display: "number", curve: "above", unit: null, limit: null, past: { label: "Cases losing traffic" }, series }, limits: [], metrics: [{ distribution: "loss", label: "Loss" }], failure_kinds: [cell(keys[0], 0.25), cell(keys[1], 0.75)] };
  const links = distribution(found, variants, { width: 800, move() {}, table: query => query }).find("a").slice(0, 2);
  assert.deepEqual(links.map(one => [one.textContent, one.attributes.href]), [["25.0%", "rows of 20"], ["75.0%", 'rows of "20"']]);
});

test("the reading of a curve writes shares as the table above it does", () => {
  const line = (name, at, delivered) => ({ name, at, steps: [[0.9, delivered, delivered, delivered], [0.999, 0.5, 0.5, 0.5]] });
  let move;
  const listen = Node.prototype.addEventListener;
  Node.prototype.addEventListener = (name, act) => { if (name === "pointermove") move = act; };
  const chart = curves([line("a", 0, 0.9561), line("b", 1, 0.9564), line("c", 2, 0.985)], 600), [root, box] = chart.children;
  Node.prototype.addEventListener = listen;
  root.getBoundingClientRect = () => ({ left: 0 });
  box.replaceChildren = (...nodes) => { box.children = nodes; };
  move({ clientX: 0 });
  assert.match(box.textContent, /a 95\.6%b 95\.6%c 98\.5%$/);
});

test("the right edge is the end of the curve, with its last value", () => {
  let move;
  const listen = Node.prototype.addEventListener;
  Node.prototype.addEventListener = (name, act) => { if (name === "pointermove") move = act; };
  // The second step ends less than any tolerance before the edge, and the table has the third.
  const steps = [[0.9, 1, 1, 1], [0.9989999999999999, 0.8, 0.8, 0.8], [0.999, 0.1, 0.1, 0.1]];
  const chart = curves([{ name: "a", at: 0, steps, chosen: true }], 600), [root, box] = chart.children;
  Node.prototype.addEventListener = listen;
  const [path] = chart.find("path").filter(one => one.attributes.class === "curve");
  const drawn = path.attributes.d.slice(1).split("L").map(point => point.split(" ").map(Number));
  assert.equal(drawn.at(-1)[0], 588);
  assert.equal(drawn.at(-1)[1], Math.max(...drawn.map(([, y]) => y)), "the last value is the lowest");
  root.getBoundingClientRect = () => ({ left: 0 });
  box.replaceChildren = (...nodes) => { box.children = nodes; };
  move({ clientX: 600 });
  assert.match(box.textContent, /99\.9%.*a 10\.0%$/);
});

test("a curve of one step is a level line over the whole width", () => {
  for (const value of [0, 0.4, 1]) for (const end of [0.999, 0.9999]) {
    const steps = [[end, value, value, value]], line = { name: "a", at: 0, steps, chosen: true };
    const chart = curves([line, { ...line, at: 1, chosen: false, other: true }], 600, { thin: [line] });
    for (const node of [...chart.find("path"), ...chart.find("line"), ...chart.find("text")])
      for (const [name, said] of Object.entries(node.attributes)) assert.doesNotMatch(String(said), /NaN|Infinity/, name);
    const [path] = chart.find("path").filter(one => one.attributes.class === "curve");
    const points = path.attributes.d.slice(1).split("L").map(point => point.split(" ").map(Number));
    assert.deepEqual([points[0][0], points.at(-1)[0]], [48, 588]);
    assert.equal(points[0][1], points.at(-1)[1]);
  }
});

test("the chosen variant of the other run is found by its type and value", () => {
  const variants = [["int", "50"], ["float", 50], ["str", "50"], ["bool", true]].map(([type, value]) => ({ variant: { type, value } }));
  for (const one of variants) assert.equal(theirVariant({ variants, selected_variant: one.variant }, {}), one);
  // Python writes the float as 50.0, and an address of the page as 50.
  for (const other_variant of ['["float",50.0]', '["float",50]']) assert.equal(theirVariant({ variants, selected_variant: null }, { other_variant }), variants[1]);
  for (const state of [{}, { other_variant: "" }, { other_variant: null }]) assert.ok(!theirVariant({ variants, selected_variant: null }, state));
});

test("a curve beside several variants has the color of none", () => {
  const steps = [[0.9, 1, 1, 1], [0.999, 0.5, 0.5, 0.5]];
  const other = shared => curves([{ name: "a", at: 0, steps }, { name: "b", at: 1, steps, other: true, shared }], 600)
    .find("path").find(one => one.attributes.class.startsWith("curve other")).attributes;
  assert.deepEqual([other(true).class, other(true).stroke], ["curve other shared", undefined]);
  assert.deepEqual([other(false).class, other(false).stroke], ["curve other", "var(--variant-2)"]);
});

test("the curves of single seeds are thin, and one seed is only the curve of its variant", () => {
  const share = approx => ({ exact: String(approx), approx, unit: null }), steps = [[0.5, 0.25], [0.999, 0.5]];
  const one = seed => ({ variant: "a", variant_key: "a", seed, weight_kind: "chance", runs: { used: 1, planned: 1 }, points: [], steps, measured_weight: share(1), unmeasured_share: share(0), past: { runs: { used: 1, planned: 1 }, share: share(0.5), unmeasured_weight: share(0), table_query: "all" } });
  const found = seeds => ({ distribution: { metric: "loss", label: "Loss", display: "number", curve: "above", unit: null, limit: null, past: { label: "Cases losing traffic" }, series: [one(null), ...seeds.map(one)] }, limits: [], metrics: [{ distribution: "loss", label: "Loss" }], failure_kinds: [] });
  const thin = seeds => distribution(found(seeds), [{ label: "a", variant_key: "a", rows: [] }], { width: 800, move() {}, table: query => query }).find("path").filter(path => path.attributes.class === "curve thin").length;
  assert.deepEqual([thin([1, 2, 3]), thin([1])], [3, 0]);
});

test("growth names the way of the traffic and the scale that does not fit, and opens the largest one", () => {
  const ratio = (exact, approx) => ({ exact, approx, unit: null, text: String(approx) }), rate = (exact, approx) => ({ exact, approx, unit: "Gb/s" }), ref = { record_revision: "r", question: "growth", study_index: 0, case_index: 0 };
  const row = direction => ({ variant_key: "a", coordinates: {}, question: "growth", status: "established", text: [""], scale: ratio("127/100", 1.27), next_scale: ratio("32/25", 1.28), ref,
    boundary: { direction, limit: ratio("127/100", 1.27), capacity: rate("160/1", 160), needed_next: rate("160001/1000", 160.001), corridors: [{ ends: ["Denver", "Chicago"], load: rate("1/1", 1), capacity: rate("160/1", 160) }] } });
  const drawn = (one, link = found => `case of ${found.question}`) => limits({ axis: "design", variants: [{ label: "a", variant_key: "a" }], bottleneck: { boundaries: [{ name: "Denver", rows: [one] }], unnamed: [] } }, link);
  assert.ok(drawn(row("out")).textContent.includes("Denver → Chicago") && drawn(row("in")).textContent.includes("Chicago → Denver"));
  assert.ok(drawn(row("in")).textContent.includes("160.001 Gb/s at 1.28×"));
  assert.equal(drawn(row("in")).find("td")[0].textContent, "growth");
  assert.deepEqual(drawn(row("in")).find("a").map(one => one.attributes.href), ["case of growth"]);
  assert.ok(!drawn({ ...row("in"), scale: null }).find("a").length && !drawn(row("in"), () => null).find("a").length);
});

test("shares of draws say that they take the seeds together, and the other numbers that they are medians", () => {
  const rows = [{ label: "a", draws: 80, runs: { used: 2, planned: 2 }, limits: {}, classes: [{ priority: null, cells: { losing: { text: "51.0%" }, volume: { text: "21.1%" } } }] }].map(row => ({ ...row, classes: row.classes.map(one => ({ ...one, cells: Object.fromEntries(Object.entries(one.cells).map(([key, cell]) => [key, { ...cell, note: null, runs: { used: 2, planned: 2 } }])) })) }));
  const columns = [{ key: "losing", label: "Draws losing traffic", over: "together" }, { key: "volume", label: "Volume lost", over: "median" }];
  const heads = point_count => often({ point_count, point_label: "seeds", draw_losses: { priorities: [null], columns, notes: [], limits: [], rows } }).find("th").slice(1, 3).map(one => one.textContent);
  assert.deepEqual(heads(2), ["Draws losing traffic seeds together", "Volume lost median of seeds"]);
  assert.deepEqual(heads(1), ["Draws losing traffic", "Volume lost"]);
});

test("the link to the tables keeps the question and the seed", () => {
  assert.deepEqual(tableOf({}), {});
  assert.deepEqual(JSON.parse(tableOf({ question: "q", failures: "f", seed: "9007199254740993" }).selection), { question: "q", study: "f", seed_keys: ["9007199254740993"] });
});

test("the name of a saved table says that runs are missing", () => {
  assert.deepEqual([{ used: 6, planned: 6 }, { used: 1, planned: 6 }].map(runs => csvName("cases.csv", runs)), ["cases.csv", "cases-1-of-6-runs.csv"]);
});

test("a failure followed in time has its place in the list of the study, as a case has", async () => {
  const row = (run_index, more) => ({ case_ref: { record_revision: "r", question: "outage", study_index: 0, run_index }, variant_label: "50", ...more });
  const table = { runs: { used: 3, planned: 3 }, point_label: "seeds", offset: 0, total: 3, next: null, previous: null, case_records: { r: "1.run.json" }, rows: [row(3), row(12, { point: "seed 7" }), row(9)] };
  const above = "#/study?record=plan.json&revision=p&snapshot=s&tab=cases";
  const state = { record: "1.run.json", revision: "r", question: "outage", run: "12", above, case_walk: JSON.stringify(["outage", "one-line", "50", 1]) };
  const from = { href: (page, values) => `#/${page}?cursor=${values.cursor ?? ""}`, find: async () => ({ kind: "plan", id: 1 }) };
  const walk = more => studyWalk({ ...state, ...more }, { request: async () => table }, from);
  const { rank, failures, previous, next, variant } = await walk();
  assert.deepEqual([rank, failures, variant], [1, 3, "50 · seed 7"]);
  // One axis is named beside its value, as in the tables of the study. A label of several axes has their names.
  table.axis = "trunk";
  assert.equal((await walk()).variant, "trunk 50 · seed 7");
  table.axis = null;
  // What the row says of the case goes with it: its name, and how often the variant has it.
  const number = approx => ({ exact: `${approx}/1`, approx }), none = { exact: null, approx: null };
  Object.assign(table.rows[1], { name: "A – B + C – D", runs: 3, runs_planned: 3, failure_kinds: ["cable", "line"], occurrences: number(2), total_occurrences: number(900), chance: none });
  assert.deepEqual([(await walk()).name, (await walk()).often], ["A – B + C – D", { times: 2, total: 900, runs: 3, together: "all seeds", kinds: ["cable", "line"], kindCount: 2 }]);
  // The runs of the variant can differ in more than the seed. The case names its own.
  Object.assign(table.rows[1], { point: "load high · seed 7" });
  table.point_label = "points";
  assert.deepEqual([(await walk()).variant, (await walk()).often.together], ["50 · load high · seed 7", "all points"]);
  delete table.rows[1].point;
  table.point_label = "seeds";
  // Not every seed counts while a run of the variant is missing, or if the list was limited to one.
  table.rows[1].runs = 2;
  assert.equal((await walk()).often.together, "2 of 3 runs");
  Object.assign(table.rows[1], { runs: 1, runs_planned: 1 });
  const { runs, together } = (await walk({ above: `${above}&seed=11` })).often;
  assert.deepEqual([runs, together], [1, ""]);
  Object.assign(table.rows[1], { occurrences: none, total_occurrences: none, chance: number(0.25) });
  assert.deepEqual((await walk()).often, { share: 0.25, runs: 1, together: "", kinds: ["cable", "line"], kindCount: 2 });
  assert.deepEqual([previous, next].map(({ page, state: one }) => [page, one.run, one.case, JSON.parse(one.case_walk)[3]]), [["case", 3, undefined, 0], ["case", 9, undefined, 2]]);
  assert.equal(await walk({ run: undefined, case: "12" }), null);
  // A neighbour with several events has the page of a run, and that leads back to the same list.
  table.rows[2].several_events = true;
  const { next: long } = await walk();
  assert.deepEqual([long.page, long.state.run, long.state.case_walk, long.state.above], ["run", 9, undefined, "#/study?cursor="]);
  assert.deepEqual(upOfRun(long.state), { page: "study", state: { cursor: "" } });
});

test("a copied address waits for the list of its study while the server reads the records", async () => {
  const table = { offset: 0, total: 1, next: null, previous: null, case_records: {}, rows: [{ case_ref: { record_revision: "r", question: "q", study_index: 0, case_index: 4 }, variant_label: "a" }] };
  const state = { record: "1.run.json", revision: "r", question: "q", case: "4", above: "#/study?record=plan.json&revision=p&snapshot=s&tab=cases", case_walk: JSON.stringify(["q", null, null, 0]) };
  const asked = [];
  const visit = createVisit(patient(async (path, body) => {
    asked.push(body);
    if (asked.length < 3) throw Object.assign(new Error("The published records are still being read."), { code: "record-reading" });
    return table;
  }, { pause: 0 }));
  const walk = await studyWalk(state, visit, { href: () => "", find: async () => ({ kind: "plan", id: 1 }) });
  assert.deepEqual([walk.rank, walk.failures, walk.variant, asked.length], [0, 1, "a", 3]);
  assert.deepEqual(asked[2], asked[0]);
  assert.deepEqual([asked[2].snapshot, asked[2].plan_revision], ["s", "p"]);
});

test("the optics of each kind of link have their own row and price", () => {
  const value = approx => ({ exact: `${approx}/1`, approx }), part = (kind, link_kind, name, price) => ({ kind, link_kind, name, count: value(1), value: value(price) });
  const inventory = [part("optics", "metro", "wide", 11), part("optics", null, "optic", 6), part("optics", "fabric", "wide", 5), part("platforms", null, "box", 7), part("platforms", null, "small", 1)];
  const capex = { status: "ready", variants: [{ variant: "a", variant_key: "a", runs: { used: 1, planned: 1 }, bounds: [{ row: "r" }] }], runs: [{ row: "r", total: value(30), inventory }] };
  const page = equipment({ cost: { capex, power: { status: "unavailable" } }, progress: {}, variants: [{ variant_key: "a", label: "a", rows: [{ row: "r", record: "r.run.json", point: "seed 13" }] }] }, { choose() {} });
  assert.equal(page.find("td").at(-1).find("span")[0].dataset.tip, "");
  assert.equal(page.find("thead")[0].find("th")[1].textContent, "aseed 13");
  assert.equal(page.find("thead")[0].find("small")[0].dataset.tip, "");
  const rows = [{ row: "r", record: "r.run.json", point: "load high" }];
  const two = equipment({ cost: { capex, power: { status: "unavailable" } }, progress: {}, axis: "cut", variants: [{ variant_key: "a", label: "a", rows }] }, { choose() {} });
  assert.equal(two.find("thead")[0].find("th")[1].textContent, "cut aload high");
  const lines = page.find("tr").slice(1).map(row => [row.find("th")[0].textContent, row.find("td")[0].textContent]);
  assert.deepEqual(lines, [["box", "7"], ["small", "1"], ["Optics, optic", "6"], ["Optics, fabric links: wide", "5"], ["Optics, metro links: wide", "11"], ["Total", "30"]]);
});

test("a row of a table opens the case that the page of a case can show", () => {
  const case_ref = { case_index: 3 }, lost = { reason: "placement-unavailable" }, scale = { exact: "2/1", approx: 2 };
  assert.deepEqual(caseOf({ case_ref, lost: { exact: "0/1" }, scale: lost }), { case: 3 });
  assert.deepEqual(caseOf({ case_ref, lost, scale, healthy: true }), {});
  assert.deepEqual(caseOf({ case_ref, lost, scale, healthy: false }), { case: 3 });
  assert.deepEqual(caseOf({ case_ref, lost, scale: { reason: "scale-no-demand" } }), { case: 3 });
  assert.deepEqual(caseOf({ case_ref, lost, scale: { reason: "no-feasible-scale" }, healthy: true }), {});
  for (const row of [{ case_ref, lost, scale: lost }, { lost }]) assert.equal(caseOf(row), null);
});

test("a value of every type comes back from the address", () => {
  for (const one of [{ type: "bool", value: true }, { type: "bool", value: false }, { type: "null", value: null }, { type: "str", value: "a:b|c/d" }]) assert.deepEqual(readKey(written(one)), one);
});

test("cases without a failure say that nothing failed, not that they keep the limit", () => {
  const share = approx => ({ exact: String(approx), approx, unit: null }), cell = { variant: "a", variant_key: "a", kinds: [], weight_kind: "chance", label: "No failure", share: share(0.75), table_query: "none" };
  const series = [{ variant: "a", variant_key: "a", seed: null, weight_kind: "chance", runs: { used: 1, planned: 1 }, points: [], steps: [], measured_weight: share(1), unmeasured_share: share(0), past: { runs: { used: 1, planned: 1 }, share: share(0.75), unmeasured_weight: share(0), table_query: "all" } }];
  const found = { distribution: { metric: "loss", label: "Loss", display: "number", curve: "above", unit: null, limit: null, past: { label: "Cases losing traffic" }, series }, limits: [], metrics: [{ distribution: "loss", label: "Loss" }], failure_kinds: [cell], participants: { label: "No failure", focus: { variant_key: "a", weight_kind: "chance", kinds: [] }, rows: [] } };
  const shown = distribution(found, [{ label: "a", variant_key: "a", rows: [] }], { width: 800, move() {}, table: query => query });
  const state = shown.find("p").at(-1).find("span")[0];
  assert.equal(state.textContent, "No failure");
  assert.equal(state.dataset.tip, "");
});

test("the reasons for no difference live in the comparison tooltip", () => {
  const other = { reading_comparison: { state: "Readings not compared", message: "Different units" }, metrics: [metric("loss", [])].map(one => ({
    ...one, variants: [{ reason: "Different units" }, { reason: "Unselected", shown: false }],
  })) };
  const [status] = networkDifferences(other, "First", "Second");
  assert.equal(status.textContent, "Readings not compared");
  const [combined] = networkDifferences({ ...other, network_comparison: { pairs: 2, missing: 2 } }, "First", "Second");
  assert.equal(combined.textContent, "Not compared · 2 of 2 pairs · Readings not compared");
  assert.match(status.attributes["data-comparison"], /Different units/);
  assert.match(comparisonExplanation(other), /Different units/);
  assert.doesNotMatch(comparisonExplanation(other), /Unselected/);
  assert.deepEqual(networkDifferences(null), []);
});

test("different row changes name the added links and count a single hidden field", () => {
  const changed = field => ({ kind: "links", status: "changed", field, count: 1 });
  const row = (name, fields) => ({ own: [name], other: [name], network: { total: fields.length, fields }, selection: [] });
  const [status] = networkDifferences({
    network_comparison: { pairs: 2 },
    network_differences: [
      row("east", [changed("rate"), { kind: "links", status: "added", count: 1 }]),
      row("west", [changed("capacity"), changed("cost")]),
    ],
  }, "First", "Second");
  assert.equal(status.textContent, "rate · 1 link added · capacity · +1 field · 2 of 2 pairs");
});

test("a named tab stays selected while its records are being read", () => {
  const none = { sources: [], draw_losses: null, bottleneck: null, extra_capacity: null, cost: null, questions: [] };
  assert.deepEqual(parts(none).map(one => one.id), ["overview"]);
  assert.deepEqual(parts({ ...none, draw_losses: {}, bottleneck: {}, cost: {} }).map(one => one.id), ["overview", "equipment", "growth", "loss"]);
  for (const tab of ["growth", "loss", "cases", "demands"]) {
    const loading = parts({ ...none, progress: { running: true } }, tab);
    assert.deepEqual(loading.map(one => one.id), ["overview", tab]);
    assert.equal(chosenTab(loading, { tab }), tab);
    assert.equal(loading[1].reading, true);
    const finished = parts({ ...none, progress: { running: false } }, tab);
    assert.equal(chosenTab(finished, { tab }), "overview");
  }
  assert.equal(parts({ ...none, bottleneck: {}, progress: { running: true } }, "growth")[1].reading, undefined);
});

test("a study leads to its first record until its plan stands for the records", () => {
  const job = { location: "/project/results-1", rows: [{ name: "a", coordinates: { design: "a" } }, { name: "b", coordinates: { design: "b" } }] };
  const run = name => ({ name, kind: "run" }), plan = { name: "results-1/plan.json", kind: "plan" }, other = { name: "results-2/plan.json", kind: "plan" };
  assert.equal(fileOf(job, [run("a.run.json"), other]), undefined);
  assert.equal(fileOf(job, [other, run("results-1/a.run.json")]).name, "results-1/a.run.json");
  assert.deepEqual([holds(job, "results-1/a.run.json"), holds(job, "results-2/a.run.json"), holds(null, "a.run.json")], [true, false, false]);
  assert.deepEqual([isStudy({ rows: [{ name: "model" }] }), isStudy({ rows: job.rows.slice(1) })], [false, true]);
  assert.equal(planOf("results-1/a.run.json", [run("results-1/a.run.json"), other]), null);
  assert.equal(planOf("results-1/a.run.json", [other, plan]), "results-1/plan.json");
  assert.equal(planOf("results-1/plan.json", [other, plan]), null);
});

test("a run counts as finished with its record, before the server has read it", () => {
  assert.deepEqual(finished({ rows: [{ record: { path: "a/1.run.json" } }, { record: null }, {}] }), [1, 3]);
});

test("a run that was refused is finished, while the study runs and after it", () => {
  const record = { path: "a/1.run.json" }, answer = { progress: { ready: 3, total: 3, running: false }, run_status: { completed: 2, refused: 1, missing: 0 } };
  assert.deepEqual(finished({ rows: [{ record }, { record }, { record }] }), [3, 3]);
  assert.deepEqual(finished(null, answer), [3, 3]);
  assert.deepEqual(finished(null, { progress: { total: 3 }, run_status: { completed: 1, timeout: 1, missing: 1 } }), [2, 3]);
});

test("the plan of a study does not take back the runs that the page shows", () => {
  const at = (ready, running) => ({ progress: { ready, total: 2, running } });
  assert.equal(behind(at(1, true), at(0, true)), true);
  assert.equal(behind(at(1, true), at(1, true)), false);
  assert.equal(behind(at(1, true), at(0, false)), false, "a finished answer stands, whatever it lost");
  assert.equal(behind(null, at(0, true)), false);
});

test("a column is as high as the loss of its own traffic and says how it counts in the mean", () => {
  const share = approx => ({ approx, exact: String(approx) }), rate = approx => ({ approx, exact: `${approx}/1`, unit: "Gb/s" });
  const bar = (height, offered, traffic_ratio) => ({ kinds: ["cable"], width: share(0.5), height: share(height), path: share(0), offered: rate(offered), traffic_ratio: share(traffic_ratio) });
  const variant = { variant: "100", label: "100" };
  const shown = bars => profile({ sources: [{ variant: "100", runs: { used: 2, planned: 2 }, profile: { unanswered: share(0), total: share(0.5), bars } }] }, variant, 900);
  const mixed = shown([bar(0.542, 800, 4 / 3), bar(0.25, 400, 2 / 3)]);
  const barLabels = mixed.find("g").filter(one => Object.hasOwn(one.dataset, "tip")).map(one => one.attributes["aria-label"]);
  assert.deepEqual(barLabels, [0.542, 0.25].map(height => `cable · ${quantityText(share(0.5), "percent")} of cases · Loss ${quantityText(share(height), "percent")}`));
  const inline = shown([{ ...bar(0.542, 800, 4 / 3), kinds: ["some/modes/[1]/failures/[0]"], failure_label: "1 link" }]);
  const label = inline.find("g").find(one => Object.hasOwn(one.dataset, "tip")).attributes["aria-label"];
  assert.match(label, /^1 link ·/);
  assert.doesNotMatch(label, /some\/modes/);
  // The scale has round numbers and nothing above the whole traffic.
  assert.deepEqual(mixed.find("text").map(one => one.textContent).slice(0, 4), ["0%", "20%", "40%", "60%"]);
  // What the total is of, and the limit of the question, whose draws may not be there.
  const note = facts => profile({ sources: [{ variant: "100", runs: { used: 1, planned: 1 }, profile: { unanswered: share(0), answered: share(1), total: share(1 / 3), limit: null, bars: [bar(1 / 3, 3, 1)], ...facts } }] }, variant, 900);
  const classed = (shown, tag, name) => shown.find(tag).filter(one => one.attributes.class === name);
  const third = quantityText(share(1 / 3), "percent"), half = quantityText(share(0.5), "percent");
  assert.equal(classed(note({}), "p", "note")[0].textContent, `${third} lost · 1 run`);
  assert.equal(classed(profile({ sources: [{ variant: "100", runs: { used: 3, planned: 3 },
    profile: { unanswered: share(0), answered: share(1), total: share(1 / 3), bars: [bar(1 / 3, 3, 1)] } }] },
  variant, 900), "p", "note")[0].textContent, `${third} lost · all 3 runs together`);
  assert.equal(classed(note({ unanswered: share(0.5), answered: share(0.5) }), "p", "note")[0].textContent, `${third} lost · Answered ${half}`);
  assert.equal(classed(note({}), "line", "limit").length, 0);
  assert.equal(classed(note({ limit: { value: share(0.3), text: "max_loss_ratio 30%" } }), "line", "limit").length, 1);
});

test("a limit that only some draws have says how many", () => {
  const cell = (approx, draws) => ({ text: "", note: null, value: { draws, approx }, runs: { used: draws / 40, planned: 2 } }), rows = [{ label: "a", draws: 80, runs: { used: 2, planned: 2 }, limits: { one: cell(0.55, 40), two: cell(0.1, 80) }, classes: [{ priority: null, cells: { losing: cell(0.71, 80) } }] }];
  const limits = [{ key: "one", text: "max_loss_ratio 10%" }, { key: "two", text: "max_loss_ratio 90%" }];
  const shown = often({ draw_losses: { priorities: [null], columns: [{ key: "losing", label: "Draws losing traffic" }], notes: [], limits, rows } });
  assert.deepEqual(shown.find("tbody")[0].find("td").map(one => one.textContent), ["71.0%", "55.0% 40 of 80 draws", "10.0%"]);
});

test("Growth marks a boundary that only appears to hold the network", () => {
  const variants = [{ variant_key: "old", label: "Original" }, { variant_key: "new", label: "Added capacity" }];
  const nearest = { variant_key: "old", coordinates: {}, status: "unestablished", text: ["nearest boundary only"] };
  const established = { variant_key: "new", coordinates: {}, status: "established", text: ["established"] };
  const rate = approx => ({ approx, exact: `${approx}/1`, unit: "Gb/s" }), boundary = { capacity: rate(10), needed_next: rate(11), corridors: [] };
  const bottleneck = { boundaries: [{ name: "Link A–B", rows: [{ ...nearest, boundary }, { ...established, boundary }] }], unnamed: [] };
  const rows = limits({ bottleneck, variants }, () => null).find("tbody")[0].find("tr");
  assert.deepEqual(rows[0].find("p").map(one => [one.attributes.class, one.textContent]), [["unknown", "Nearest boundary found"]]);
  assert.deepEqual(rows[1].find("p"), []);
});

test("Growth names the added-capacity variant against its baseline", () => {
  const variants = [{ variant_key: "new", label: "Added capacity" }, { variant_key: "old", label: "Original" }];
  const extra_capacity = { before_key: "old", after_key: "new", fields: [] };
  assert.equal(added({ extra_capacity, variants }, "").find("h2")[0].textContent, "Added capacity against Original");
});

test("a reason that names a field of the file also names it as Model does", () => {
  const [{ label }] = readFields([{ path: "units.resolution", label: "Resolution", types: ["any"] }]).fieldsOf("units");
  assert.equal(noteOf("one stated units.resolution in both rows gives a price"), `one stated units.resolution (${label} in Units) in both rows gives a price`);
  assert.equal(noteOf("median of 2 of 5 pairs"), "median of 2 of 5 pairs");
});

test("the selected run's boundary adds one row for the whole corridor", () => {
  const rate = value => ({ approx: value, exact: String(value), unit: "Gb/s" });
  const row = { row: "many", coordinates: {}, scale: rate(1), status: "established", text: ["established"] };
  const links = ["a-b1", "a-b2"].map(address => ({
    wire: [address], from: "b", to: "a", capacity: rate(6), load: rate(2),
  }));
  const boundary = { direction: "in", limit: rate(1), capacity: rate(12), load: rate(4), corridor_count: 1,
    corridors: [{ ends: ["east", "west"], refs: [{ kind: "physical", id: 1 }, { kind: "physical", id: 2 }],
      capacity: rate(12), load: rate(4), links }] };
  const network = { places: [{ id: 1, label: "East" }, { id: 2, label: "West" }] };
  const [lines] = tightest([row], row, boundary, network, () => {}, () => null).find("tbody");
  assert.deepEqual(lines.find("tr").map(line => [line.find("th")[0].textContent, ...line.find("td").map(cell => cell.textContent)]),
    [["West – East", "12", "4"], ["Total", "12", "4"]]);
});

test("descriptive readings use the variant and a typed seed and keep the case in the tooltip", () => {
  const readings = [{ basis: "worst", case: 3, complete: true, values: { lost: { exact: "0", approx: 0 } } }];
  const [variant] = readingTable([{ label: "thin", rows: [
    { row: "thin-3", point: "seed 12", readings },
    { row: "another-row", readings },
  ] }]);
  assert.match(variant.textContent, /thinseed 12Worst/);
  assert.doesNotMatch(variant.textContent, /thin-3|another-row|case 3/i);
  assert.deepEqual(variant.find("p").map(line => line.find("span")[0].dataset), [{ tip: "" }, { tip: "" }]);
});

test("a number of one run names each coordinate in which the runs of its variant differ", () => {
  const rate = value => ({ exact: `${value}/1`, approx: value, unit: "Gb/s" });
  const readings = offered => [{ basis: "worst", complete: true, values: { offered: rate(offered) } }];
  const label = "one", heads = rows => readingTable([{ label, rows }], "", null, "cut")[0].find("h4").map(one => one.textContent);
  assert.deepEqual(heads([{ row: "a", point: "load normal", readings: readings(9) }, { row: "b", point: "load high", readings: readings(14) }]), ["load normal", "load high"]);
  assert.deepEqual(heads([{ row: "a", point: "load high · width 20 · seed 1", readings: [] }]), ["load high · width 20 · seed 1"]);
  // One run needs no name beside its variant.
  assert.deepEqual(heads([{ row: "a", readings: readings(9) }]), []);

  const own = { values: { offered: rate(14) } };
  const pair = pairedReadings([{ variant: label, point: "load high", own, other: own, keys: ["offered"] }], "First", "Other", "cut");
  assert.equal(pair.find("caption")[0].textContent, "cut one · load high");

  const run = { row: "b", revision: "rev", record: "b.run.json", point: "load high" };
  const variant = { variant_key: "1", variant: { type: "str", value: label }, label, rows: [run] };
  const worst = { label: "a – b", share: rate(1), alone: rate(1), cases: rate(1), worst: { value: { exact: "2/7", approx: 2 / 7 }, ref: { record_revision: "rev" } } };
  const loss = sources({ sources: [{ variant: variant.variant, runs: { used: 2, planned: 2 }, lost_share: rate(1), lost: rate(1), offered: rate(1), rows: [worst], count: 1 }] }, variant, () => "#/case", () => {});
  assert.equal(loss.find("tbody")[0].find("td").at(-1).textContent, "28.6% load high");

  const known = { value: { exact: "4/1", approx: 4, unit: "Gb" }, bound: "exact", known: 1, failure_total: 1, positive: 1, reasons: {}, gaps: [], complete: true, case_ref: { run_index: 0, record_revision: "rev" } };
  const none = { ...known, value: { exact: "0/1", approx: 0 }, case_ref: undefined };
  const timed = { variant_key: "1", metrics: { loss_after: none, loss_during: none, loss_simulated: none, loss: known, convergence: none }, stopped: [], series: { loss_after: [], loss_during: [] }, runs: null };
  const [table] = timedComparison([timed], [variant], variant, () => {}, "cut", 900, () => "#/case", false);
  const volume = table.find("tr").find(one => one.textContent.startsWith("Lost volume"));
  assert.match(volume.textContent, /4 Gbload high/);
  assert.match(volume.find("a")[0].attributes.title, /cut one · load high · b\.run\.json/);
});

test("the lists of a study name the run of a largest loss and of each case", () => {
  const amount = approx => ({ exact: `${approx}/1`, approx, unit: "Gb/s" }), ref = { record_revision: "r", case_index: 1 };
  const cells = (found, state, more = {}) => rowsPanel({ sort: [], total: found.rows.length, offset: 0, runs: { used: 2, planned: 2 }, axis: "cut", ...found }, state,
    { open: () => "#/case", href: () => "#", move() {}, find() {}, save: null, ...more })
    .flatMap(one => one instanceof Node ? one.find("tbody") : []).flatMap(one => one.find("tr")).map(row => [...row.find("th"), ...row.find("td")].map(one => one.textContent));
  const text = key => ({ key, label: key }), measure = key => ({ key, label: key, kind: "metric" });
  const share = { exact: "2/7", approx: 2 / 7 };
  const cases = { table: "case_summary", columns: [text("name"), measure("occurrences"), { ...measure("loss_share"), display: "percent" }],
    rows: [{ name: "a – b", kind: "one", case_ref: ref, seed: 1, runs: 4, runs_planned: 4, point: "load high · seed 1", occurrences: amount(4), total_occurrences: amount(20), loss_share: share }] };
  assert.deepEqual(cells({ ...cases, point_label: "points" }, { tab: "cases" }), [["a – b", "4 of 20 draws · all points", "28.6%load high · seed 1"]]);
  assert.deepEqual(cells({ ...cases, point_label: "points" }, { tab: "cases", seed: "1" })[0][1], "4 of 20 draws · Seed 1 · all points");
  assert.deepEqual(cells({ ...cases, point_label: "seeds" }, { tab: "cases" })[0][1], "4 of 20 draws · all seeds");
  // Only the runs that answered count. What is missing from another variant changes nothing here.
  const answered = (runs, runs_planned, state) => cells({ ...cases, runs: { used: 7, planned: 8 }, point_label: "points", rows: [{ ...cases.rows[0], runs, runs_planned }] }, { tab: "cases", ...state })[0][1];
  assert.deepEqual([answered(3, 4), answered(4, 4), answered(1, 4), answered(1, 1)], ["3 of 4 runs", "all points", "1 of 4 runs", null].map(scope => ["4 of 20 draws", scope].filter(Boolean).join(" · ")));
  assert.equal(answered(1, 2, { seed: "1" }), "4 of 20 draws · Seed 1 · 1 of 2 runs");
  const timed = { table: "case_summary", columns: [text("name"), text("row"), { ...measure("loss_share"), display: "percent" }], rows: [{ name: "a – b", kind: "one", case_ref: ref, row: "axes-3", point: "load high", loss_share: share }] };
  assert.deepEqual(cells({ ...timed, point_label: "points" }, { tab: "cases" }, { timed: true }), [["a – b", "axes-3load high", "28.6%"]]);
  const demands = { table: "demand_summary", columns: [text("demand"), measure("most")], rows: [{ demand: "d", point: "load high", most: amount(4), most_case_ref: ref, most_case: { affected: ["ab"], kind: "one", seed: 1, offered: amount(14) } }] };
  assert.deepEqual(cells(demands, { tab: "demands" }), [["d", "4 Gb/sload high"]]);
  // The cases of one demand stand for one run each.
  const single = points => ({ table: "demands", columns: [text("case"), measure("loss")], rows: points.map(point => ({ case: 1, affected: ["ab"], kind: "one", case_ref: ref, point, loss: amount(4) })) });
  const state = { tab: "demands", demand: "d" };
  assert.deepEqual(cells(single(["load normal · seed 1", "load high · seed 2"]), state).map(([name]) => name), ["abone · load normal · seed 1", "abone · load high · seed 2"]);
});

test("descriptive readings use enough precision to distinguish the variants", () => {
  const variants = [4836, 4839, 4842].map(approx => ({
    label: String(approx), rows: [{ readings: [{ basis: "worst", complete: true, values: {
      lost_volume: { exact: `${approx}/1`, approx, unit: "kb" },
    } }] }],
  }));
  const shown = readingTable(variants).flatMap(one => one.find("dd").map(cell => cell.textContent));
  assert.deepEqual(shown, ["4,836 kb", "4,839 kb", "4,842 kb"]);
});

test("side-by-side readings keep each number under its own case and plan", () => {
  const reading = (index, amount) => ({ basis: "worst", case: index, values: { delivered: { exact: String(amount), approx: amount, unit: "kb/s" } } });
  const result = pairedReadings([{
    variant: "100", point: "seed 12", row: "thin-100", other_row: "wide-100",
    seed: { type: "int", value: "12" }, other_seed: { type: "int", value: "12" },
    own: reading(3, 237), other: reading(49, 144), keys: ["delivered"],
    rounding: { quantum: [{ exact: "1/4", unit: "kb/s" }, { exact: "1/1", unit: "kb/s" }], moved: null },
  }], "First plan", "Second plan");
  const [first, second] = result.find("thead")[0].find("th");
  assert.equal(first.textContent, "First planWorst");
  assert.equal(second.textContent, "Second planWorst");
  const values = result.find("tbody")[0].find("td");
  assert.deepEqual(values.map(one => one.textContent), ["237 kb/s", "144 kb/s"]);
  const caption = result.find("caption")[0];
  assert.equal(caption.textContent, "100 · seed 12");
  assert.equal(caption.find("span")[0].dataset.tip, "");
});

test("a loss in one case of a demand is not called an average", () => {
  const columns = [{ key: "case", label: "Case" }, { key: "loss", label: "Loss", kind: "metric", unit: "Gb/s" }];
  const amount = { exact: "5", approx: 5, unit: "Gb/s" };
  const heads = (table, state) => rowsPanel({ table, columns, sort: [], total: 1, offset: 0, runs: { used: 1, planned: 1 }, rows: [{ case: 1, demand: "a", loss: amount }] },
    state, { open: () => null, href: () => "#", move() {}, find() {}, save: null }).filter(one => one instanceof Node)
    .flatMap(one => one.find("thead")).flatMap(one => one.find("th")).map(one => one.textContent);
  assert.deepEqual(heads("demands", { tab: "demands", demand: "a" }), ["Case", "LossGb/s"]);
  assert.deepEqual(heads("demand_summary", { tab: "demands" }), ["Lost on averageGb/s"]);
});

test("the data table uses the state and explanation from a mixed-unit reading", () => {
  const loss = { reason: "mixed-units", state: "Different units", message: "The readings use different units." };
  const table = dataTable({ label: "Demands", columns: [{ key: "loss", label: "Loss", kind: "metric" }], rows: [{ loss }] });
  const [cell] = table.find("tbody")[0].find("td");
  assert.equal(cell.textContent, loss.state);
  assert.equal(cell.attributes.title, loss.message);
});

test("the network comparison names different seeds and joins matching row details", () => {
  const other = { network_comparison: { pairs: 2, pending: 2, unavailable: 0 }, network_differences: [] };
  assert.equal(networkDifferences(other, "First", "Second")[0].textContent, "Comparing networks…");
  other.network_comparison.pending = 0;
  other.network_differences.push({
    own: ["a", "b"], other: ["c", "d"], different_seeds: [[1], [2]],
    network: { total: 1, fields: [{ kind: "links", status: "changed", field: "capacity", count: 1 }] },
    selection: [{ labels: ["West", "East", "South"], kind: "links", count: 5, action: "fails", side: "other" }],
  });
  const [line, details] = networkDifferences(other, "First", "Second");
  assert.equal(line.textContent, "capacity of 1 link · 2 of 2 pairs · Selections differ");
  assert.match(comparisonExplanation(other), /Draws use seeds 1 and 2/);
  assert.match(details.textContent, /capacity of 1 link/);
  assert.equal(details.attributes.open, undefined);
  assert.match(details.textContent, /Other run · 5 links fail · West, East, South · 2 more/);
  assert.doesNotMatch(details.textContent, /Central/);
  assert.equal(details.find("summary").length, 1);
});

test("the comparison line waits for the other run before stating differences", () => {
  const other = { offered_differs: true, network_comparison: { pairs: 2, pending: 1 } };
  const [reading, details] = networkDifferences(other, "First", "Second", true);
  assert.equal(reading.textContent, "Reading comparison…");
  assert.equal(details, undefined);
  assert.match(networkDifferences(other, "First", "Second")[0].textContent, /Offered traffic differs/);
});

test("a missing network is named at its row and is not counted as matching", () => {
  const [line, details] = networkDifferences({
    network_comparison: { pairs: 2, pending: 0, unavailable: 0, missing: 1 },
    network_differences: [{
      own: ["first-20"], other: ["second-20"], different_seeds: [],
      network: { missing: { other: { state: "Record missing", message: "Row exceeded its 0.0005 s limit" } } }, selection: [],
    }],
  }, "First", "Second");
  assert.equal(line.textContent, "Not compared · 1 of 2 pairs");
  assert.match(details.textContent, /First · first-20 \/ Second · second-20/);
  const reason = details.find("span").find(node => node.textContent === "Other run · Record missing");
  assert.equal(reason.dataset.tip, "");
});

test("a difference of the models names one thing or several in words", () => {
  const field = (kind, count) => ({ kind, status: "changed", field: "capex", count });
  const [, details] = networkDifferences({
    network_comparison: { pairs: 1, pending: 0, unavailable: 0, missing: 0 },
    network_differences: [{ own: ["one"], other: ["one"], different_seeds: [], network: { total: 3, fields: [field("components", 2), field("components", 1)] }, selection: [] }],
  }, "First", "Second");
  assert.match(details.textContent, /capex of 2 components(?!s)/);
  assert.match(details.textContent, /capex of 1 component(?!s)/);
});


test("Overview names the axis, the median and an arithmetic mean of paired ratios", () => {
  const values = ["50", "100"].map(value => ({ type: "int", value }));
  const variants = values.map((variant, i) => ({ variant, label: variant.value, baseline: i === 0 }));
  const result = (normalization, count = 3) => {
    const runs = { used: count, planned: count }, pairs = { usable: count, planned: count };
    const cell = variant => ({ variant, runs, median: { approx: 0.64619759 }, points: [point("first", true)] });
    return comparison({
      axis: "trunk", variants, point_count: count,
      metrics: [{ ...share, variants: [cell(values[0]), {
        ...cell(values[1]),
        effect: { normalization, estimate: { approx: 0.003834 }, text: "+0.3834 pp", pairs, unusable: [] },
        ...normalization === "difference" ? {
          baseline_ratio: { approx: 1.006476, exact: "251619/250000" }, baseline_ratio_pairs: pairs,
        } : {},
      }] }],
    }, { wide: true, overview: true, choose() {} });
  };
  const table = result("difference"), header = table.find("thead")[0];
  assert.deepEqual(header.find("button").map(button => button.textContent), ["trunk 50", "trunk 100"]);
  assert.deepEqual(header.find("small").map(note => note.textContent), ["Median", "baseline"]);
  assert.match(table.textContent, /64\.6% 64\.6% ×1\.01Mean ratio · 3 pairs/);
  const single = result("difference", 1);
  assert.match(single.textContent, /64\.6% 64\.6% ×1\.01/);
  assert.doesNotMatch(single.textContent, /Median|Mean ratio/);
  assert.doesNotMatch(result("log_ratio").textContent, /Mean ratio/);
  const readings = readingTable(variants.map(variant => ({ ...variant, rows: [] })), "Description", null, "trunk");
  assert.deepEqual(readings.map(section => section.find("h3")[0].textContent), ["trunk 50", "trunk 100"]);
  // With planned work the network is not healthy, so the name of the work stands for it.
  const noted = readingTable([{ label: "a", rows: [{ row: "a", readings: [{ basis: "healthy", state: [] }, { basis: "healthy", state: [["work", "nodes", "p"]], state_name: "During work of p" }, { basis: "worst", state: [["work", "nodes", "p"]], state_name: "During work of p" }]
    .map(one => ({ study: null, case: 0, complete: true, values: { lost: { approx: 1, exact: "1", unit: "Gb/s" } }, ...one })) }] }], "");
  assert.deepEqual(noted[0].find("p").map(one => one.textContent), ["Healthy", "During work of p", "During work of p · Worst"]);
});

test("variants share the cell of the offered traffic only if one tooltip is true of all", () => {
  const amount = value => ({ exact: `${value}/1`, approx: value, unit: "Gb/s" }), runs = { used: 1, planned: 1 };
  const row = (...texts) => {
    const variants = texts.map((text, i) => ({ variant: { type: "int", value: `${i}` }, label: `${i}`, baseline: i === 0,
      healthy_load: { text, runs, offered: { low: amount(60), high: amount(60) } } }));
    const metrics = [{ ...share, variants: variants.map(({ variant }) => ({ variant, runs, median: { approx: 0.5 }, points: [point("first", true)] })) }];
    const answer = { axis: "design", variants, metrics, point_count: 1, load_comparison: { status: "same_total" } };
    return [true, false].map(wide => {
      const { textContent: shown } = comparison(answer, { wide, every: true, overview: true, choose() {} });
      return shown.split("60 Gb/s").length - 1;
    });
  };
  const work = "during service of spare: 60 Gb/s offered, 40 delivered";
  assert.deepEqual(row(work, work), [1, 1]);
  // Another work or none, and another delivery.
  for (const other of ["without failures: 60 Gb/s offered and delivered", work.replace("40", "50")]) {
    assert.deepEqual(row(work, other), [2, 2]);
  }
});

test("the title of a link names a case by its number, and a run over time by its own", () => {
  const variant = { variant: { type: "str", value: "a" }, label: "a", rows: [{ row: "a1", revision: "r", record: "a1.run.json", point: "seed 17" }] };
  const title = (case_ref, more) => caseLink({ case_ref: { record_revision: "r", ...case_ref }, ...more }, () => "#/case", variant, "design").find("a")[0].attributes.title;
  assert.match(title({ case_index: 2 }), / · a1\.run\.json · Case 2$/);
  assert.match(title({ run_index: 0 }), / · Case 0$/);
  assert.match(title({ run_index: 3 }, { several_events: true }), / · Run 3$/);
});

test("the most excused traffic is one row among the losses, with the case and seed of each value", () => {
  const variants = ["a", "b", "c"].map((label, i) => ({ variant: { type: "str", value: label }, variant_key: label, label, baseline: !i,
    rows: [{ row: `${label}1`, revision: `${label}1`, point: "seed 7" }, { row: `${label}2`, revision: `${label}2`, point: "seed 8" }] }));
  const rate = approx => ({ approx, exact: `${approx}/1`, unit: "Gb/s" }), runs = { used: 2, planned: 2 };
  const read = (variant_key, value, more) => ({ variant_key, value: value === null ? null : rate(value), bound: value === null ? null : "exact", known: 2, total: 2, gaps: [], runs, points: [0, value ?? 0].map(one => ({ value: rate(one), included: true })), ...more });
  const case_ref = { record_revision: "a2", question: "ask", study_index: 0, case_index: 31 };
  const missing = { known: 0, gaps: [{ kind: "not_recorded", state: "Not recorded", message: "Why.", count: 2 }], points: [], runs: { used: 0, planned: 2 } };
  const excused = { key: "excused", question: "ask", variants: [read("a", 875, { case_ref }), read("b", 0, { case_ref }), read("c", null, missing)] };
  const answer = { axis: null, variants, metrics: [], point_count: 2, descriptive: { question: "ask" } };
  const link = ref => `#/case=${ref.case_index}`, drawn = more => comparison(answer, { wide: true, overview: true, choose() {}, link, ...more });
  for (const wide of [true, false]) {
    const table = drawn({ wide, excused }), text = table.textContent;
    assert.match(text, /Loss.*Most traffic excused/);
    assert.match(text, /875 Gb\/s Case 31 · seed 8/);
    assert.match(text, /Not recorded/);
    // Nothing excused is 0 and leads to no case.
    assert.match(text, /0 Gb\/s/);
    assert.deepEqual(table.find("a").map(one => one.attributes.href), ["#/case=31"]);
  }
  assert.equal(drawn({}), null);
});

test("a comparable median says once how the rows rounded their traffic", () => {
  const variant = { type: "str", value: "a" }, runs = { used: 2, planned: 2 };
  const cell = { variant, median: { approx: 1 }, text: "1", points: [point("first", true)], runs };
  const rounding = row => ({ row, other_row: row, quantum: [{ exact: "1/4", unit: "Gb/s" }, { exact: "1/2", unit: "Gb/s" }], moved: null });
  const answer = {
    variants: [{ variant, label: "a", baseline: false }],
    metrics: [{ metric: "delivered", label: "Delivered", units: ["Gb/s"], variants: [cell] }],
    other: { metrics: [{ metric: "delivered", units: ["Gb/s"], variants: [{
      variant, median: { approx: 7 }, comparable: true, text: "7", runs, roundings: [rounding("first"), rounding("second")],
    }] }] },
  };
  const result = comparison(answer, { wide: true, every: true, choose() {} });
  assert.match(result.textContent, /vs 7/);
  assert.doesNotMatch(result.textContent, /Amounts rounded/);
  assert.deepEqual(networkDifferences(answer.other, "First", "Second"), []);
  assert.equal(comparisonExplanation(answer.other).split("Amounts rounded by 1/4 and 1/2 Gb/s").length, 2);
});

test("timed medians display close values distinctly within and across studies", () => {
  const variant = { type: "str", value: "a" }, runs = { used: 1, planned: 1 };
  const cell = (approx, key = variant) => ({
    variant: key, median: { approx, exact: `${approx}/1`, unit: "kb" }, points: [point("first", true)], runs,
  });
  const second = { type: "str", value: "b" };
  const result = comparison({
    variants: [{ variant, label: "a" }, { variant: second, label: "b" }],
    metrics: [{ metric: "loss", question_type: "loss_over_time", label: "Lost volume", units: ["kb"],
      variants: [cell(4836), cell(4844, second)] }],
    other: { metrics: [{ metric: "loss", units: ["kb"], variants: [{ ...cell(4841), comparable: true }] }] },
  }, { wide: true, every: true, choose() {} });
  assert.match(result.textContent, /4,836 kb.*vs 4,841 kb.*4,844 kb/);
});

test("another study stands beside each variant with one decimal place, without a difference that is not written", () => {
  const [a, b] = ["a", "b"].map(value => ({ type: "str", value }));
  const runs = { used: 1, planned: 1 };
  const cell = (variant, approx) => ({ variant, median: { approx }, points: [point("first", true)], runs });
  const metric = { ...share, label: "Bandwidth at 99%" };
  const result = comparison({
    variants: [a, b].map(variant => ({ variant, label: variant.value })),
    metrics: [{ ...metric, variants: [cell(a, 0.805507026), cell(b, 0.805507022)] }],
    other: { metrics: [{ ...metric, variants: [
      { ...cell(a, 0.726), beside: true },
      { ...cell(b, 0.805515822), beside: true,
        difference: { normalization: "difference", estimate: { approx: -0.0000088 } } },
    ] }] },
  }, { wide: true, overview: true, every: true, choose() {} });
  assert.match(result.textContent, /80\.6%.*vs 72\.6%.*80\.6%.*vs 80\.6%/);
  assert.doesNotMatch(result.textContent, / pp|\([+−]/);
});

test("a difference that is written has one decimal place and stands beside the reading of the other run", () => {
  const runs = { used: 1, planned: 1 }, [one, two] = ["a", "b"].map(value => ({ type: "str", value }));
  const cell = (variant, approx) => ({ variant, median: { approx }, text: "", points: [point("first", true)], runs });
  const metric = (name, ...shares) => ({ metric: name, label: name, share: true, units: [], variants: [cell(one, shares[0]), cell(two, shares[1])] });
  const result = comparison({ variants: [{ variant: one, label: "a" }, { variant: two, label: "b" }], metrics: [metric("near", 0.9561, 0.985), metric("far", 0.9563, 0.5)],
    other: { metrics: [{ metric: "near", units: [], variants: [{ ...cell(one, 0.9564), comparable: true, difference: { normalization: "difference", estimate: { approx: 0.029 }, text: "0.029" } }] }] },
  }, { wide: true, every: true, choose() {} });
  assert.match(result.textContent, /Near95\.6%.*vs 95\.6% \(\+2\.9 pp\).*98\.5%.*Far95\.6%.*50\.0%/);
});

test("a loss without a difference keeps its reference and moves the offers to the tooltip", () => {
  const variant = { type: "str", value: "a" }, runs = { used: 1, planned: 1 };
  const cell = { variant, median: { approx: 1 }, text: "1", points: [point("first", true)], runs };
  const offered = (row, value) => ({ row, exact: String(value), approx: value, unit: "Gb/s" });
  const answer = {
    variants: [{ variant, label: "a", baseline: false }],
    metrics: [{ metric: "delivered", label: "Delivered", units: ["Gb/s"], variants: [cell] }],
    other: { offered_differs: true, metrics: [{ metric: "delivered", units: ["Gb/s"], variants: [{
      variant, median: { approx: 999 }, beside: true, comparable: false, text: "999", runs,
      reason: "Offered traffic differs",
      offered: [{ row: "first", other_row: "second", own: offered("first", 10), other: offered("second", 8) }],
    }] }] },
  };
  const result = comparison(answer, { wide: true, every: true, choose() {} });
  assert.match(result.textContent, /vs 999/);
  assert.doesNotMatch(result.textContent, /Offered traffic differs/);
  const [line] = networkDifferences(answer.other, "First", "Second");
  assert.equal(line.textContent, "Offered traffic differs");
  assert.match(comparisonExplanation(answer.other), /10 Gb\/s.*8 Gb\/s/);
});

test("a probability from another basis keeps its value, and an absent reading leaves a tooltip", () => {
  const variant = { type: "str", value: "a" }, runs = { used: 1, planned: 1 };
  const cell = { variant, median: { approx: 1 }, points: [point("first", true)], runs };
  const metric = { ...share, metric: "draw_losses.loss_probability", variants: [cell] };
  const options = { wide: true, every: true, choose() {} };
  const make = reference => comparison({
    variants: [{ variant, label: "a" }], metrics: [metric], other: { metrics: [reference] },
  }, options).find("tr").find(row => row.attributes["data-metric"] === metric.metric);
  const reference = { metric: metric.metric, variants: [{
    ...cell, median: { approx: 19 / 22, exact: "19/22" }, shown: true, beside: false,
    reason: "The readings use different probability bases.",
  }] };
  const alongside = make(reference).find("span").find(node => node.attributes.class === "beside");
  assert.equal(alongside.textContent, "vs 86.4%");
  assert.equal(alongside.dataset.tip, "");
  const missing = make({ metric: metric.metric, reason: "The other run has no such metric" });
  assert.doesNotMatch(missing.textContent, /vs/);
  assert.equal(missing.find("strong")[0].dataset.tip, "");
});

test("a study opens with the bandwidth levels of 99% and more, and otherwise with its highest one", () => {
  const variant = { type: "str", value: "a" }, runs = { used: 1, planned: 1 };
  const shown = (...levels) => comparison({ variants: [{ variant, label: "a", baseline: false }], metrics: ["bac.area", ...levels.map(one => `bac.bw_at_${one}`)].map(metric => (
    { metric, label: metric, units: [], variants: [{ variant, median: { approx: 0.5 }, text: "0.5", points: [point("first", true)], runs }] })) }, { wide: true, overview: true, choose() {} })
    .find("tr").map(row => /BW@([\d.]+)%/.exec(row.textContent)?.[1]).filter(Boolean);
  assert.deepEqual(shown("90", "95", "99_9", "99"), ["99", "99.9"]);
  assert.deepEqual(shown("50", "90"), ["90"]);
});

test("missing own and peer convergence times each carry their reading reason", () => {
  const known = { value: { exact: "4/1", approx: 4, unit: "Gb" }, bound: "exact", known: 1, failure_total: 1, positive: 1, reasons: {}, gaps: [], complete: true, case_ref: { run_index: 0, record_revision: "rev" } };
  const needs = "Routing changes are not recorded: set recovery: true under study.time_outputs";
  const missing = { ...known, value: null, bound: null, known: 0, positive: 0, reasons: { "routes-not-recorded": 1 }, case_ref: undefined,
    gaps: [{ kind: "not_recorded", reason: needs, state: "Not recorded", message: needs, count: 1 }],
    omissions: [{ reason: "routes-not-recorded", state: "Not recorded", message: needs, count: 1 }] };
  const zero = { ...known, value: { exact: "0/1", approx: 0 }, positive: 0 };
  const wholeRun = { ...known, several_events: true };
  const row = { variant_key: "a", metrics: { loss_after: zero, loss_during: known, loss_simulated: zero, loss: wholeRun, convergence: missing }, stopped: [], series: { loss_after: [], loss_during: [] }, runs: null };
  const value = { type: "str", value: "a" };
  const variant = { variant_key: "a", variant: value, label: "a", rows: [{ revision: "rev", record: "r.run.json", point: "seed 13" }] };
  const peer = { ...missing, reasons: { "no-time-elapsed": 1 }, gaps: [{ kind: "no_delay", state: "No time elapsed", message: "No time elapsed before convergence.", count: 1 }],
    omissions: [{ reason: "no-time-elapsed", state: "No time elapsed", message: "No time elapsed before convergence.", count: 1 }] };
  const other = { timed_series: [{ own_variants: [value], convergence: peer }] };
  const [table] = timedComparison([row], [variant], variant, () => {}, "design", 900, (_, row) => row?.several_events ? "#/run" : "#/case", false, null, other);
  const zeroLink = table.find("a").find(one => one.textContent === "0%");
  assert.equal(zeroLink.attributes.href, "#/case");
  const runLink = table.find("a").find(one => one.attributes.href === "#/run");
  assert.equal(runLink.textContent, "up to 4 Gb");
  assert.match(runLink.attributes.title, /Run 0$/);
  assert.match(zeroLink.attributes.title, /a · seed 13 · r\.run\.json · Case 0/);
  assert.doesNotMatch(table.textContent, /up to 0%|r\.run\.json|case 0/i);
  const line = table.find("tr").find(one => one.textContent.startsWith("Convergence time"));
  assert.equal(line.textContent, "Convergence timeNot recorded · 1vs No time elapsed");
  for (const label of ["Not recorded · 1", "vs No time elapsed"]) {
    assert.equal(line.find("span").find(one => one.textContent === label && "tip" in one.dataset)?.dataset.tip, "");
  }
});

test("known convergence times stand beside each other, even when either is missing", () => {
  const missing = { value: null, bound: null, known: 0, failure_total: 1, reasons: { "no-time-elapsed": 1 }, gaps: [{ kind: "no_delay", state: "No time elapsed", message: "No time elapsed before convergence.", count: 1 }],
    omissions: [{ reason: "no-time-elapsed", state: "No time elapsed", message: "No time elapsed before convergence.", count: 1 }] };
  const duration = (approx, unit, bound = "exact") => ({
    ...missing, value: { exact: String(approx), approx, unit }, bound, known: 1, reasons: {}, gaps: [], omissions: [],
  });
  const value = { type: "str", value: "a" }, variant = { variant_key: "a", variant: value, label: "a", rows: [] };
  const first = duration(12_000, "ms"), second = duration(7, "s");
  for (const [own, peer, primary, beside] of [
    [first, second, "up to 12 s", "vs up to 7 s"],
    [first, missing, "up to 12 s", "vs No time elapsed"],
    [missing, second, "No time elapsed · 1", "vs up to 7 s"],
    [missing, missing, "No time elapsed · 1", "vs No time elapsed"],
    [missing, duration(0, "s"), "No time elapsed · 1", "vs 0 s"],
    [first, duration(7, "s", "at_least"), "up to 12 s", "vs at least 7 s"],
  ]) {
    const row = { variant_key: "a", metrics: {
      loss_after: missing, loss_during: missing, loss_simulated: missing, loss: missing, convergence: own,
    }, stopped: [], series: { loss_after: [], loss_during: [] } };
    const other = { timed_series: [{ own_variants: [value], convergence: peer }] };
    const [table] = timedComparison([row], [variant], variant, () => {}, "design", 900, () => null, false, null, other);
    const line = table.find("tr").find(one => one.textContent.startsWith("Convergence time"));
    assert.equal(line.find("span").find(one => one.attributes.class === "timed-reading").textContent, primary);
    assert.equal(line.find("span").find(one => one.attributes.class === "beside")?.textContent, beside);
    assert.ok(line.find("span").some(one => one.textContent === beside && "tip" in one.dataset));
  }
  // The largest number of the other study is of one of its runs too, and names it in the same words.
  const metrics = Object.fromEntries(["loss_after", "loss_during", "loss_simulated", "loss"].map(key => [key, missing]));
  const own = { variant_key: "a", metrics: { ...metrics, convergence: first }, stopped: [], series: { loss_after: [], loss_during: [] } };
  const line = { own_variants: [value], convergence: { ...second, case_ref: { record_revision: "theirs" } }, rows: [{ revision: "other", point: "load normal" }, { revision: "theirs", point: "load high · seed 2" }] };
  const [table] = timedComparison([own], [variant], variant, () => {}, "design", 900, () => null, false, null, { timed_series: [line] });
  assert.equal(table.find("span").find(one => one.attributes.class === "beside").textContent, "vs up to 7 s load high · seed 2");
});

test("a loss at the end of the simulation has its own line 0.05 percentage points or more from the one after convergence", () => {
  const share = approx => ({ value: { exact: String(approx), approx, unit: null }, bound: "exact", known: 1, failure_total: 1, positive: 1, reasons: {}, gaps: [], complete: true, case_ref: { run_index: 0 } });
  const unsettled = { ...share(0), value: null, bound: null, known: 0, positive: 0, reasons: { "did-not-converge": 1 }, case_ref: undefined };
  const lines = (simulated, peer) => {
    const metrics = { loss_after: share(0.225), loss_during: share(0.3), loss_simulated: simulated, loss_at_end: share(0.248), loss: share(5), convergence: share(4) };
    const value = { type: "str", value: "a" }, variant = { variant_key: "a", variant: value, label: "a", rows: [] };
    const row = { variant_key: "a", metrics, stopped: [], series: { loss_after: [], loss_during: [] }, runs: null };
    const other = peer && { timed_series: [{ own_variants: [value], phases: {
      loss_after: share(0.225), loss_simulated: peer, loss_at_end: share(0.248),
    } }] };
    const [table] = timedComparison([row], [variant], variant, () => {}, "design", 900, () => null, false, null, other);
    return table.find("tr").slice(1, -2);
  };
  const names = (...args) => lines(...args).map(one => one.find("th")[0].textContent);
  const both = ["Lost traffic after convergence", "Lost traffic during convergence"];
  assert.deepEqual(names(share(0.225)), both);
  assert.deepEqual(names(share(0.2254)), both);
  assert.deepEqual(names(share(0.2255)), [...both, "Lost traffic at simulation end"]);
  assert.deepEqual(names(share(0.248)), [...both, "Lost traffic at simulation end"]);
  assert.deepEqual(names(unsettled), [...both, "Final loss, even without convergence"]);
  assert.deepEqual(names(share(0.225), share(0.2254)), both);
  assert.deepEqual(names(share(0.225), share(0.2255)), [...both, "Lost traffic at simulation end"]);
  assert.match(lines(share(0.225), share(0.248)).at(-1).textContent, /simulation.*vs 24\.8%$/);
  assert.match(lines(share(0.225), unsettled).at(-1).textContent, /even without convergence.*vs 24\.8%$/);
});

test("a stopped run keeps its loss after convergence with the mark of the stop", () => {
  const known = { value: { exact: "1/12", approx: 1 / 12, unit: null }, bound: "exact", known: 2, failure_total: 2, positive: 2, reasons: {}, gaps: [], complete: true, case_ref: { run_index: 0 } };
  const cut = { ...known, value: null, bound: null, known: 0, positive: 0, gaps: [{ kind: "stopped", state: "Not reached", message: "Not reached before the end of the run.", count: 2 }], complete: false, case_ref: undefined };
  const row = { variant_key: "a", metrics: { loss_after: known, loss_during: cut, loss_simulated: cut, loss_at_end: cut, loss: cut, convergence: cut }, stopped: [{ count: 2, reason: "budget_exceeded", state: "Not reached", message: "Not reached before the end of the run: budget exceeded." }], series: { loss_after: [], loss_during: [] }, runs: null };
  const variant = { variant_key: "a", label: "a", rows: [] };
  const [table] = timedComparison([row], [variant], variant, () => {}, "design", 900, () => null, false);
  const line = name => table.find("tr").find(one => one.textContent.startsWith(name)).textContent;
  assert.equal(line("Lost traffic after convergence"), "Lost traffic after convergenceup to 8.3%2 of 2 failures2 stopped");
  assert.equal(line("Lost traffic during convergence"), "Lost traffic during convergence2 Not reached");
});

test("the losses over time of two studies stand beside each other with one decimal place", () => {
  const share = approx => ({ value: { approx, unit: null }, bound: "exact", known: 1, failure_total: 1, positive: 1, reasons: {}, gaps: [], complete: true, case_ref: { run_index: 0 } });
  const row = { variant_key: "a", metrics: Object.fromEntries(["loss_after", "loss_during", "loss_simulated", "loss_at_end", "loss", "convergence"].map(key => [key, share(0.2251)])), stopped: [], series: { loss_after: [], loss_during: [] }, runs: null };
  const value = { type: "str", value: "a" }, variant = { variant_key: "a", variant: value, label: "a", rows: [] };
  const [table] = timedComparison([row], [variant], variant, () => {}, "design", 900, () => null, false, null,
    { timed_series: [{ own_variants: [value], phases: { loss_after: share(0.2254), loss_during: share(0.2251) } }] });
  const line = name => table.find("tr").find(one => one.textContent.startsWith(name)).textContent;
  assert.match(line("Lost traffic after convergence"), /up to 22\.5%.*vs 22\.5%/);
  assert.match(line("Lost traffic during convergence"), /up to 22\.5%.*vs 22\.5%/);
});

test("a recorded zero lost volume is distinct from a missing reference", () => {
  const volume = approx => ({
    value: { exact: String(approx), approx, unit: ["Gb/s", "s"] },
    bound: "exact", known: 1, failure_total: 1, reasons: {}, gaps: [],
  });
  const row = { variant_key: "a", metrics: Object.fromEntries(
    ["loss_after", "loss_during", "loss_simulated", "loss_at_end", "loss", "convergence"].map(key => [key, volume(8)])
  ), stopped: [], series: { loss_after: [], loss_during: [] } };
  const value = { type: "str", value: "a" }, variant = { variant_key: "a", variant: value, label: "a", rows: [] };
  const reading = lost_volume => {
    const other = { offered_differs: true, timed_series: [{ own_variants: [value], lost_volume }] };
    const [table] = timedComparison([row], [variant], variant, () => {}, "design", 900, () => null, false, null, other);
    return table.find("tr").find(one => one.textContent.startsWith("Lost volume"));
  };
  const alongside = reading(volume(0)).find("span").find(node => node.attributes.class === "beside");
  assert.equal(alongside.textContent, "vs 0 Gb");
  assert.equal(alongside.dataset.tip, "");
  const missing = reading(null);
  assert.doesNotMatch(missing.textContent, /vs/);
  const hint = missing.find("span").find(node => node.attributes.title?.includes("The other run has no matching reading."));
  assert.equal(hint?.dataset.tip, "");
});

test("timed comparisons share the quantity unit and use the longest run's clock", () => {
  const amount = (approx, unit) => ({ approx, exact: `${approx}/1`, unit });
  const own = { values: { lost_volume: amount(2318772, ["Gb/s", "ms"]), stable_from: amount(928, "ms") }, horizon: amount(10000, "ms") };
  const other = { values: { lost_volume: amount(906550, "Mb"), stable_from: amount(2568801348, "ms") }, horizon: amount(31536000000, "ms") };
  const result = pairedReadings([{ variant: "one", own, other, keys: Object.keys(own.values) }], "First", "Other");
  assert.deepEqual(result.find("td").slice(1).map(one => one.textContent), ["2,319 Gb", "907 Gb", "0:00:00.928", "29 d 17:33:21"]);
  assert.ok(result.find("td").slice(1).every(one => one.find("span")[0].dataset.tip === ""));
});

test("Study Cases shares the display unit down the lost volume column", () => {
  const lost = approx => ({ approx, exact: `${approx}/1`, unit: ["Gb/s", "ms"] });
  const found = { table: "case_summary", columns: [{ key: "lost", label: "Lost", kind: "metric", unit: ["Gb/s", "ms"] }],
    sort: [], total: 2, offset: 0, runs: { used: 1, planned: 1 },
    rows: [{ lost: lost(2318772), loss_bound: "exact" }, { lost: lost(906550), loss_bound: "at_least" }] };
  const parts = rowsPanel(found, { tab: "cases" }, { timed: true, find() {}, move() {} });
  const table = parts.flatMap(one => one instanceof Node ? one.find("table") : [])[0];
  assert.deepEqual(table.find("td").map(one => one.textContent), ["2,319 Gb", "at least 906 Gb"]);
  assert.equal(table.find("thead")[0].find("th")[0].textContent, "Lost volume");
  assert.ok(table.find("td").every(one => one.find("span")[0].dataset.tip === ""));
});

test("Study Cases formats a shared or per-run period with the Case clock", () => {
  const reading = (approx, unit) => ({ approx, exact: `${approx}/1`, unit });
  const loss = { approx: 0.5, exact: "1/2" };
  const periods = [reading(172800, "s"), reading(90000, "s")];
  const found = { table: "case_summary", columns: [{ key: "loss_share", label: "Lost", kind: "metric", display: "percent" }],
    sort: [], total: 2, offset: 0, runs: { used: 2, planned: 2 },
    rows: periods.map(loss_horizon => ({ loss_share: loss, loss_horizon })) };
  const result = (horizon, narrow) => rowsPanel({ ...found, loss_horizon: horizon }, { tab: "cases" }, { timed: true, narrow })
    .flatMap(one => one instanceof Node ? one.find("table") : [])[0];
  const heading = table => table.find("th")[0].textContent;
  assert.equal(heading(result(periods[0], false)), "Lost over 2 d");
  assert.equal(heading(result(periods[1], true)), "Lost · 1 d 1 h");
  const mixed = result(null, false);
  assert.equal(heading(mixed), "Lost over the run");
  assert.deepEqual(mixed.find("small").map(one => one.textContent.trim()), ["2 d", "1 d 1 h"]);
});

test("Study Cases names a different record in the most excused cell", () => {
  const label = "Most traffic excused in one case";
  const loss = { record_revision: "loss", case_index: 1 };
  const other = { record_revision: "excused", case_index: 3 };
  const found = {
    table: "case_summary", has_excused: true, columns: [{ key: "excused", label, kind: "metric" }],
    case_records: { loss: "study/loss.run.json", excused: "study/other.run.json" },
    sort: [], total: 2, offset: 0, runs: { used: 2, planned: 2 },
    rows: [other, loss].map(ref => ({
      case_ref: loss, excused_case_ref: ref, excused: { approx: 40, exact: "40/1", unit: "Gb/s" }, excused_point: "seed 12",
    })),
  };
  const table = narrow => rowsPanel(found, { tab: "cases" }, { narrow, find() {}, move() {}, open: ref => ref.record_revision })
    .flatMap(one => one instanceof Node ? one.find("table") : [])[0];
  assert.equal(table(true).find("th")[0].textContent, "Most excused");
  assert.equal(table(false).find("th")[0].textContent, label);
  const [crossRecord, sameRecord] = table(false).find("td");
  assert.equal(crossRecord.attributes.title, "40 Gb/s · study/other.run.json");
  assert.equal(sameRecord.attributes.title, "40 Gb/s");
  assert.equal(crossRecord.find("a")[0].attributes.href, "excused");
  assert.equal(crossRecord.find("small")[0].textContent, "Case 3 · seed 12");
});
