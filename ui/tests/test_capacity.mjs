// What the extra capacity of one variant over another buys, on the study screen: node --test ui/tests/test_capacity.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import "./client_page.mjs";
import { scalePlaces } from "../../netlab_ui/static/bottleneck.js";
import { capacityBlock } from "../../netlab_ui/static/capacity.js";

const quantity = (value, unit = null) => ({ exact: `${value}/1`, approx: value, unit });
const field = (key, label, value, text = null, notes = []) => ({ key, label, value, text, notes });
const variants = ["as sized", "x2", "x3"].map(key => ({ key, label: key }));
const answer = { label: "What does the extra capacity buy?", before: "as sized", after: "x2",
  fields: [field("added_capex", "Added CAPEX", quantity(480000), null, ["only the equipment that the author priced"]),
    field("added_limit", "Added limit", quantity(99000, "Gb/s")),
    field("capex_per_added_limit", "CAPEX per Gb/s of added limit", null, "one grid step", ["the limit grew by one step of the search"]),
    { ...field("capex_per_added_mean_delivery", "CAPEX per Gb/s of added mean delivery", quantity(4.848484)), planned: [quantity(300000, "Gb/s"), quantity(300000, "Gb/s")] },
    field("reconnected_lines", "Earlier lines reconnected", quantity(64), "0 to 64")],
  rows: [{ coordinates: { seed: 12 }, before: { scale: quantity(1.47), held: "Omaha and Denver, out" }, after: { scale: quantity(1.8), held: "not established" } },
    { coordinates: { seed: 13 }, before: { scale: quantity(1.5), held: null }, after: { scale: null, held: null, reason: "no answer" } }] };
const texts = (node, selector) => selector.split(" ").reduce((found, part) => found.flatMap(item => item.querySelectorAll(part)), [node]).map(item => item.textContent);
const block = (changes = {}, onChoose = () => assert.fail("nothing was chosen")) => capacityBlock({ variants, extra_capacity: { ...answer, ...changes } }, { onChoose });

test("the added cost says what it leaves out, and words stand in place of a price", () => {
  const shown = block();
  assert.deepEqual(texts(shown, "h2"), ["What does the extra capacity buy?"]);
  assert.deepEqual(texts(shown.querySelector(".capacity-fields"), "tbody tr"), [
    "Added CAPEXonly the equipment that the author priced480\u202f000",
    "Added limit99\u202f000Gb/s",
    "CAPEX per Gb/s of added limitthe limit grew by one step of the searchone grid step",
    "CAPEX per Gb/s of added mean deliveryat the planned 300\u202f000 Gb/s4.848",
    "Earlier lines reconnected0 to 64"]);
});

test("the planned load is a range over seeds that differ in it, and words where it is unknown", () => {
  const noted = planned => texts(block({ fields: [{ ...field("added_mean_delivery", "Gain", quantity(5, "Gb/s"), null, ["median of 2 of 2 pairs"]), planned }] }), "tbody tr")[0];
  assert.equal(noted([quantity(300000, "Gb/s"), quantity(441000, "Gb/s")]), "Gainat the planned 300\u202f000 to 441\u202f000 Gb/s · median of 2 of 2 pairs5Gb/s");
  assert.equal(noted([]), "Gainat the planned demand · median of 2 of 2 pairs5Gb/s");
});

test("each seed has its scale and its boundary before and after", () => {
  const table = block().querySelector(".capacity-scales");
  assert.deepEqual(texts(table, "thead th"), ["Largest scale with no failure", "as sized", "x2"]);
  assert.deepEqual(texts(table, "tbody tr"), ["seed 121.47×Omaha and Denver, out1.80×not established", "seed 131.50×–no answer"]);
});

test("a scale has the decimals of the bottleneck table beside it", () => {
  const bottleneck = { boundaries: [], unnamed: [{ scale: { approx: 1.125 } }] };
  const shown = capacityBlock({ variants, extra_capacity: answer, bottleneck }, {});
  assert.match(shown.querySelector(".capacity-scales").textContent, /1\.470×.*1\.800×/);
  assert.equal(scalePlaces({ bottleneck: { boundaries: [], unnamed: [{ scale: { approx: 2 } }] }, extra_capacity: answer }), 2);
});

test("any two variants can be compared, and the same one never stands on both sides", () => {
  const chosen = [];
  const [from, to] = block({}, pair => chosen.push(pair)).querySelectorAll("select");
  const choose = (select, index) => { select.value = String(index); select.dispatchEvent(new Event("change")); };
  choose(to, 2);
  choose(from, 1);
  choose(to, 0);
  assert.deepEqual(chosen, [{ before: "as sized", after: "x3" }, { before: "x2", after: "as sized" }, { before: "x2", after: "as sized" }]);
});

test("a study without an answer has no block, and one that still runs says so", () => {
  assert.equal(capacityBlock({ variants, extra_capacity: null }, {}), "");
  assert.match(block({ fields: [], rows: [] }).textContent, /No pair of rows is ready yet/);
});
