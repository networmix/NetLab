// What the extra capacity of one variant over another buys, on the study screen: node --test ui/tests/test_capacity.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import "./client_page.mjs";
import { capacityBlock } from "../../netlab_ui/static/capacity.js";

const quantity = (value, unit = null) => ({ exact: `${value}/1`, approx: value, unit });
const field = (key, label, value, text = null, notes = []) => ({ key, label, value, text, notes });
const variants = ["as sized", "x2", "x3"].map(key => ({ key, label: key }));
const answer = { label: "What does the extra capacity buy?", before: "as sized", after: "x2",
  fields: [field("added_capex", "Added CAPEX", quantity(480000), null, ["only the equipment that the author priced"]),
    field("added_limit", "Added limit", quantity(99000, "Gb/s")),
    field("capex_per_added_limit", "CAPEX per Gb/s of added limit", null, "one grid step", ["the limit grew by one step of the search"]),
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
    "Earlier lines reconnected0 to 64"]);
});

test("each seed has its scale and its boundary before and after", () => {
  const table = block().querySelector(".capacity-scales");
  assert.deepEqual(texts(table, "thead th"), ["Largest scale with no failure", "as sized", "x2"]);
  assert.deepEqual(texts(table, "tbody tr"), ["seed 121.47×Omaha and Denver, out1.8×not established", "seed 131.5×–no answer"]);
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

test("a study without prices has no block, and one that still runs says so", () => {
  assert.equal(capacityBlock({ variants, extra_capacity: null }, {}), "");
  assert.match(block({ fields: [], rows: [] }).textContent, /No pair of rows is ready yet/);
});
