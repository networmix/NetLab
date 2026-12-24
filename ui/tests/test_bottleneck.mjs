// What the screens say about the boundary that holds the network: node --test ui/tests/test_bottleneck.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import "./client_page.mjs";
import { bottleneckBlock, boundaryDetails, boundaryLines, corridorTable, heldGroups, scaleText } from "../../netlab_ui/static/bottleneck.js";

const quantity = (value, unit = "Gb/s") => ({ exact: `${value}/1`, approx: value, unit });
const west = { id: "w", places: ["Denver", "Boise"], place_count: 2, direction: "out", capacity: quantity(57600), load: quantity(57477), needed: quantity(57477), needed_next: quantity(57868), limit: quantity(1.47, null),
  corridors: [{ ends: ["Denver", "Omaha"], capacity: quantity(51200), load: quantity(51200) },
    { ends: ["Boise", "Fargo"], capacity: quantity(6400), load: quantity(6277) }], corridor_count: 2 };
const held = { status: "established", reason: null, scale: quantity(1.47, null), next_scale: quantity(1.48, null), boundary: west,
  text: ["bottleneck: Denver and 1 more place, out, 2 corridors", "57600 Gb/s of capacity, 57868 needed at 1.48"] };
const open = { status: "not_established", reason: null, scale: quantity(1.81, null), boundary: { ...west, id: "b", places: ["Boston"], place_count: 1, needed: quantity(54300), load: quantity(57409), limit: quantity(1.92, null) },
  text: ["bottleneck not established", "nearest: Boston, out: 57600 Gb/s of capacity allow 1.92", "at 1.81: 54300 must cross, 57409.4 cross"] };
const nowhere = { status: "not_established", reason: "one-place", scale: quantity(2, null), boundary: null,
  text: ["bottleneck not established: the network stands in one place"] };
const row = (name, design, seed, found, question = "most") => ({ row: name, variant: design, coordinates: { design, seed }, question, ...found });
const group = (name, ...rows) => ({ question: rows[0].question, name, id: name, rows, established: rows.filter(item => item.status === "established").length });
const study = (bottleneck, variants = ["old", "new"]) => ({ bottleneck, axis_label: "Design",
  axes: [{ key: "seed", label: "Seed" }, { key: "design", label: "Design" }], variants: variants.map(key => ({ key, label: key })) });
const texts = (node, selector) => selector.split(" ").reduce((found, part) => found.flatMap(item => item.querySelectorAll(part)), [node]).map(item => item.textContent);
const caseOf = ref => `case ${JSON.stringify(ref)}`;
const none = { onChoose: () => assert.fail("nothing was chosen"), caseOf };

test("rows held by one boundary stand together, a line per seed and a column per variant", () => {
  const rows = [row("1", "old", 11, held), row("2", "new", 11, held), row("3", "old", 12, held), row("4", "new", 12, held)];
  const chosen = [];
  const answer = study({ boundaries: [group("Denver and 1 more place, out", ...rows)], unnamed: [] });
  const block = bottleneckBlock(answer, undefined, { onChoose: key => chosen.push(key), caseOf });
  const table = block.querySelector(".bottleneck-rows");
  assert.deepEqual(texts(table, "thead th"), ["Held by", "old", "new"]);
  assert.deepEqual(texts(table, "tbody tr"), ["Denver and 1 more place, out", "seed 111.47×1.47×", "seed 121.47×1.47×"]);
  const buttons = table.querySelectorAll("button");
  assert.deepEqual(buttons.map(item => item.getAttribute("aria-pressed")), ["true", "false", "false", "false"]);
  assert.equal(buttons[3].getAttribute("aria-label"), "new, seed 12: 1.47×");
  buttons[3].dispatchEvent(new Event("click"));
  assert.deepEqual(chosen, [{ question: "most", row: "4" }]);
  const again = bottleneckBlock(answer, chosen[0], none);
  assert.match(again.querySelector(".bottleneck-shown").textContent, /^new · seed 12 · scale 1.47×Denver and 1 more place, out57\u202f600 Gb\/s of capacity, 57\u202f868 needed at 1.48×/);
  // A choice from another set of records leaves the first row.
  assert.match(bottleneckBlock(answer, { question: "most", row: "gone" }, none).querySelector(".bottleneck-shown").textContent, /^old · seed 11/);
});

test("the corridors give their capacity and use in the direction of the traffic", () => {
  const table = corridorTable(west, quantity(1.47, null));
  assert.deepEqual(texts(table, "thead th"), ["Corridor", "CapacityGb/s", "In use at 1.47×Gb/s"]);
  assert.deepEqual(texts(table, "tbody tr"), ["Denver → Omaha51\u202f20051\u202f200", "Boise → Fargo6\u202f4006\u202f277"]);
  assert.deepEqual(texts(table, "tfoot tr"), ["All57\u202f60057\u202f477"]);
  assert.equal(texts(corridorTable({ ...west, direction: "in" }), "tbody th")[0], "Omaha → Denver");
  assert.deepEqual(texts(corridorTable({ ...west, corridor_count: 80 }), "tfoot th"), ["All 80, the first 2 listed"]);
  const unread = corridorTable({ ...west, load: null, corridors: west.corridors.map(item => ({ ...item, load: null })) });
  assert.deepEqual(texts(unread, "thead th"), ["Corridor", "CapacityGb/s"]);
});

test("the nearest boundary is never given as what holds the network", () => {
  const near = row("2", "new", 12, open), kept = row("1", "old", 12, held);
  const groups = heldGroups({ boundaries: [group("Denver and 1 more place, out", kept), group("Boston, out", near)], unnamed: [row("3", "new", 13, nowhere)] });
  assert.deepEqual(groups.map(item => [item.title, item.rows.map(found => found.row)]), [["Denver and 1 more place, out", ["1"]], ["Not established", ["2", "3"]]]);
  const answer = study({ boundaries: [group("Boston, out", near)], unnamed: [] });
  const shown = bottleneckBlock(answer, undefined, none).querySelector(".bottleneck-shown");
  assert.deepEqual(texts(shown, "h3"), ["Not established"]);
  // What was found nearby is folded, under words that say so.
  const folded = shown.querySelector("details");
  assert.equal(folded.open, false);
  assert.equal(folded.querySelector("summary").textContent, "The nearest boundary found");
  assert.deepEqual(texts(folded, "p").slice(0, 2), ["Boston, out: 57\u202f600 Gb/s of capacity allow 1.92×", "At 1.81×: 54\u202f300 must cross, 57\u202f409 cross"]);
  assert.equal(folded.parentNode.children.filter(item => item.querySelector("table")).length, 1);
  assert.deepEqual(boundaryDetails(undefined, nowhere), []);
  assert.match(bottleneckBlock(study({ boundaries: [], unnamed: [row("3", "new", 13, nowhere)] }), undefined, none).textContent, /Not establishedbottleneck not established: the network stands in one place/);
});

test("a scale reads as on the command line, and amounts that differ never read alike", () => {
  assert.deepEqual([1.5, 2, 1.4731].map(value => scaleText({ approx: value })), ["1.5×", "2×", "1.4731×"]);
  const near = { ...held, boundary: { ...west, needed_next: { exact: "288001/5", approx: 57600.2, unit: "Gb/s" } } };
  assert.deepEqual(boundaryLines("", near), ["57600 Gb/s of capacity, 57600.2 needed at 1.48×"]);
});

test("one boundary that is established in some rows only holds those", () => {
  const boundaries = [group("Boston, out", row("1", "old", 1, held), row("2", "new", 1, open))];
  assert.deepEqual(heldGroups({ boundaries, unnamed: [] }).map(item => item.title), ["Boston, out", "Not established"]);
});

test("two questions of scale do not mix", () => {
  const boundaries = [group("A, out", row("1", "old", 1, held)), group("A, out", row("1", "old", 1, held, "peak"))];
  assert.deepEqual(heldGroups({ boundaries, unnamed: [] }).map(item => item.title), ["most: A, out", "peak: A, out"]);
});

test("a study without a maximum scale has no block, and one row needs no table of rows", () => {
  assert.equal(bottleneckBlock(study(null), undefined, none), "");
  const single = bottleneckBlock({ ...study({ boundaries: [group("A, out", { ...row("run", "run", 1, held), variant: "run", coordinates: {} })], unnamed: [] }, ["run"]),
    axes: [], axis_label: "Variant" }, undefined, none);
  assert.equal(single.querySelector(".bottleneck-rows"), null);
  assert.ok(single.querySelector(".bottleneck-corridors"));
});
