// What the screens say about the boundary that holds the network: node --test ui/tests/test_bottleneck.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import "./client_page.mjs";
import { bottleneckBlock, boundaryDetails, boundaryLines, corridorTable, heldGroups, scaleText } from "../../netlab_ui/static/bottleneck.js";
import { createDrawing } from "../../netlab_ui/static/network-drawing.js";
import { corridorsOf } from "../../netlab_ui/static/network-layout.js";

const quantity = (value, unit = "Gb/s") => ({ exact: `${value}/1`, approx: value, unit });
const node = id => ({ kind: "node", id }), refs = (...names) => names.map(node);
const west = { id: "w", places: ["Denver", "Boise"], refs: refs("Denver", "Boise"), place_count: 2, direction: "out", capacity: quantity(57600), load: quantity(57477), needed: quantity(57477), needed_next: quantity(57868), limit: quantity(1.47, null),
  corridors: [{ ends: ["Denver", "Omaha"], refs: refs("Denver", "Omaha"), capacity: quantity(51200), load: quantity(51200) },
    { ends: ["Boise", "Fargo"], refs: refs("Boise", "Fargo"), capacity: quantity(6400), load: quantity(6277) }], corridor_count: 2 };
const held = { status: "established", reason: null, scale: quantity(1.47, null), next_scale: quantity(1.48, null), boundary: west,
  text: ["bottleneck: Denver and 1 more place, out, 2 corridors", "57600 Gb/s of capacity, 57868 needed at 1.48"] };
const open = { status: "not_established", reason: null, scale: quantity(1.81, null), boundary: { ...west, id: "b", places: ["Boston"], refs: refs("Boston"), place_count: 1, needed: quantity(54300), load: quantity(57409), limit: quantity(1.92, null) },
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
  assert.deepEqual([1.7, 2, 1.54].map(value => scaleText({ approx: value }, 2)), ["1.70×", "2.00×", "1.54×"]);
  const near = { ...held, boundary: { ...west, needed_next: { exact: "288001/5", approx: 57600.2, unit: "Gb/s" } } };
  assert.deepEqual(boundaryLines("", near), ["57\u202f600 Gb/s of capacity, 57\u202f600.2 needed at 1.48×"]);
});

test("the numbers of the corridors keep their order", () => {
  const rate = sixteenths => ({ exact: `${sixteenths}/16`, approx: sixteenths / 16, unit: "Gb/s" });
  // 1000.4375, 1000.375 and 1000.25 Gb/s, which are 1000 without a fraction.
  const corridors = [{ ends: ["A", "C"], capacity: rate(16007), load: rate(12800) }, { ends: ["A", "B"], capacity: rate(16006), load: rate(16004) }];
  const table = corridorTable({ direction: "out", corridors, corridor_count: 2, capacity: rate(32013), load: rate(28804) }, undefined);
  assert.deepEqual(texts(table, "tbody td"), ["1\u202f000.44", "800", "1\u202f000.38", "1\u202f000.25"]);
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

test("the side and the corridors of a boundary stand at their marks", () => {
  const view = { cities: [{ label: "Denver", site: node("Denver") }, { label: "Omaha", site: node("Omaha") }],
    sites: [["d1", 0], ["d2", 0], ["o", 1], ["Boise", null]].map(([name, city]) => ({ name, city, ref: { kind: "node", id: name } })),
    lines: [{ ends: [1, 2], routes: [4, 7] }, { ends: [0, 2], routes: [7] }, { ends: [0, 1], routes: [1] }, { ends: [3, 2], routes: [9] }] };
  const marks = [{ sites: [0, 1] }, { sites: [2] }, { sites: [3] }];
  const [denver, omaha, boise] = marks;
  const found = corridorsOf(view, west, marks);
  assert.deepEqual(found.inside, [denver, boise]);
  // Fargo is not drawn, so its corridor is only in the table.
  assert.deepEqual(found.corridors.map(({ from, to }) => [from, to]), [[denver, omaha]]);
  assert.deepEqual(found.corridors[0].routes, [4, 7]);
  assert.deepEqual(corridorsOf(view, { ...west, direction: "in" }, marks).corridors.map(({ from, to }) => [from, to]), [[omaha, denver]]);
  // A part of the side would read as the whole one.
  assert.deepEqual(corridorsOf(view, { ...west, refs: refs("Denver", "Fargo") }, marks).inside, []);
  assert.deepEqual(corridorsOf(view, { ...west, place_count: 70 }, marks).inside, []);
});

test("the drawing marks the side and writes the amounts on the corridors", () => {
  const drawing = createDrawing({ onPick() {}, onOpen() {} });
  const canvas = drawing.root.querySelector("svg");
  Object.assign(canvas, { clientWidth: 800, clientHeight: 500 });
  const site = (name, at) => ({ name, ref: { kind: "node", id: name }, network: 0, row: at, city: null, state: "up", text: [], source: null });
  const view = { text: ["scale 1.5"], unit: "Gb/s", map: { layout: "plain" }, cities: [], sites: [site("Denver", 0), site("Boise", 0), site("Omaha", 1), site("Fargo", 1)],
    lines: [{ ends: [0, 2], state: "up", capacity: 1, text: [], routes: [] }], routes: [], breaks: [], insets: [], losses: null, demand: null };
  drawing.show(view, { boundary: { ...west, lines: ["bottleneck", ...boundaryLines("", held)] } }, true);
  assert.equal(canvas.querySelectorAll(".net-side").length, 2);
  // The edge is under the line, whose color stays that of its load.
  const drawn = canvas.children.map(item => item.getAttribute("class"));
  assert.equal(drawn.filter(item => item === "net-corridor").length, 2);
  assert.ok(drawn.lastIndexOf("net-corridor-inside") < drawn.indexOf("net-line"));
  assert.deepEqual(texts(canvas, ".net-amount"), ["51\u202f200 of 51\u202f200", "6\u202f277 of 6\u202f400"]);
  // The amounts are also said to a person who does not see the drawing.
  assert.match(canvas.getAttribute("aria-label"), /57\u202f600 Gb\/s of capacity, 57\u202f868 needed at 1.48×/);
  drawing.show(view, {}, true);
  assert.equal(canvas.querySelectorAll(".net-side").length + canvas.querySelectorAll(".net-corridor").length, 0);
});

test("on a map the edge follows the routes of the corridor and the amount stands at them", () => {
  const drawing = createDrawing({ onPick() {}, onOpen() {} });
  const canvas = drawing.root.querySelector("svg");
  Object.assign(canvas, { clientWidth: 800, clientHeight: 500 });
  const city = (label, x, y) => ({ name: label, label, site: node(label), x, y, text: [], delivery: null });
  const site = (name, at) => ({ name, ref: { kind: "node", id: name }, city: at, state: "up", text: [], source: "stated" });
  const route = (...line) => ({ paths: [line], links: 1, capacity: 10, source: "stated" });
  const line = (a, b, ...routes) => ({ ends: [a, b], state: "up", capacity: null, text: [], routes });
  const view = { text: [], unit: "Gb/s", cities: [city("Denver", 100, 100), city("Omaha", 500, 100), city("Boise", 100, 300)],
    sites: [site("d", 0), site("o", 1), site("b", 2)], lines: [line(0, 1, 0), line(0, 2, 1)], routes: [], breaks: [], insets: [], losses: null, demand: null,
    map: { layout: "map", extent: [0, 0, 800, 500], projection: { equator_y: 250, radius_km: 6371 }, outline: null, routes: [route(100, 100, 300, 250, 500, 100), route(100, 100, 100, 300)] } };
  for (const layered of [false, true]) {
    drawing.show(view, { layered, boundary: { ...west, lines: [] } }, true);
    const ground = canvas.querySelector(".net-ground");
    // Only the route that leaves the side has the edge, not the one inside it.
    assert.deepEqual(ground.querySelectorAll(".net-corridor").map(item => item.getAttribute("d")), ["M100 100 300 250 500 100"]);
    assert.equal(canvas.querySelectorAll(".net-amount").length, 1);
  }
  drawing.show(view, { boundary: { ...west, lines: [] } }, true);
  const amount = canvas.querySelector(".net-amount");
  // The road bends far from the straight way between the cities.
  assert.ok(Number(amount.getAttribute("y")) > 150);
});

test("an amount never stands where another corridor runs", () => {
  const drawing = createDrawing({ onPick() {}, onOpen() {} });
  const canvas = drawing.root.querySelector("svg");
  Object.assign(canvas, { clientWidth: 800, clientHeight: 500 });
  const names = ["Boston", "York", "Erie"];
  const place = [[700, 250], [500, 250], [100, 250]];
  const path = (...line) => ({ paths: [line], links: 1, capacity: 10, source: "stated" });
  const view = { text: [], unit: "Gb/s", cities: names.map((label, i) => ({ name: label, label, site: node(label), x: place[i][0], y: place[i][1], text: [], delivery: null })),
    sites: names.map((name, city) => ({ name, ref: { kind: "node", id: name }, city, state: "up", text: [], source: "stated" })), routes: [], breaks: [], insets: [], losses: null, demand: null,
    lines: [[0, 1, 0], [0, 2, 1]].map(([a, b, route]) => ({ ends: [a, b], state: "up", capacity: null, text: [], routes: [route] })),
    map: { layout: "map", extent: [0, 0, 800, 500], projection: { equator_y: 250, radius_km: 6371 }, outline: null, routes: [path(700, 250, 500, 250), path(700, 250, 500, 250, 100, 250)] } };
  const boundary = { places: ["Boston"], refs: refs("Boston"), place_count: 1, direction: "out", capacity: quantity(30), load: quantity(30), corridor_count: 2,
    corridors: [{ ends: ["Boston", "York"], refs: refs("Boston", "York"), capacity: quantity(10), load: quantity(10) }, { ends: ["Boston", "Erie"], refs: refs("Boston", "Erie"), capacity: quantity(20), load: quantity(20) }] };
  drawing.show(view, { boundary: { ...boundary, lines: [] } }, true);
  const at = new Map(canvas.querySelectorAll(".net-amount").map(item => [item.textContent, Number(item.getAttribute("x"))]));
  // The road to York is a part of the road to Erie: its amount stands at York, the other one past York.
  assert.ok(Math.abs(at.get("10 of 10") + 25 - 500) < 30);
  assert.ok(at.get("20 of 20") + 50 < 490);
});
