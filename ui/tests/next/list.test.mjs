// A pasted list of links becomes the text of a model, with a place for the nodes that stand together.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/next/editing/draft.js";
import { formatOf, listed, modelText } from "../../../netlab_ui/static/next/editing/list.js";

const at = (lat, lon) => ({ attrs: { lat, lon } });
const cities = [["Boston", 42.36, -71.06, 650000], ["Cambridge", 42.37, -71.1, 118000], ["Cleveland", 41.5, -81.69, 390000]]
  .map(([name, lat, lon, people]) => ({ name, lat, lon, people }));
const document = { units: { rate: "Gb/s" }, network: {
  nodes: { MIT: at(42.36, -71.09), BBN: at(42.39, -71.15), CASE: at(41.5, -81.6), Raft: at(30, -40), Away: {} },
  links: { "link-1": { ends: ["MIT", "BBN"] }, "link-2": { ends: ["MIT", "CASE"], capacity: 10 }, "link-3": { ends: ["CASE", "MIT"] } } } };

test("nodes that stand near each other share a place with the name of the largest city there", () => {
  const { places, nodes, links, without } = listed(document, { near: 30, cities });
  assert.deepEqual(places.map(one => [one.name, one.nodes]), [["Boston", ["MIT", "BBN"]], ["Cleveland", ["CASE"]], ["Raft-site", ["Raft"]]]);
  assert.deepEqual([nodes, links, without], [5, 3, { capacity: 2, coordinates: 1 }]);
  assert.deepEqual(listed(document, { near: 1, cities }).places.map(one => one.name), ["Boston", "Boston-2", "Cleveland", "Raft-site"]);
});

test("without the list of cities a place is named after its first node", () => {
  assert.deepEqual(listed(document, { near: 30, cities: [] }).places.map(one => one.name), ["MIT-site", "CASE-site", "Raft-site"]);
});

test("the text has every node and link, and the capacity that a person gave to the links without one", () => {
  const text = modelText(document, { near: 30, cities, capacity: 50 }), draft = new Draft(text);
  assert.deepEqual(draft.value(["physical", "Boston"]), { "attrs.lat": 42.375, "attrs.lon": -71.12 });
  assert.deepEqual(draft.value(["network", "nodes"]), { MIT: { location: "Boston" }, BBN: { location: "Boston" }, CASE: { location: "Cleveland" }, Raft: { location: "Raft-site" }, Away: {} });
  assert.deepEqual(draft.value(["network", "links"]), {
    "mit-bbn": { ends: ["MIT", "BBN"], capacity: 50 }, "mit-case": { ends: ["MIT", "CASE"], capacity: 10 }, "case-mit": { ends: ["CASE", "MIT"], capacity: 50 } });
  assert.deepEqual(draft.value(["units"]), { rate: "Gb/s" });
});

test("a unit can be chosen when the list has no capacity of its own", () => {
  const none = { ...document, network: { ...document.network, links: { "link-1": { ends: ["MIT", "BBN"] } } } };
  assert.deepEqual(new Draft(modelText(none, { near: 0, cities, capacity: 50, unit: "kb/s" })).value(["units"]), { rate: "kb/s" });
  assert.deepEqual(new Draft(modelText(document, { near: 0, cities, capacity: 50, unit: "kb/s" })).value(["units"]), { rate: "Gb/s" });
});

test("two links between the same nodes keep names of their own", () => {
  const twice = { units: {}, network: { nodes: { A: {}, B: {} }, links: { "link-1": { ends: ["A", "B"], capacity: 1 }, "link-2": { ends: ["A", "B"], capacity: 2 } } } };
  assert.deepEqual(Object.keys(new Draft(modelText(twice, { near: 0, cities: [] })).value(["network", "links"])), ["a-b", "a-b-2"]);
});

test("the format of a list is seen from its text", () => {
  assert.equal(formatOf("# a comment, with a comma\n\nA B 10\n"), "text");
  assert.equal(formatOf("\nsource,target,capacity\nA,B,10"), "csv");
  assert.equal(formatOf("Creator \"x, y\"\ngraph [\n node [ id 1 ]\n]"), "gml");
});
