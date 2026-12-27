// A pasted list of links becomes the text of a model, with a place for the nodes that stand together.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/next/editing/draft.js";
import { listed, modelText } from "../../../netlab_ui/static/next/editing/list.js";

const at = (lat, lon) => ({ attrs: { lat, lon } });
const cities = [["Boston", 42.36, -71.06, 650000], ["Cambridge", 42.37, -71.1, 118000], ["Cleveland", 41.5, -81.69, 390000]]
  .map(([name, lat, lon, people]) => ({ name, lat, lon, people }));
const document = { units: { rate: "Gb/s" }, network: {
  nodes: { MIT: at(42.36, -71.09), BBN: at(42.39, -71.15), CASE: at(41.5, -81.6), Raft: at(30, -40), Away: {} },
  links: { "link-1": { ends: ["MIT", "BBN"] }, "link-2": { ends: ["MIT", "CASE"], capacity: 10 }, "link-3": { ends: ["CASE", "MIT"] } } } };
const counts = { nodes: 5, links: 3, missing: { coordinates: 1, capacity: 2 } };
const answer = { document, counts, places: [{ nodes: ["BBN", "MIT"], center: [42.3750123456, -71.12000001] }, { nodes: ["CASE"], center: [41.5, -81.6] }, { nodes: ["Raft"], center: [30, -40] }] };

test("a place has the name of the largest city there", () => {
  const { places, nodes, links, without } = listed(answer, { cities });
  assert.deepEqual(places.map(one => [one.name, one.nodes]), [["Boston", ["BBN", "MIT"]], ["Cleveland", ["CASE"]], ["Raft-site", ["Raft"]]]);
  assert.deepEqual([nodes, links, without], [5, 3, { capacity: 2, coordinates: 1 }]);
  const apart = [{ nodes: ["BBN"], center: [42.39, -71.15] }, { nodes: ["MIT"], center: [42.36, -71.09] }, ...answer.places.slice(1)];
  assert.deepEqual(listed({ ...answer, places: apart }, { cities }).places.map(one => one.name), ["Boston", "Boston-2", "Cleveland", "Raft-site"]);
});

test("without the list of cities a place is named after its first node", () => {
  assert.deepEqual(listed(answer, { cities: [] }).places.map(one => one.name), ["BBN-site", "CASE-site", "Raft-site"]);
});

test("the text has every node and link, and the capacity that a person gave to the links without one", () => {
  const text = modelText(answer, { cities, capacity: 50 }), draft = new Draft(text);
  assert.deepEqual(draft.value(["physical", "Boston"]), { "attrs.lat": 42.3750123456, "attrs.lon": -71.12000001 });
  assert.deepEqual(draft.value(["network", "nodes"]), { MIT: { location: "Boston" }, BBN: { location: "Boston" }, CASE: { location: "Cleveland" }, Raft: { location: "Raft-site" }, Away: {} });
  assert.deepEqual(draft.value(["network", "links"]), {
    "mit-bbn": { ends: ["MIT", "BBN"], capacity: 50 }, "mit-case": { ends: ["MIT", "CASE"], capacity: 10 }, "case-mit": { ends: ["CASE", "MIT"], capacity: 50 } });
  assert.deepEqual(draft.value(["units"]), { rate: "Gb/s" });
});

test("a unit can be chosen when the list has no capacity of its own", () => {
  const none = { ...document, network: { ...document.network, links: { "link-1": { ends: ["MIT", "BBN"] } } } };
  assert.deepEqual(new Draft(modelText({ document: none, counts: { nodes: 5, links: 1, missing: { coordinates: 1, capacity: 1 } }, places: [] }, { cities, capacity: 50, unit: "kb/s" })).value(["units"]), { rate: "kb/s" });
  assert.deepEqual(new Draft(modelText(answer, { cities, capacity: 50, unit: "kb/s" })).value(["units"]), { rate: "Gb/s" });
});

test("two links between the same nodes keep names of their own", () => {
  const twice = { units: {}, network: { nodes: { A: {}, B: {} }, links: { "link-1": { ends: ["A", "B"], capacity: 1 }, "link-2": { ends: ["A", "B"], capacity: 2 } } } };
  assert.deepEqual(Object.keys(new Draft(modelText({ document: twice, counts: { nodes: 2, links: 2, missing: { coordinates: 2, capacity: 0 } }, places: [] }, { cities: [] })).value(["network", "links"])), ["a-b", "a-b-2"]);
});

test("a place whose nodes have no middle on the globe gets no coordinates", () => {
  const poles = { units: {}, network: { nodes: { N: at(90, 0), S: at(-90, 0) }, links: { "link-1": { ends: ["N", "S"], capacity: 1 } } } };
  assert.deepEqual(new Draft(modelText({ document: poles, counts: { nodes: 2, links: 1, missing: { coordinates: 0, capacity: 0 } }, places: [{ nodes: ["N", "S"], center: null }] }, { cities })).value(["physical"]), { "N-site": {} });
});
