// What each level of a drawing shows.
import assert from "node:assert/strict";
import test from "node:test";
import { indexModel, level, opened } from "../../../netlab_ui/static/editing/levels.js";
import { drawingPath, readDrawingPath, writeDrawingPath } from "../../../netlab_ui/static/map/path.js";

const node = (id, place = null) => ({ id, place, lat: null, lon: null });
const link = (a, b) => ({ id: `${a}-${b}`, a, b });
const earthKm = 6371.0088;
const mapGroupChord = 2 * Math.sin(1 / (2 * earthKm));
const view = (nodes, links = [], places = []) => ({ nodes, links, places, holders: [], cables: [], mapGroupChord });
const names = found => found.items.map(item => item.name);

test("places outside, nodes inside, and links that leave stand at the edge", () => {
  const index = indexModel(view([node("MIT", "Boston"), node("BBN", "Boston"), node("RAND", "LA")], [link("MIT", "BBN"), link("BBN", "RAND")],
    [{ id: "Boston", lat: 42, lon: -71, mapPoint: [42, -71] }, { id: "LA", lat: 34, lon: -118, mapPoint: [34, -118] }, { id: "Empty", lat: 0, lon: 0, mapPoint: [0, 0] }]));
  const top = level(index, []);
  assert.deepEqual(names(top), ["Boston", "Empty", "LA"]);
  assert.equal(top.bundles.length, 1);
  assert.ok(top.mappable);
  const inside = level(index, drawingPath("place", "Boston"));
  assert.deepEqual(names(inside), ["BBN", "MIT"]);
  assert.deepEqual([inside.inside, inside.out.length, inside.out[0].name], [1, 1, "LA"]);
});

test("repeated nodes stand as one family and open into its members", () => {
  const index = indexModel(view(Array.from({ length: 100 }, (_, i) => node(`leaf[${i + 1}]`))));
  assert.deepEqual(names(level(index, [])), ["leaf"]);
  assert.equal(level(index, []).items[0].copies, 100);
  const family = drawingPath("node", "leaf");
  assert.equal(level(index, family).items.length, 100);
  assert.deepEqual(level(index, family).items[1].path, drawingPath("node", "leaf[2]"));
});

test("a container that holds one thing opens at once", () => {
  const index = indexModel(view([node("net/core/a", "X"), node("net/core/b", "X")], [], [{ id: "X", lat: 1, lon: 1 }]));
  const place = drawingPath("place", "X");
  assert.deepEqual(opened(index, place), [...place, ...drawingPath("node", "net/core")]);
});

test("a place and a node with a leading > keep their own marks and the link between them", () => {
  const index = indexModel(view([node("C", "X"), node(">X")], [link("C", ">X")], [{ id: "X" }]));
  const top = level(index, []);
  assert.deepEqual(new Set(top.items.map(one => one.kind)), new Set(["node", "place"]));
  assert.equal(top.bundles.length, 1);
  assert.notEqual(top.bundles[0].a.key, top.bundles[0].b.key);
  const path = [...drawingPath("place", "X"), ...drawingPath("node", ">X/~y")];
  assert.deepEqual(readDrawingPath(writeDrawingPath(path)), path);
});

test("a node stands at its own place before that of its holder", () => {
  const places = [{ id: "X", lat: 1, lon: 1 }], holders = [{ id: "site", lat: 5, lon: 5 }];
  const index = indexModel({ ...view([node("site/a", "X"), node("site/b")], [], places), holders });
  assert.deepEqual(index.nodes.map(one => one.spot), [[1, 1], [5, 5]]);
});

test("the position of a group without a place stays the same when its nodes are renamed", () => {
  const degreesPerKm = 180 / (earthKm * Math.PI);
  const index = km => indexModel(view(km.map((distance, i) => ({
    ...node(`site/${"abc"[i]}`), lat: 0, lon: distance * degreesPerKm,
  }))));
  for (const distances of [[0, 0.6, 1.2], [0.6, 1.2, 0]]) {
    const model = index(distances);
    assert.equal(level(model, []).items[0].spot, null);
    assert.ok(level(model, drawingPath("node", "site")).mappable);
  }
  const center = level(index([0, 0.9]), []).items[0].spot;
  assert.deepEqual(center, level(index([0.9, 0]), []).items[0].spot);
  assert.equal(center[0], 0);
  assert.ok(Math.abs(center[1] / degreesPerKm - 0.45) < 1e-12);
});

test("family members in separate cities still split when they span cities or miss a point", () => {
  const member = (number, name, lat) => ({ ...node(`region[${number}]/${name}`), lat, lon: lat === null ? null : 10 });
  for (const [left, right, spots] of [
    [[10, 12], [40, 42], [null, null]],
    [[10, null], [40, 40], [[10, 10], [40, 10]]],
    [[null, null], [40, 40], [null, [40, 10]]],
  ]) {
    const nodes = [...left.map((lat, i) => member(1, "ab"[i], lat)), ...right.map((lat, i) => member(2, "ab"[i], lat))];
    const index = indexModel(view(nodes));
    const top = level(index, []);
    assert.deepEqual(names(top), ["region[1]", "region[2]"]);
    assert.deepEqual(top.items.map(item => item.spot), spots);
    if (left[1] === 12) assert.deepEqual(level(index, drawingPath("node", "region[1]")).items.map(item => item.spot), [[10, 10], [12, 10]]);
  }
});

test("links to a node without a point are counted, because a map cannot draw them", () => {
  const places = [{ id: "X", lat: 1, lon: 1, mapPoint: [1, 1] }, { id: "Y", lat: 5, lon: 5, mapPoint: [5, 5] }, { id: "Z" }];
  const nodes = [node("a", "X"), node("b", "Y"), node("c", "Z"), node("d")];
  const count = links => level(indexModel(view(nodes, links, places)), []).unplaced;
  assert.equal(count([link("a", "b")]), 0);
  assert.equal(count([link("a", "b"), link("a", "c"), link("c", "a"), link("c", "d")]), 3);
});
