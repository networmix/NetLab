// The network that an edit starts from, with the places of its records in the text.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/next/editing/draft.js";
import { emptyAnswer, modelView } from "../../../netlab_ui/static/next/editing/view.js";
import { check, drawing, model } from "./netlab.mjs";

const plain = `physical: {Berlin: {attrs.lat: 52.5, attrs.lon: 13.4, attrs.name: "Berlin--Mitte"}, duct: {ends: [Berlin, Bonn], attrs.kind: cable}, Bonn: {}}
network:
  nodes: {a: {location: Berlin}, leaf: {count: 2}, pod: {blueprint: Pod}}
  links: {up: {ends: [a, leaf], capacity: 10}}
blueprints: {Pod: {nodes: {core: {}}}}
`;
const find = (all, id) => all.find(one => one.id === id);

test("a record that describes one object is told from a family and a blueprint", async () => {
  const view = await check(plain);
  assert.deepEqual(["a", "leaf[1]", "pod/core"].map(id => find(view.nodes, id).own), [true, false, false]);
  assert.equal(find(view.holders, "pod").own, true);
  assert.deepEqual(view.places.map(one => [one.id, one.label, one.own]), [["Berlin", "Berlin--Mitte", true], ["Bonn", null, true]]);
  assert.deepEqual(view.cables.map(one => [one.kind, one.ends, one.own]), [["cable", ["Berlin", "Bonn"], true]]);
  assert.deepEqual(view.links.map(one => one.own), [false, false]);
});

test("an object is found in the step of a recipe that adds it, and what other steps make has no place", async () => {
  const answer = await drawing(plain), indented = plain.replace(/^/gm, "      ").trimEnd();
  const added = new Draft(`recipe:\n  - sites: {}\n  - add:\n${indented.replace(", leaf: {count: 2}", "")}\n`);
  const view = modelView(answer, added);
  assert.deepEqual([find(view.nodes, "a").path, find(view.nodes, "a").line, find(view.nodes, "a").own], [["network", "nodes", "a"], 6, true]);
  assert.deepEqual([find(view.nodes, "leaf[1]").path, find(view.nodes, "leaf[1]").own], [null, false]);
});

test("a record of a library is not in the text", async () => {
  const text = model("sites"), answer = await drawing(text), view = modelView({ ...answer, source: "another.yaml" }, new Draft(text));
  assert.ok(view.nodes.length && [...view.nodes, ...view.links].every(one => one.path === null && !one.own));
});

test("a model without a network can be drawn on", () => {
  const view = modelView(emptyAnswer(), new Draft(""));
  assert.deepEqual([view.nodes, view.links, view.domains, view.rows, view.stated.rate], [[], [], [], [], null]);
});
