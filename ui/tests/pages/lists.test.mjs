// The lists of what a model has, from the answer of NetLab about its text.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { indexModel, level } from "../../../netlab_ui/static/editing/levels.js";
import { cableName, linksOver, routeAround } from "../../../netlab_ui/static/editing/routes.js";
import { modelView } from "../../../netlab_ui/static/editing/view.js";
import { drawnOf, placeOf } from "../../../netlab_ui/static/map/objects.js";
import { drawingPath } from "../../../netlab_ui/static/map/path.js";
import { matching, objectsOf } from "../../../netlab_ui/static/pages/model/lists.js";
import { drawing } from "./netlab.mjs";

const source = `physical: {West: {attrs.name: "San Jose--Santa Clara"}, East: {}, duct: {ends: [West, East], length: 5}}
network:
  nodes: {w: {location: West}, e: {location: East}, f: {location: East}}
  links: {we: {ends: [w, e], capacity: 100, via: duct}, wf: {ends: [w, f], capacity: 40}}
demands:
  small: {source: w, destination: f, rate: 5}
  mesh: {source: "**", destination: "**", rate: 60, mode: pairwise}
`;

test("every kind of object is listed with what tells it apart", async () => {
  const view = modelView(await drawing(source), new Draft(source)), said = what => objectsOf(view, what).map(one => [one.label, one.note]);
  assert.deepEqual(said("places").sort(), [["East", ""], ["San Jose–Santa Clara", "West"]]);
  assert.deepEqual(said("nodes").sort(), [["e", "East"], ["f", "East"], ["w", "San Jose–Santa Clara"]]);
  assert.deepEqual(said("links").sort(), [["e – w", "100 Gb/s"], ["f – w", "40 Gb/s"]]);
  assert.deepEqual(said("cables"), [["duct", "5 km"]]);
  assert.deepEqual(said("demands/small"), [["San Jose–Santa Clara → East", "5 Gb/s"]]);
  assert.deepEqual(said("demands/mesh"), [["3 nodes → 3 nodes", "60 Gb/s"]]);
});

test("a search finds a link by its name and by an end", async () => {
  const view = modelView(await drawing(source), new Draft(source)), all = objectsOf(view, "links");
  assert.deepEqual(matching(all, "WF").map(one => one.name), ["wf"]);
  assert.equal(matching(all, "e –").length, 1);
  assert.equal(matching(all, " ").length, 2);
});

test("every listed object is drawn at the level that it leads to", async () => {
  const inside = `physical:
  A: {physical: {one: {}, two: {}}}
  B: {}
  in: {ends: [A/one, A/two]}
  x: {ends: [A, B]}
  way: {segments: [x], ends: [A, B]}
network:
  nodes: {a: {location: A/one}, c: {location: A/two}, b: {location: B}}
  links: {ab: {ends: [a, b], capacity: 1, via: way}, ac: {ends: [a, c], capacity: 1, via: in}}
demands: {d: {source: a, destination: b, rate: 1}}
`;
  const view = modelView(await drawing(inside), new Draft(inside)), index = indexModel(view);
  assert.deepEqual(placeOf(index, { kind: "physical", address: "in" }), drawingPath("place", "A"));
  assert.deepEqual(placeOf(index, { kind: "wire", address: view.links.find(link => link.id === "ab").wire }), []);
  assert.deepEqual(["x", "way", "in"].map(id => linksOver(view, id).map(({ link, whole }) => [link.id, whole])), [[["ab", true]], [["ab", true]], [["ac", true]]]);
  for (const what of ["places", "nodes", "links", "cables", "demands/d"]) for (const { label, object } of objectsOf(view, what)) if (object) assert.ok(drawnOf(level(index, placeOf(index, object)), object), `${what}: ${label}`);
});

test("a link over ports inside two routes partly runs over the cables of each", async () => {
  const ports = `physical:
  A: {}
  B: {}
  c: {ends: [A, B]}
  d: {ends: [A, B]}
  r: {segments: [c], ends: [A, B], physical: {p1: {}, p2: {}}}
  s: {segments: [d], ends: [A, B], physical: {p1: {}}}
network:
  nodes: {a: {location: A}, b: {location: B}}
  links: {l: {ends: [a, b], capacity: 1, via: {r/p1: 1, s/p1: 1}}, m: {ends: [a, b], capacity: 1, via: r/p2}}
`;
  const view = modelView(await drawing(ports), new Draft(ports)), said = id => linksOver(view, id).map(one => [one.link.id, one.whole]);
  assert.deepEqual([said("c"), said("d"), said("r"), said("r/p2"), said("none")], [[["l", false], ["m", true]], [["l", false]], [["l", false], ["m", true]], [["m", true]], []]);
});

test("a port is named as a person reads it, and belongs to its route", () => {
  assert.deepEqual(["r/port:a%252Fb%5B1%5D", "100%", "duct"].map(cableName), ["r/port:a/b[1]", "100%", "duct"]);
  const view = { cables: [{ id: "r" }, { id: "r/p" }] };
  assert.deepEqual(["r/p", "r", "A/x"].map(id => routeAround(view, id)?.id ?? null), ["r", null, null]);
});
