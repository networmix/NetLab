// Where the open card goes on after its own object got another name.
import assert from "node:assert/strict";
import test from "node:test";
import { indexModel, level } from "../../../netlab_ui/static/editing/levels.js";
import { drawingPath, samePath } from "../../../netlab_ui/static/map/path.js";
import { renamed } from "../../../netlab_ui/static/pages/model/card.js";

const itemsOf = (nodes, at = []) => level(indexModel({ nodes: nodes.map(([id, place = null]) => ({ id, place, lat: null, lon: null })), places: [], holders: [], links: [], cables: [], mapGroupChord: 0 }), at).items;

test("a renamed place, node or family is found in the new drawing, and nothing else is", () => {
  const boston = drawingPath("place", "Boston"), found = (before, name, after) => after.filter(one => samePath(one.path, renamed(before, name))).map(one => one.name);
  const hub = itemsOf([["MIT", "Boston"], ["BBN", "Boston"]], boston).find(one => one.name === "MIT");
  assert.deepEqual(found(hub, "Hub", itemsOf([["Hub", "Boston"], ["BBN", "Boston"]], boston)), ["Hub"]);
  assert.deepEqual(found(hub, "Hub", itemsOf([["Other", "Boston"], ["BBN", "Boston"]], boston)), []);
  const [place] = itemsOf([["a", "Boston"], ["b", "Boston"], ["c", "Paris"], ["d", "Paris"]]);
  assert.deepEqual([place.kind, place.name], ["place", "Boston"]);
  assert.deepEqual(found(place, "Room", itemsOf([["a", "Room"], ["b", "Room"], ["Room", null], ["c", "Paris"], ["d", "Paris"]]).filter(one => one.kind === "place")), ["Room"]);
  assert.equal(samePath(renamed(place, "Room"), drawingPath("node", "Room")), false, "a node can have the name of a place");
  const family = itemsOf([["leaf[1]"], ["leaf[2]"], ["x"]]).find(one => one.copies === 2);
  assert.deepEqual(found(family, "spine", itemsOf([["spine[1]"], ["spine[2]"], ["x"]])), ["spine"]);
});
