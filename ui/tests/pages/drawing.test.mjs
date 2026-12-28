// Where the marks of a drawing stand, and what brings a line between near marks into sight.
import assert from "node:assert/strict";
import test from "node:test";
import { cameraFor, clearOf } from "../../../netlab_ui/static/map/geo.js";
import { arrange } from "../../../netlab_ui/static/map/layout.js";

const items = names => names.map(name => ({ key: name, name, label: name })), between = pairs => pairs.map(([a, b]) => ({ a: { key: a }, b: { key: b } }));
const names = ["a", "b", "c", "d", "e", "f", "g", "h"], star = names.slice(1).map(name => ["a", name]);

test("the nodes of a diagram never lie on each other", () => {
  for (const [width, height] of [[356, 202], [356, 120], [800, 393], [200, 100], [200, 0], [200, 1], [200, 2]]) {
    const { spots, height: whole } = arrange(items(names), between(star), [], width, height), all = [...spots.values()];
    assert.ok(whole >= height);
    all.forEach((a, i) => {
      assert.ok(a.y >= a.height / 2 && a.y <= whole - a.height / 2, "inside the drawing");
      for (const b of all.slice(0, i)) assert.ok(Math.abs(a.x - b.x) >= (a.width + b.width) / 2 + 7 || Math.abs(a.y - b.y) >= a.height + 8, `${width} × ${height}`);
    });
  }
});

test("sixty nodes with long names around one node stand apart in every window", () => {
  const long = Array.from({ length: 60 }, (_, i) => `equipment-cross-section-long-name-${String(i).padStart(4, "0")}`), lap = (a, b) => Math.abs(a.x - b.x) < (a.width + b.width) / 2 && Math.abs(a.y - b.y) < (a.height + b.height) / 2;
  for (const pairs of [long.slice(1).map(name => [long[0], name]), long.slice(1).map((name, i) => [long[i], name]), []]) for (const [width, height] of [[356, 250], [372, 600], [800, 393], [214, 200]]) {
    const { grid, spots, height: whole } = arrange(items(long), between(pairs), [], width, height), all = [...spots.values()];
    assert.deepEqual([grid, all.length], [false, 60], "the diagram with its links");
    assert.equal(all.flatMap((a, i) => all.slice(0, i).filter(b => lap(a, b))).length, 0, `${width} × ${height}`);
    assert.ok(all.every(a => a.x - a.width / 2 >= 11.9 && a.x + a.width / 2 <= width - 11.9 && a.y - a.height / 2 >= 0 && a.y + a.height / 2 <= whole), "inside the drawing");
    assert.ok(whole <= Math.max(height, 60 * 62), "not higher than a list");
  }
});

test("a diagram with enough room keeps the height of its window", () => {
  assert.equal(arrange(items(names), between(star), [], 800, 393).height, 393);
});

test("a narrow diagram leaves room for external labels at both ends", () => {
  const nodes = items(["Lincoln", "MIT", "HARVARD", "BBN", "BBN-2"]);
  const out = nodes.map(item => ({ item }));
  const links = between([["Lincoln", "MIT"], ["MIT", "HARVARD"], ["HARVARD", "BBN"], ["BBN", "BBN-2"]]);
  for (const height of [90, 300, 385]) {
    const diagram = arrange(nodes, links, out, 372, height);
    for (const spot of diagram.spots.values()) {
      assert.ok(spot.y - spot.height / 2 >= 45, "the top label fits above the box");
      assert.ok(diagram.height - spot.y - spot.height / 2 >= 45, "the bottom label fits below the box");
    }
  }
});

test("a map moves to what is chosen only when it cannot be seen", () => {
  const camera = { x: 100, y: 100, scale: 2 }, seen = (next, [x, y]) => [(x - next.x) * next.scale + 400, (y - next.y) * next.scale + 200];
  assert.equal(cameraFor(camera, [[110, 90]], 800, 400), camera, "a mark in the window");
  assert.equal(cameraFor(camera, [[90, 90], [130, 90]], 800, 400), camera, "a line with room between its ends");
  const moved = cameraFor(camera, [[400, 100]], 800, 400);
  assert.deepEqual([moved.scale, seen(moved, [400, 100])], [2, [740, 200]], "a mark outside comes in by the shortest way");
  const near = [[100, 100], [100.3, 100.4]], closer = cameraFor(camera, near, 800, 400), [a, b] = near.map(point => seen(closer, point));
  assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1]) > 63.9, "near ends come apart");
  assert.deepEqual([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2].map(Math.round), [400, 200]);
  const wide = cameraFor({ ...camera, scale: 5 }, [[0, 100], [500, 100]], 800, 400);
  assert.deepEqual([seen(wide, [0, 100])[0], seen(wide, [500, 100])[0]].map(Math.round), [60, 740], "both ends of a long line");
  assert.equal(cameraFor(camera, [[100, 100], [100, 100]], 800, 400), camera, "ends at one point stay together");
});

test("marks move away from the buttons at the bottom right", () => {
  const boxes = [[600, 330, 790, 390]], at = (x, y) => ({ x, y, reach: 10 });
  assert.deepEqual(clearOf([at(100, 100), at(620, 200)], boxes, 800, 400), [0, 0], "nothing is covered");
  assert.deepEqual(clearOf([at(700, 350)], boxes, 800, 400), [0, -34], "up is the shorter way");
  assert.deepEqual(clearOf([at(610, 380)], boxes, 800, 400), [-24, 0], "to the left is the shorter way");
  assert.deepEqual(clearOf([at(700, 350), at(300, 20)], boxes, 800, 400), [-114, 0], "a mark at the top stays in the window");
  assert.deepEqual(clearOf([at(900, 350)], boxes, 800, 400), [0, 0], "a mark outside the window does not move the map");
});
