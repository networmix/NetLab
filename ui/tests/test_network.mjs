// Where the drawing of a network puts things: node --test ui/tests/test_network.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { quantityText } from "../../netlab_ui/static/quantity.js";
import { placeLabels, planes } from "../../netlab_ui/static/network-layout.js";

test("a place stands above itself on both planes", () => {
  const { links, routes } = planes(880, 560, true);
  for (const point of [{ x: 0, y: 0 }, { x: 500, y: 300 }]) {
    assert.equal(links.at(point).x, routes.at(point).x);
    assert.ok(links.at(point).y < routes.at(point).y);
  }
});

test("names never cover each other or a mark", () => {
  const labels = Array.from({ length: 8 }, (_, i) => ({ x: 100 + 4 * i, y: 50, reach: 3, label: "a long name" }));
  const shown = placeLabels(labels, 300, 100);
  assert.equal(shown[0].x, 100);
  assert.ok(shown.length < labels.length);
  const boxes = [...shown.map(({ left, base }) => [left, base - 10, left + 60, base + 3]),
    ...labels.map(({ x, y }) => [x - 3, y - 3, x + 3, y + 3])];
  shown.forEach((_, i) => boxes.forEach((box, k) => assert.ok(i === k ||
    boxes[i][0] >= box[2] || box[0] >= boxes[i][2] || boxes[i][1] >= box[3] || box[1] >= boxes[i][3])));
});

test("a share reads 100% only if its exact fraction is one", () => {
  const share = (exact, approx) => quantityText({ exact, approx, unit: null }, "percent");
  const huge = 2n ** 54n;
  assert.equal(share(`${huge - 1n}/${huge}`, 1), ">99.999999%");
  assert.equal(share(`${huge + 1n}/${huge}`, 1), ">100%");
  assert.equal(share("1/1", 1), "100%");
  assert.equal(share("0/1", 0), "0%");
  assert.equal(share("1/100000", 1e-5), "0.001%");
  assert.equal(share("17/20", 0.85), "85.0%");
  assert.equal(share(null, 0.99999), "99.999%");
});
