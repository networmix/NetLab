// Where the drawing of a network puts things: node --test ui/tests/test_network.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { loadText, routeText } from "../../netlab_ui/static/network-drawing.js";
import { distinctTexts, quantityText } from "../../netlab_ui/static/quantity.js";
import { insetSize, joint, layoutNetwork, placeInsets, placeLabels, planes, scaleBar, standInRows, stretch } from "../../netlab_ui/static/network-layout.js";

const still = { x: 0, y: 0, scale: 1 };

test("rows stand one above another from the bottom, networks side by side", () => {
  const things = [{ network: 0, row: 0 }, { network: 0, row: 0 }, { network: 0, row: 1 }, { network: 1, row: 0 }];
  const [a, b, up, other] = standInRows(things, [0, 0, 400, 100]);
  assert.equal(a.y, 100);
  assert.equal(b.y, 100);
  assert.equal(up.y, 0);
  assert.ok(a.x < b.x && b.x < other.x);
  assert.equal(up.x, (a.x + b.x) / 2);
});

test("things without rows stand apart from each other", () => {
  const points = standInRows([0, 1, 2].map(() => ({ network: 0, row: null })), [0, 0, 100, 100]);
  assert.equal(new Set(points.map(({ x, y }) => `${x.toFixed(3)} ${y.toFixed(3)}`)).size, 3);
});

test("a site of a city stands at the city, and one without a place below the map", () => {
  const view = {
    map: { layout: "map", extent: [0, 0, 100, 50] },
    cities: [{ x: 0, y: 0, label: "A" }, { x: 100, y: 50, label: "B" }],
    sites: [{ city: 0, state: "up", ref: 1, name: "a1" }, { city: 0, state: "down", ref: 2, name: "a2" },
      { city: 1, state: "up", ref: 3, name: "b" }, { city: null, state: "up", ref: 4, name: "loose" }],
  };
  const { marks, points, place } = layoutNetwork(view, 400, 300, still);
  assert.equal(points[0], points[1]);
  assert.equal(points[0].state, "reduced");
  assert.equal(marks.length, 3);
  assert.ok(points[3].y > points[2].y);
  assert.ok(Math.abs(points[2].x - points[0].x - 100 * place.perKm) < 1e-9);
});

test("a place stands above itself on both planes", () => {
  const { links, routes } = planes(880, 560, true);
  for (const point of [{ x: 0, y: 0 }, { x: 500, y: 300 }]) {
    assert.equal(links.at(point).x, routes.at(point).x);
    assert.ok(links.at(point).y < routes.at(point).y);
  }
});

test("opened places keep inside the window and off each other", () => {
  const insets = [{ x: 390, y: 20 }, { x: 380, y: 30 }].map(at => ({ ...at, title: "Boston · 3 links, 1 down", width: 118, height: 118 }));
  const [a, b] = placeInsets(insets, [], 400, 400, []);
  for (const { left, top } of [a, b]) assert.ok(left >= 0 && top >= 0 && left + 118 <= 400 && top + 118 <= 400);
  assert.ok(Math.abs(a.left - b.left) >= 118 || Math.abs(a.top - b.top) >= 118);
  assert.deepEqual(placeInsets(insets.slice(1), [], 100, 100, []), [null]);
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

test("small things have words of their own", () => {
  assert.deepEqual([joint(["up"]), joint(["up", "down"]), joint(["down", "down"])], ["up", "reduced", "down"]);
  assert.equal(scaleBar(1, 120).text, "100 km");
  assert.equal(scaleBar(200, 120).text, "500 m");
  assert.equal(scaleBar(2_060_000, 110).text, "5 cm");
  assert.equal(scaleBar(206_000_000, 110).text, "0.5 mm");
  assert.equal(insetSize({ parts: [{ network: 0, row: 0 }] }).round, true);
});

test("a km looks longer nearer to a pole", () => {
  const radius_km = 6371.0088, equator_y = 5000;
  const projection = { radius_km, equator_y };
  assert.equal(stretch(projection, equator_y), 1);
  // At 60° north or south the scale doubles.
  const offset = radius_km * Math.asinh(Math.sqrt(3));
  assert.ok(Math.abs(stretch(projection, equator_y - offset) - 2) < 1e-9);
  assert.ok(Math.abs(stretch(projection, equator_y + offset) - 2) < 1e-9);
});

test("a route says what it carries and what of it is down", () => {
  const view = { unit: "Gb/s", map: { routes: [{ links: 1, capacity: 800 }, { links: 12, capacity: 70400 }] },
    routes: [{ route: 1, text: "12 links, 2 down", down: 1200 }] };
  assert.deepEqual(routeText(view, 0), ["1 link", "capacity 800 Gb/s"]);
  assert.deepEqual(routeText(view, 1), ["12 links, 2 down", "capacity 70\u202f400 Gb/s, 1\u202f200 Gb/s of it down"]);
  // A campaign has given a link of the first route another capacity.
  assert.deepEqual(routeText({ ...view, route_capacities: { 0: 3200 } }, 0), ["1 link", "capacity 3\u202f200 Gb/s"]);
});

test("a load stands beside the capacity left, and beside the whole one if a failure took some", () => {
  const rate = approx => ({ exact: `${approx}/1`, approx, unit: "Gb/s" });
  const reading = (load, capacity, configured, physical = capacity) => ({ load: rate(load), capacity: rate(capacity), physical: rate(physical), configured: rate(configured),
    utilization: capacity ? { exact: load === capacity ? "1/1" : `${load}/${capacity}`, approx: load / capacity, unit: null } : null });
  assert.equal(loadText(reading(20, 20, 41)), "fullest link: 20 of 20 Gb/s (100%), 41 Gb/s configured");
  assert.equal(loadText(reading(10, 40, 40)), "fullest link: 10 of 40 Gb/s (25.00%)");
  assert.equal(loadText(reading(0, 0, 40)), "link load: unavailable, no capacity left");
  assert.equal(loadText(reading(0, 0, 41, 20)), "link load: unavailable, closed to traffic, 20 Gb/s physically left");
  // The two capacities round to one text, so they get the decimals that tell them apart.
  const near = { ...reading(500, 1000, 1000), configured: { exact: "4001/4", approx: 1000.25, unit: "Gb/s" } };
  assert.equal(loadText(near), "fullest link: 500 of 1\u202f000 Gb/s (50.00%), 1\u202f000.3 Gb/s configured");
});

test("a share reads 100% only if its exact fraction is one", () => {
  const share = (exact, approx) => quantityText({ exact, approx, unit: null }, "percent");
  const huge = 2n ** 54n;
  assert.equal(share(`${huge - 1n}/${huge}`, 1), ">99.99%");
  assert.equal(share(`${huge + 1n}/${huge}`, 1), ">100%");
  assert.equal(share("1/1", 1), "100%");
  assert.equal(share("0/1", 0), "0%");
  assert.equal(share("1/100000", 1e-5), "<0.01%");
  assert.equal(share("17/20", 0.85), "85.00%");
  assert.equal(share(null, 0.99999), ">99.99%");
  const amount = exact => ({ exact: `${exact}/1`, approx: Number(exact), unit: "Gb/s" });
  assert.deepEqual(distinctTexts(amount(huge), amount(huge + 1n)), ["18\u202f014\u202f398\u202f509\u202f481\u202f984", "18\u202f014\u202f398\u202f509\u202f481\u202f985"]);
  assert.deepEqual(distinctTexts(amount(5n), amount(5n)), ["5", "5"]);
  // 7.99999 has four digits as 8.000, which reads as the 8 beside it.
  const near = { exact: "799999/100000", approx: 7.99999, unit: "Gb/s" };
  assert.deepEqual(distinctTexts(near, amount(8n), amount(2n)), ["7.99999", "8", "2"]);
});
