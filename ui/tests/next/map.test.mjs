import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { findPlaces, readCities } from "../../../netlab_ui/static/next/map/cities.js";
import { onMap, outline, partsOf, project, readLand, sideOf, unproject } from "../../../netlab_ui/static/next/map/geo.js";

const tokyo = [35.7, 139.7], oakland = [37.7, -122.4], york = [40.7, -74], london = [51.5, 0], sydney = [-33.9, 151.2];
const xs = spots => { const side = sideOf(spots); return spots.map(spot => onMap(project(spot)[0], side)); };

test("the map begins at the date line unless a network lies across it", () => {
  assert.equal(sideOf([]), 0);
  assert.equal(sideOf([tokyo]), 0);
  assert.equal(sideOf([oakland, york, london]), 0);
  const [t, o, s] = xs([tokyo, oakland, sydney]);
  assert.ok(t < s && s < o && o - t < 300);
});

test("a place keeps its coordinates on a map that begins elsewhere", () => {
  const side = sideOf([tokyo, oakland]), [x, y] = project(oakland);
  const [lat, lon] = unproject([onMap(x, side), y]);
  assert.ok(Math.abs(lat - 37.7) < 1e-9 && Math.abs(lon + 122.4) < 1e-9);
});

test("a line takes the shorter way over the side of the map", () => {
  assert.deepEqual(partsOf([100, 0], [500, 10], 0, 1000), [[100, 0, 500, 10]]);
  assert.deepEqual(partsOf([100, 0], [900, 20], 0, 1000), [[100, 0, 0, 10], [1000, 10, 900, 20]]);
  assert.deepEqual(partsOf([900, 20], [100, 0], 0, 1000), [[900, 20, 1000, 10], [0, 10, 100, 0]]);
});

test("the outline shows the land in the window, with less detail from afar", () => {
  const square = [[0, 0, 255], [1, 0.02, 1], [10, 0, 200], [10, 10, 200], [0, 10, 200], [0, 0, 255]];
  const data = readLand({ detail: { smallest: 0.25, step: 1 / 8 }, land: [square, [[100, 10, 255], [120, 10, 255], [120, 30, 255], [100, 10, 255]]], states: [[[2, 2, 255], [8, 8, 255]]], rings: [[0], [~1]] });
  const [x, y] = project([5, 5]), points = path => path.match(/[\d.-]+ [\d.-]+/g).length;
  const near = outline(data, { x, y, scale: 20 }, 800, 600), far = outline(data, { x, y, scale: 1 }, 100, 100), fine = outline(data, { x, y, scale: 600 }, 20000, 20000);
  assert.equal(near.land.match(/M/g).length, 1);  // The other land lies outside of the window.
  assert.equal(near.states.match(/M/g).length, 1);
  assert.equal(points(far.land), 5);
  assert.equal(points(fine.land), 6);
});

const places = readCities(JSON.parse(readFileSync(new URL("../../../netlab_ui/static/next/map/cities.json", import.meta.url), "utf8")));
const found = typed => findPlaces(places, typed).map(one => one.code ?? one.name);

test("a city is found by the beginning of its name, the largest one first", () => {
  assert.equal(found("los")[0], "Los Angeles");
  assert.equal(found("new y")[0], "New York City");
  assert.equal(found("São P")[0], found("sao p")[0]);
  assert.deepEqual(found("  "), []);
  assert.deepEqual(found("no such city"), []);
  assert.equal(findPlaces(places, "san").filter(one => !one.code).length, 6);
});

test("a code in capitals is an airport first", () => {
  assert.equal(found("LOS")[0], "los");
  assert.equal(found("sfo").at(-1), "sfo");
  const [airport] = findPlaces(places, "SFO");
  assert.equal(airport.city, "San Francisco");
  assert.ok(Math.abs(airport.lat - 37.6) < 0.1);
});
