import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { findPlaces, readCities } from "../../../netlab_ui/static/map/cities.js";
import { arcOf, onMap, outline, partsOf, project, readLand, sideOf, unproject } from "../../../netlab_ui/static/map/geo.js";
import { coloring } from "../../../netlab_ui/static/map/layers.js";
import { wireKey } from "../../../netlab_ui/static/map/network.js";
import { readState } from "../../../netlab_ui/static/map/state.js";

test("the Run map defaults to saved utilization when a direction has a share", () => {
  const network = { nodes: [{ asn: 1 }, { asn: 2 }], links: [] };
  const loads = [{ utilization: [{ share: null }, { share: 0 }] }];
  assert.equal(coloring(network, null, undefined).id, "as");
  assert.equal(coloring(network, null, undefined, "utilization"), null);
  assert.equal(coloring(network, { loads: [] }, undefined, "utilization"), null);
  assert.equal(coloring(network, { loads }, undefined, "utilization").id, "utilization");
  assert.equal(coloring(network, { loads }, "as", "utilization").id, "as");
});

test("the map has a missing traffic key when a destination lost traffic", () => {
  const network = { units: { rate: "Gb/s" } };
  const received = { node: "A", offered: 2, delivered: 2, loss_share: 0 };
  assert.equal(readState(null, network).shows.missing, false);
  assert.equal(readState({ nodes: [received] }, network).shows.missing, false);
  assert.equal(readState({ nodes: [{ ...received, delivered: 1, loss_share: 0.5 }] }, network).shows.missing, true);
});

test("equal partial failures share a Run map label only at the same down leaves", () => {
  const link = (a, b) => ({ a, b, id: "wire", key: wireKey(["wire", a, b]) });
  const bundle = (end, leaf) => ({
    a: { key: end, name: end, nodes: [{ id: end }] },
    b: { key: "S", name: "S", nodes: [{ id: "S1" }, { id: "S2" }, { id: "S3" }] },
    links: [link(end, leaf), link(end, "S3")],
  });
  const left = bundle("A", "S1"), right = bundle("B", "S1"), other = bundle("C", "S2");
  const network = { units: { rate: "Gb/s" }, links: [...left.links, ...right.links, ...other.links] };
  const moment = { down: { nodes: ["S1", "S2"], wires: [["wire", "A", "S1"], ["wire", "B", "S1"], ["wire", "C", "S2"]] } };
  const summary = readState(moment, network, true);
  const labels = [left, right, other].map(candidate => summary.bundle(candidate));
  assert.equal(labels[0].countGroup, labels[1].countGroup);
  assert.notEqual(labels[0].countGroup, labels[2].countGroup);
  assert.ok(labels.every(({ said }) => said.includes("1 of 2 failed")));
  assert.equal(readState({ down: { wires: moment.down.wires } }, network, true).bundle(left).countGroup, undefined);
});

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

test("a line follows the shortest way over the ground", () => {
  const arc = arcOf(york, london), [, highest] = project([53, 0]);
  assert.deepEqual([arc[0], arc.at(-1)], [project(york), project(london)]);
  assert.ok(Math.min(...arc.map(point => point[1])) < highest);  // It passes north of both cities.
  const equator = arcOf([0, 10], [0, 30]);
  assert.ok(equator.every(([, y]) => Math.abs(y - 500) < 1e-9));
  assert.deepEqual(arcOf(york, york), [project(york), project(york)]);
  assert.ok(arcOf([0, 0], [0, 180]).flat().every(Number.isFinite));
});

test("a line over the date line goes on from the other side of the map", () => {
  const arc = arcOf(tokyo, oakland), parts = partsOf(arc, 0);
  assert.ok(arc.at(-1)[0] > 1000);
  assert.equal(parts.length, 2);
  assert.equal(parts[0].at(-1)[0], 1000);
  assert.deepEqual(parts[1][0], [0, parts[0].at(-1)[1]]);
  assert.ok(Math.abs(parts[1].at(-1)[0] - project(oakland)[0]) < 1e-9);
  assert.equal(partsOf(arc, sideOf([tokyo, oakland])).length, 1);
  assert.deepEqual(partsOf(arcOf(oakland, tokyo), 0).map(part => part[0][0] > part.at(-1)[0]), [true, true]);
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

const places = readCities(JSON.parse(readFileSync(new URL("../../../netlab_ui/static/map/cities.json", import.meta.url), "utf8")));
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

test("a city with the whole name comes before a larger one whose name goes on", () => {
  const data = readCities({ cities: [["Santa Bárbara d'Oeste", "BR", -22.8, -47.4, 183000], ["Santa Barbara", "California", 34.4, -119.7, 92000]], airports: [] });
  assert.deepEqual(findPlaces(data, "santa barbara").map(one => one.area), ["California", "BR"]);
  assert.deepEqual(findPlaces(data, "santa b").map(one => one.area), ["BR", "California"]);
  assert.deepEqual(findPlaces(data, "santa barbara", 1).map(one => one.area), ["California"]);
});
