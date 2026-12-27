// How the pages of the results write numbers, and what their addresses mean.
import assert from "node:assert/strict";
import { test } from "node:test";

import { exactNumber, percent, ticks, volume } from "../../../netlab_ui/static/next/metrics/values.js";
import { up } from "../../../netlab_ui/static/next/pages/case/page.js";
import { demandsPanel, leafKey, linksPanel, lossPanel, nodesPanel, readLeaf } from "../../../netlab_ui/static/next/pages/case/panels.js";
import "./document.mjs";

test("a small loss is not zero, and an almost full link is not full", () => {
  assert.deepEqual([0, 1e-9, 0.001, 0.2236, 0.99999, 1, 1.2].map(percent), ["0%", "<0.1%", "0.1%", "22.4%", ">99.9%", "100%", "100%"]);
});

test("a rate over seconds is an amount of data, and over another unit the product is named", () => {
  assert.equal(volume(24, "Gb/s", "s"), "24 Gb");
  assert.equal(volume(24, "Gb/s", "ms"), "24 Gb/s × ms");
});

test("the marks of an axis are round, start at zero and cover its end", () => {
  assert.deepEqual(ticks(0.309, 3), [0, 0.2, 0.4]);
  assert.deepEqual(ticks(12, 7), [0, 2, 4, 6, 8, 10, 12]);
  assert.deepEqual(ticks(0, 5), [0]);
});

test("an exact time is read as a number", () => assert.deepEqual(["12", "1/4", 3].map(exactNumber), [12, 0.25, 3]));

test("a demand is named with its number or by its name alone", () => {
  const rows = [{ leaf: ["all", 7] }, { leaf: ["a:0", 0] }];
  assert.deepEqual(readLeaf(leafKey(["all", 3]), rows), ["all", 3]);
  assert.deepEqual(readLeaf("all", rows), ["all", 7]);
  assert.deepEqual(readLeaf("a:0", rows), ["a:0", 0]);
  assert.deepEqual(readLeaf("dc:pop:2", rows), ["dc:pop", 2]);
  assert.deepEqual(readLeaf("other", rows), ["other", 0]);
});

test("up leaves the link or the node first, and then the case", () => {
  const state = { record: "a.run.json", question: "loss", case: "3", at: "1/3", tab: "nodes", failure_group: "g" };
  assert.deepEqual(up({ ...state, node: "A" }), { page: "case", state });
  assert.deepEqual(up({ ...state, link: "a-b" }), { page: "case", state });
  assert.deepEqual(up(state), { page: "results", state: { record: "a.run.json", question: "loss" } });
});

test("a moment of a run leads back to the run at that time", () => {
  const run = { record: "a.run.json", question: "nights", study: "1", run: "0" }, state = { ...run, at: "1800/1", tab: "nodes", layer: "loss" };
  assert.deepEqual(up(state), { page: "run", state: { ...run, at: "1800/1" } });
  assert.deepEqual(up({ ...state, node: "A" }), { page: "case", state });
  // A word is no time of the run. The event that it belongs to is one.
  assert.deepEqual(up({ ...state, at: "before", event: "3600" }), { page: "run", state: { ...run, at: "3600" } });
  assert.deepEqual(up({ ...state, at: "after" }), { page: "run", state: run });
  assert.deepEqual(up(run), { page: "results", state: { record: "a.run.json", question: "nights", study: "1" } });
});

const parts = { units: { rate: "Gb/s", time: "s" }, network: { nodes: [{ address: "A" }, { address: "B" }] }, words: [], link: change => JSON.stringify(change), find: () => "", leaves: false };
const shown = nodes => nodes.map(one => one.textContent ?? String(one)).join("|");

test("a part of a case that the run did not record says so and claims no loss", () => {
  const moment = { demands: null, nodes: null, places: null, loads: null, down: { wires: [], nodes: [], physical: [] } }, course = { flows: null, routes: true };
  assert.equal(shown(lossPanel({ ...parts, moment, course })), "Lost traffic is not recorded");
  assert.match(shown(lossPanel({ ...parts, moment: { ...moment, demands: { rows: [], found: 0, total: 0 } }, course })), /^Nothing is lost$/);
  assert.equal(shown(demandsPanel({ ...parts, moment, course })), "Recovery times are not recorded");
  // Every node still leads to its forwarding table.
  const nodes = shown(nodesPanel({ ...parts, moment, course }));
  assert.match(nodes, /Received traffic is not recorded/);
  assert.match(nodes, /NodeAB/);
});

test("a demand that only congestion cuts is not without loss", () => {
  const flow = (name, more) => ({ leaf: [`x${name}`, 0], from: [name], to: ["Z"], recovered: null, lasting: false, volume: 0, ...more });
  const rows = [flow("A"), flow("B", { volume: 5 }), flow("C", { recovered: "3", volume: 9 }), flow("D", { lasting: true, volume: 9, to: ["Y"] })];
  const said = shown(demandsPanel({ ...parts, words: ["x"], course: { start: 0, flows: { rows, total: 4, losing: 3 } } }));
  for (const one of [/AZNo loss/, /BZCongestion only/, /CZ3 s/, /DYNot recovered/]) assert.match(said, one);
});

test("the links of a case start with all that failed", () => {
  const moment = { down: { wires: [["bd", "B", "D"], ["uv", "U", "V"]] }, loads: [{ wire: ["ab", "A", "B"], directions: [[5, 10], [0, 10]] }, { wire: ["bd", "B", "D"], directions: [[0, 0], [0, 0]] }] };
  const said = shown(linksPanel({ ...parts, moment }));
  assert.match(said, /^\|Failed links \(2\)\|B – DbdU – Vuv/);
  assert.match(said, /A → B51050.0%/);
});
