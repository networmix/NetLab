// How the pages of the results write numbers, and what their addresses mean.
import assert from "node:assert/strict";
import { test } from "node:test";

import { exactNumber, percent, ticks, volume } from "../../../netlab_ui/static/next/metrics/values.js";
import { up } from "../../../netlab_ui/static/next/pages/case/page.js";
import { leafKey, readLeaf } from "../../../netlab_ui/static/next/pages/case/panels.js";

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
