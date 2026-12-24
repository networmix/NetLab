import assert from "node:assert/strict";
import { test } from "node:test";
import { createTransport } from "../../netlab_ui/static/app.js";
import { mount } from "../../netlab_ui/static/case.js";
import { openScreens } from "../../netlab_ui/static/screens.js";
import { writeLink } from "../../netlab_ui/static/link.js";
import { settle } from "./client_page.mjs";

const at = seconds => ({ exact: `${seconds}/1`, approx: seconds, unit: "s" });
const span = (start, stop) => ({ start: at(start), stop: at(stop), period: `[${start}, ${stop}) s` });
const counts = { failed: 0, unhealthy: 0, drained: 0, work: 0, down: 0, service: 0 };
const failures = (...names) => ({
  name: "failures", members: names.length, waits: [], rows_omitted: 0,
  steps: [{ ...span(4, 7), counts: { ...counts, failed: names.length } }],
  rows: names.map(name => ({ name, group: "failures", bars: [{ ...span(4, 7), kind: "failed", text: `${name} down, defect` }] })),
});
const plan = {
  groups: [{ name: "install", members: 1, waits: [], steps: [{ ...span(0, 4), counts: { ...counts, down: 1 } }] }],
  rows: [{ name: "R1", group: "install", bars: [{ ...span(0, 4), kind: "down", text: "install on R1" }] }],
  values: [], campaigns: [], rows_omitted: 0,
  segments: [{ ...span(0, 7), quiet: false }, { ...span(7, 16), quiet: true }],
};
const lost = amount => ({ exact: `${amount}/1`, approx: amount, unit: "Gb/s" });
const losses = [[0, 4, 0], [4, 7, 5], [7, 16, 0]].map(([start, stop, amount]) => ({
  ...span(start, stop), offered: lost(8), delivered: lost(8 - amount), lost: lost(amount),
}));

const page = document.documentElement;
let screens = 0;
async function draw(t, timeline) {
  const ref = { record_revision: `record ${screens++}`, study_index: 0, run_index: 1 };
  const header = document.createElement("header");
  header.classList.add("workspace-header");
  const brand = document.createElement("div");
  brand.classList.add("workspace-brand");
  header.append(brand);
  page.querySelector(".workspace-header")?.remove();
  document.body.append(header);
  Object.assign(window, { setTimeout, clearTimeout, history: { replaceState: (_, __, hash) => { window.location.hash = hash; } } });
  window.location = { origin: "http://127.0.0.1", hash: writeLink("case", { ref }) };
  t.mock.method(globalThis, "fetch", async () => Response.json({
    ref, snapshot: "s", progress: { running: false }, title: "Test", label: "Run 1",
    statement: { text: "Loss", details: [] }, same_loss: {}, losses: { rows: [], total: 0, text: "None" },
    objects: { rows: [], total: 0 }, cases: { rows: [], total: 1 }, loads: {},
    timeline: { unit: "s", interval: null, intervals: [], events: [], ...timeline },
    map: { text: ["map"], sites: [], lines: [], insets: [], routes: [], breaks: [], omitted: {}, map: {} },
  }));
  openScreens(document, createTransport("test"), [{ id: "case", mount }]);
  await settle();
  return {
    title: page.querySelectorAll("h2").map(node => node.textContent).find(text => /over time/.test(text)),
    lanes: page.querySelectorAll(".case-lane").map(node => node.textContent),
    failed: page.querySelectorAll(".case-bar").filter(node => node.dataset.kind === "failed").map(node => node.getAttribute("title")),
  };
}

test("the title names the loss only if the axis shows it", async t => {
  const without = await draw(t, { tracks: { ...plan, failures: null } });
  assert.equal(without.title, "Health and work over time");
  assert.equal(without.failed.length, 0);
  const drawn = await draw(t, { tracks: { ...plan, failures: null }, intervals: losses, interval: 1 });
  assert.equal(drawn.title, "Loss, health and work over time");
});

test("one failed element has one line above the work", async t => {
  const { lanes, failed } = await draw(t, { tracks: { ...plan, failures: failures("node R1") } });
  assert.equal(lanes[0], "node R1 failed");
  // One bar on the axis, and one in the key.
  assert.deepEqual(failed, ["node R1 down, defect, [4, 7) s", null]);
});

test("several failed elements have a sum and a line for each", async t => {
  const { lanes, failed } = await draw(t, { tracks: { ...plan, failures: failures("node R1", "node R2") } });
  assert.deepEqual(lanes.slice(0, 3), ["failures · 2max 2 at once", "node R1", "node R2"]);
  assert.equal(failed[0], "2 failed, [4, 7) s");
});
