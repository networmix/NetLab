import assert from "node:assert/strict";
import { test } from "node:test";
import { createTransport } from "../../netlab_ui/static/transport.js";
import { mount } from "../../netlab_ui/static/case.js";
import { openScreens } from "../../netlab_ui/static/screens.js";
import { writeLink } from "../../netlab_ui/static/link.js";
import { timeText } from "../../netlab_ui/static/quantity.js";
import { settle } from "./client_page.mjs";

const at = seconds => ({ exact: `${seconds}/1`, approx: seconds, unit: "s" });
const span = (start, stop) => ({ start: at(start), stop: at(stop), period: `[${start}, ${stop}) s` });
const counts = { failed: 0, unhealthy: 0, drained: 0, work: 0, down: 0, service: 0 };
const failures = (...names) => ({
  name: "failures", members: names.length, waits: [], rows_omitted: 0,
  steps: [{ ...span(4, 7), counts: { ...counts, failed: names.length } }],
  rows: names.map(name => ({ name, group: "failures", labels: [], bars: [{ ...span(4, 7), kind: "failed", text: `${name} down, defect` }] })),
});
const plan = {
  groups: [{ name: "install", members: 1, waits: [], steps: [{ ...span(0, 4), counts: { ...counts, down: 1 } }] }],
  rows: [{ name: "R1", group: "install", labels: [], bars: [{ ...span(0, 4), kind: "down", text: "install on R1" }] }],
  values: [], campaigns: [], rows_omitted: 0,
  segments: [{ ...span(0, 7), quiet: false, drawn: null }, { ...span(7, 16), quiet: true, drawn: { exact: "7/20", approx: 0.35, unit: "s" } }],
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

// The same times as in test_a_long_interval_is_written_in_days_hours_and_minutes, in the words of a report.
test("a time of ten minutes or more is in days, hours, minutes and seconds", () => {
  const text = (above, below, unit = "s") => timeText({ exact: `${above}/${below}`, approx: above / below, unit });
  assert.equal(text(599, 1), "599 s");
  assert.equal(text(600, 1), "10 min");
  assert.equal(text(270000, 1), "3 d 3 h");
  assert.equal(text(2700003, 10), "3 d 3 h 0.3 s");
  assert.equal(text(5400250, 1, "ms"), "1 h 30 min 0.25 s");
  assert.equal(text(10801, 3), "1 h 0.3333 s");
  // 59.99999 s round to a minute.
  assert.equal(text(365999999, 100000), "1 h 1 min");
  assert.equal(text(59999999, 100000), "10 min");
});

test("different moments never read alike on the axis or in the list of events", async t => {
  const moment = ms => ({ exact: `${ms}/1000`, approx: ms / 1000, unit: "s" });
  const work = { start: moment(3612341), stop: moment(3612342), period: "[1 h 12.341 s, 1 h 12.342 s)" };
  await draw(t, {
    events: [work.start, work.start, work.stop, at(4000)].map(instant => ({ instant, text: "event" })),
    tracks: { ...plan, failures: null, segments: [{ ...work, drawn: null }], groups: [{ ...plan.groups[0], steps: [{ ...work, counts: { ...counts, down: 1 } }] }] },
  });
  assert.deepEqual([...new Set(page.querySelector(".case-marks").children.map(node => node.textContent))], ["1 h 12.341 s", "1 h 12.342 s"]);
  assert.deepEqual(page.querySelectorAll("li").map(node => node.textContent).filter(text => text.endsWith("event")),
    ["1 h 12.341 s · event", "1 h 12.341 s · event", "1 h 12.342 s · event", "1 h 6 min 40 s · event"]);
});

test("the numbers of a long axis have their units", async t => {
  const hour = 3600, scaled = item => ({ ...item, start: at(item.start.approx * hour), stop: at(item.stop.approx * hour) });
  await draw(t, { tracks: { ...plan, failures: null, segments: plan.segments.map(scaled),
    groups: plan.groups.map(group => ({ ...group, steps: group.steps.map(scaled) })) } });
  const marks = page.querySelector(".case-marks").children.map(node => node.textContent);
  // The page of this test has no width, so no number is left out for another.
  assert.deepEqual([...new Set(marks)], ["0 s", "16 h", "7 h", "4 h"]);
  assert.equal(page.querySelectorAll(".case-lane").at(-1).textContent, "time");
});

test("only a stretch that is drawn shorter is hatched, and the key says so", async t => {
  const hatched = () => page.querySelectorAll(".case-quiet").map(node => node.parentNode.textContent);
  await draw(t, { tracks: { ...plan, failures: null } });
  assert.deepEqual(hatched(), ["", "time drawn shorter"]);
  await draw(t, { tracks: { ...plan, failures: null, segments: [plan.segments[0], { ...span(7, 7.3), quiet: true, drawn: null }] } });
  assert.deepEqual(hatched(), []);
});

test("a wait says on the axis who waits and for what", async t => {
  const reason = "max_unavailable nodes of pair, 1 of 1 used";
  const waits = [{ ...span(0, 4), text: `R2 waits: ${reason}` }];
  const wait = (start, stop, text) => ({ ...span(start, stop), kind: "wait", text });
  const rows = [{ name: "R2", group: "install", labels: [{ ...span(0, 4), text: reason }], bars: [wait(0, 1, "for one"), wait(1, 4, "for another")] }];
  await draw(t, { tracks: { ...plan, failures: null, groups: [{ ...plan.groups[0], waits }], rows } });
  assert.deepEqual(page.querySelectorAll(".case-wait-label").map(node => node.textContent), [`R2 waits: ${reason}`, reason]);
  // One label is over both waits, 4 of the 7.35 s that the axis draws, and each wait says its own on hover.
  const [, label] = page.querySelectorAll(".case-wait-label");
  assert.equal(label.style.inlineSize, `${100 * 4 / 7.35}%`);
  assert.deepEqual(label.parentNode.querySelectorAll(".case-bar").map(node => node.getAttribute("title")), ["for one, [0, 1) s", "for another, [1, 4) s"]);
});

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
