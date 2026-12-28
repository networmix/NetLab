// A short text on Case keeps its explanation in the tooltip of that text.
import assert from "node:assert/strict";
import { test } from "node:test";
import { tipsIn } from "./tips.mjs";
import { writeAddress } from "../../../netlab_ui/static/frame/address.js";
import { wireKey } from "../../../netlab_ui/static/map/network.js";
import { demandsPanel, limitPanel, limitsPanel, linksPanel, lossPanel, nodesPanel, pathPanel } from "../../../netlab_ui/static/pages/case/panels.js";
import { mount } from "../../../netlab_ui/static/pages/case/page.js";
import { createTimeline } from "../../../netlab_ui/static/pages/case/timeline.js";
// After the pages: the editor looks for a real browser when it is loaded.
import { Node } from "./document.mjs";

const parts = { without: "Without failures", units: { rate: "Gb/s", time: "s" }, network: { nodes: [{ address: "A" }, { address: "B" }] }, words: [], link: change => JSON.stringify(change), find: () => "", chosen: () => false, clock: at => `${at} s` };
const reason = (state, message) => ({ reason: "any", state, message });
const notKept = reason("Not recorded", "The run did not keep it.");

test("the page of the largest scale explains its bound and says why there is none", () => {
  const facts = [{ label: "Bottleneck", value: "Not established", message: "No boundary rules out the next step." }, { label: "Scale across the boundary", value: "up to 10", message: "Other links can allow less." }, { label: "Capacity", value: "20 Gb/s", message: null }];
  assert.deepEqual(tipsIn(...limitPanel({ ...parts, moment: { demands: null }, scale: { text: "", bottleneck: { facts, boundary: null } } })),
    [["Not established", "No boundary rules out the next step."], ["up to 10", "Other links can allow less."]]);
  assert.deepEqual(tipsIn(...limitPanel({ ...parts, moment: { demands: null }, scale: { text: "", bottleneck: null, stop: reason("No feasible scale", "No scale fits at this resolution") } })),
    [["No feasible scale", "No scale fits at this resolution"]]);
});

test("a limit without a result names the reason", () => {
  const row = { bound: "max_loss", text: "max_loss 5 Gb/s", limit: { exact: "5/1", unit: "Gb/s" }, broken: null, value: null, reason: "The calculation did not settle." };
  assert.ok(tipsIn(...limitsPanel({ ...parts, limits: { verdict: "unknown", rows: [row] } })).some(([shown, said]) => shown === "Not calculated" && said === row.reason));
});

test("missing loads name the reason, and loads of another answer name their source", () => {
  const why = reason("Not calculated", "This case has no placement."), down = { wires: [] };
  assert.deepEqual(tipsIn(...linksPanel({ ...parts, moment: { down, loads: null, no_loads_reason: why } })), [["Not calculated", "This case has no placement."]]);
  const [own, [source, said], ...rest] = tipsIn(...linksPanel({ ...parts, moment: { down, loads: null, no_loads_reason: notKept, placement_loads: { question: "static", loads: null, no_loads_reason: why } } }));
  assert.deepEqual(own, ["Not recorded", notKept.message]);
  assert.equal(source, "From static");
  assert.match(said, /placement answer/);
  assert.deepEqual(rest, [["Not calculated", "This case has no placement."]]);
  assert.deepEqual(tipsIn(...linksPanel({ ...parts, moment: { down, loads: null, no_loads_reason: notKept }, detailError: ["Too large to draw", "The network has 9,000 links."] }))[0], ["Too large to draw", "The network has 9,000 links."]);
});

test("whatever a record lacks says why, on every part of a case", () => {
  const delivery = reason("Not recorded", "Delivery over time is not recorded."), routes = reason("Not recorded", "Routing changes are not recorded.");
  const places = reason("Not recorded", "A placement does not say where."), loads = reason("Not recorded", "Link loads were not requested.");
  const down = { wires: [] }, nodes = { nodes: null, no_delivery_reason: delivery, node_list: { names: ["A"], total: 1 } };
  const lost = { leaf: ["d", 0], from: ["A"], to: ["B"], loss: {}, healthy: null, delivered: 0, lost: 1 };
  assert.deepEqual(tipsIn(...lossPanel({ ...parts, moment: { demands: null, no_delivery_reason: delivery } })), [["Not recorded", delivery.message]]);
  assert.deepEqual(tipsIn(...lossPanel({ ...parts, moment: { demands: { rows: [lost], found: 1, total: 1 }, places: null, no_places_reason: places } })).filter(([shown]) => shown === "Not recorded"), [["Not recorded", places.message]]);
  assert.deepEqual(tipsIn(...linksPanel({ ...parts, moment: { down, loads: null, no_loads_reason: loads } })), [["Not recorded", loads.message]]);
  assert.deepEqual(tipsIn(...demandsPanel({ ...parts, course: { flows: null, no_delivery_reason: delivery } })).at(-1), ["Not recorded", delivery.message]);
  assert.deepEqual(tipsIn(...pathPanel({ ...parts, course: { routes: false }, moment: { path: null, no_routes_reason: routes } })), [["Not recorded", routes.message]]);
  assert.deepEqual(tipsIn(...nodesPanel({ ...parts, moment: nodes }))[0], ["Not recorded", delivery.message]);
  assert.deepEqual(tipsIn(...nodesPanel({ ...parts, node: "A", moment: { ...nodes, fib: null, no_routes_reason: routes } })), [["Not recorded", routes.message]]);
});

test("nodes without a demand of their own say why the table has no traffic", () => {
  const [[shown, said]] = tipsIn(...nodesPanel({ ...parts, moment: { nodes: [], node_list: { names: ["A"], total: 1 } } }));
  assert.equal(shown, "No demands");
  assert.match(said, /No demand ends at a single node/);
});

test("a demand without a recovery time names the reason in the table and on its path", () => {
  const flow = (name, unknown, lasting = false) => ({ leaf: [name, 0], from: ["A"], to: ["B"], label: name, volume: 1, recovery_time: null, recovered: false, lasting, unknown });
  const rows = [flow("first", reason("Interrupted", "Interrupted by the next event.")), flow("second", reason("Not reached", "The run stopped earlier.")), flow("third", null, true)];
  const course = { routes: true, flows: { rows, total: 3, losing: 3 } };
  const said = tipsIn(...demandsPanel({ ...parts, course })).filter(([shown]) => shown !== "Recovery time");
  assert.deepEqual(said, [["Interrupted", "Interrupted by the next event."], ["Not reached", "The run stopped earlier."]]);
  const path = { leaf: ["second", 0], from: ["A"], to: ["B"], ways: [], ways_total: 0 };
  assert.deepEqual(tipsIn(...pathPanel({ ...parts, course: { ...course, history: null }, moment: { path } })).filter(([shown]) => shown !== "Recovery time"), [["Not reached", "The run stopped earlier."]]);
});

test("the chart of a case explains its updates and where the line without the failure ends", () => {
  let measure = null;
  globalThis.ResizeObserver = class { constructor(run) { measure = run; } observe() {} disconnect() {} };
  const update = { node: "A", when: 2, flows: 1, steps: [] };
  const course = { start: 0, end: 10, settled: 5, course: [{ start: 0, end: 10, share: 0.5, loss_shares: { down: 0.5 } }], last_updates: [update], last_updates_overlap: true };
  const chart = createTimeline({ course, axis: { unit: "s", text: at => `${at} s`, ticks: () => [] }, withoutName: "Without failures", withoutUntil: { said: "Without failures: known until 5 s", why: "That run stopped there." }, unit: "s" });
  chart.node.clientWidth = 900;
  measure();
  const [[updates, why], until] = tipsIn(chart.node);
  assert.equal(updates, "FIB updates");
  assert.match(why, /restored demands\. A demand can appear in several rows/);
  assert.deepEqual(until, ["Without failures: known until 5 s", "That run stopped there."]);
});

const number = approx => ({ exact: `${approx}/1`, approx }), exact = approx => ({ value: number(approx), bound: "exact", gap: null }), loss = share => ({ share, lost: share, offered: 1, excused: 0, interval: null });
const stopped = { value: number(0.25), bound: "at_least", gap: { kind: "stopped", reason: "stopped", ...reason("Stopped", "The run stopped before its end."), count: 1 } };

/** The answer about one failure that was simulated until something stopped the run. */
const answer = () => ({
  question: "lost", study: 0, name: "one", type: "loss_over_time", kind: "link", failures: 1, units: { rate: "Gb/s", time: "s" }, rank: 0, list: { question: "lost", study: 0 }, next: null, previous: null, runs: { timed: 1, total: 1 }, time_questions: [], several_events: false,
  row: { case: 1, causes: [{ kind: "link", address: "a-b", ends: null }], cause_sets: null, draw: null, base: number(0), after: loss(0.25), during: loss(0.25), simulated: null, fullest: null, traffic_changes: false, readings: { after: stopped, during: stopped, simulated: exact(0.25), peak: exact(1) } },
  reference: { kind: "healthy", loss: loss(0), reading: exact(0), course: [], until: null },
  time: { start: 0, end: 60, duration: 60, horizon: 60, complete: true, whole_run: null, volume: exact(1), works: [], last_updates: [], course: [{ start: 0, end: 60, share: 0.25, loss_shares: { down: 0.25 } }], history: { total: 0, rows: [] }, events: [], instants: [] },
});

/** The explanations of the page of one case. `more` changes the answer, and `state` the address. */
async function pageTips(more = {}, state = {}) {
  const host = new Node("section"), app = { state: { record: "a.run.json", revision: "one", question: "lost", case: "1", ...state }, href: writeAddress, files: { find: async () => null }, say() {} };
  const failure = { ...answer(), ...more };
  const visit = Object.assign(async work => work, { signal: new AbortController().signal, record: { kind: "run", id: "a", revision: "one" }, request: async (_path, body) => {
    if (body.view === "record_status") return { notice: null };
    if (body.view === "failure") return failure;
    if (body.view === "failure_moment") return { phase: "after", nodes: null, no_delivery_reason: notKept, loads: null, no_loads_reason: notKept, down: { wires: [], nodes: [], physical: [] }, node_list: { names: ["A", "B"], total: 2 } };
    if (body.view === "record_links") return { rows: [], matched: 0, total: 0, offset: 0, next: null, previous: null };
    throw Object.assign(new Error("The network has 9,000 links."), { code: "too_large" });
  } });
  await mount(host, app).show(app.state, visit);
  return tipsIn(host);
}
const has = (tips, shown, said) => assert.ok(tips.some(([one, why]) => one === shown && said.test(why)), JSON.stringify([shown, tips]));

test("a figure of a case that is a bound names what is missing", async () => {
  const bounds = (await pageTips()).filter(([shown]) => shown === "at least 25.0%");
  assert.equal(bounds.length, 2);
  for (const [, why] of bounds) assert.match(why, /The run stopped before its end/);
});

test("a figure whose calculation failed, and a loss that has the moved traffic too, keep every reason", async () => {
  const row = { ...answer().row }, failure = "Capacity sharing did not settle on a-b";
  has(await pageTips({ row: { ...row, failure } }), "Not calculated", /did not settle on a-b/);
  // Several causes stand as lines of the same tooltip.
  const gap = (kind, state, message, count) => ({ kind, count, reason: kind, state, message }), after = { value: number(0.25), bound: "at_least", known: 1, total: 4, gaps: [gap("stopped", "Not reached", "The run stopped.", 2), gap("refused", "Not simulated", "NetLab refused it.", 1)] };
  has(await pageTips({ row: { ...row, readings: { ...row.readings, after } } }), "at least 25.0%", /2 not reached: The run stopped\.\n1 not simulated: NetLab refused it\./);
});

test("the line without the failure says why it ends", async () => {
  globalThis.ResizeObserver = class { constructor(run) { this.run = run; } observe(node) { if (node.attributes.class === "timeline") { node.clientWidth = 900; this.run(); } } disconnect() {} };
  const until = async kind => (await pageTips({ reference: { kind: "healthy", loss: loss(0), reading: exact(0), course: [{ start: 0, end: 5, share: 0.1 }], until: { kind, at: 5 } } })).filter(([shown]) => /: (known|not known|not recorded)/.test(shown)).map(([, why]) => why);
  assert.deepEqual([await until("changed"), await until("not_at_rest"), await until("not_reached"), await until("not_recorded")],
    [["Something else changes then."], ["Routes were still changing."], ["That run stopped there."], ["That run did not keep its delivery over time."]]);
});

test("a network too large to draw says so where the map would limit a list", async () => {
  has(await pageTips({}, { tab: "nodes", place: "chicago" }), "All nodes", /not limited to chicago/);
  has(await pageTips({}, { tab: "links", wire: wireKey(["a-b", "A", "B"]) }), "Too large to draw", /9,000 links/);
});

test("the demands of a draw say which of them are listed", async () => {
  has(await pageTips({ demand_factors: { total: 30, rows: [{ address: "d", factor: number(2) }] } }), "1 of 30", /furthest from their mean/);
});
