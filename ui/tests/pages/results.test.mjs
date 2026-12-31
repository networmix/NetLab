// How the pages of the results write numbers, and what their addresses mean.
import assert from "node:assert/strict";
import { test } from "node:test";

import { recordedDifference } from "../../../netlab_ui/static/editing/source-labels.js";
import { readAddress, writeAddress } from "../../../netlab_ui/static/frame/address.js";
import { createInputVersions, recordNotice, recordNotices, recordStatus } from "../../../netlab_ui/static/frame/record.js";
import { createVisit } from "../../../netlab_ui/static/frame/visit.js";
import { runLabels } from "../../../netlab_ui/static/pages/results/labels.js";
import { readWireKey, recordNetworkOf, wireKey } from "../../../netlab_ui/static/map/network.js";
import { readState } from "../../../netlab_ui/static/map/state.js";
import { metricText } from "../../../netlab_ui/static/metrics/text.js";
import { exactEnd, exactShares, greatest, lackingTip, readingText } from "../../../netlab_ui/static/metrics/reading.js";
import { exactNumber, ticks, time, volumeExactly } from "../../../netlab_ui/static/metrics/values.js";
import { percent, readableQuantities } from "../../../netlab_ui/static/quantity.js";
import { beside, drawn, limiting, mount as casePage, partsOf, up } from "../../../netlab_ui/static/pages/case/page.js";
import { text as caseText } from "../../../netlab_ui/static/pages/case/text.js";
import { text as studyText } from "../../../netlab_ui/static/pages/study/text.js";
import { demandAddress, demandChoice } from "../../../netlab_ui/static/pages/case/demand.js";
import { demandsPanel, limitPanel, limitsPanel, linksPanel, lossPanel, nodesPanel, pathPanel, verdictOf } from "../../../netlab_ui/static/pages/case/panels.js";
import { objectsWith } from "../../../netlab_ui/static/pages/case/finder.js";
import { namesOf } from "../../../netlab_ui/static/pages/case/names.js";
import { cableCard, linkCard, nodesAt, readNodeGroup, sharedName } from "../../../netlab_ui/static/pages/case/objects.js";
import { createProposal, triesOfCheck, written } from "../../../netlab_ui/static/pages/case/proposal.js";
import { simulate } from "../../../netlab_ui/static/pages/case/simulate.js";
import { lossLegend } from "../../../netlab_ui/static/pages/run/chart.js";
import { answerFacts } from "../../../netlab_ui/static/pages/results/answers.js";
import { caseName, caseWord, failureName, mount, planned } from "../../../netlab_ui/static/pages/results/page.js";
import { Node } from "./document.mjs";
import { tipsIn } from "./tips.mjs";

test("the time of a mark or of an address need not be one that the part of a run has", () => {
  const instants = ["1", "4/3", "2"].map(exact => ({ exact, at: exactNumber(exact) })), to = (exact, by) => beside(instants, exact, by)?.exact;
  assert.deepEqual([to("4/3", -1), to("4/3", 1)], ["1", "2"]);
  assert.deepEqual([to("1", -1), to("2", 1)], [undefined, undefined]);
  assert.deepEqual([to("2/1", -1), to("1/1", 1)], ["4/3", "4/3"]);
  // The next event ended the loss at 3, after the last instant of this part.
  assert.deepEqual([to("3", -1), to("3", 1)], ["2", undefined]);
  assert.deepEqual([to("3/2", -1), to("3/2", 1), to("0", -1), to("0", 1)], ["4/3", "2", undefined, "1"]);
});

test("a case is named by its failure, its draw of the demand, or both", () => {
  const cut = [{ address: "ab", ends: ["A", "B"], parallel: false }], row = (causes, number, both) => ({ causes, cause_sets: null, standing: null, draw: { number, with_failures: both, traffic: null } });
  assert.deepEqual([row([], 7, false), row([], null, false), row(cut, 7, true), row([], 7, true), row([], null, true)].map(caseName),
    ["Draw 7", "Mean demand", "Draw 7: A – B", "Draw 7: No failure", "No failure, mean demand"]);
  // A replayed table and maintenance have no cause, but something is out of service.
  assert.equal(caseName({ causes: [], cause_sets: null, draw: null, standing: "link p down" }), "Link p down");
  assert.equal(caseName({ causes: [], cause_sets: null, draw: null, standing: null }), "No failure");
  assert.equal(caseName({ ...row([], null, true), standing: "during work of p" }), "During work of p, mean demand");
  assert.deepEqual(["demand", "demand_and_failure", "link", null].map(caseWord), ["draw", "draw", "failure", "failure"]);
});

test("the record notice tells the status and leads to the recorded line", async () => {
  const notice = {
    status: "refused", source: null, no_questions: false,
    issues: [{ message: "link 'ab' capacity must be a nonnegative number",
      places: [{ file: "models/bad.yaml", line: 4, column: 34 }, { file: null, line: 8 }] }],
  };
  const visit = { record: { kind: "plan" }, request(path, body) {
    assert.equal(path, "/screens/record");
    assert.deepEqual(body, { id: "run", revision: "sha256:record", view: "record_status" });
    return { notice };
  } };
  assert.equal(await recordStatus(visit), null);
  visit.record = { kind: "run", id: "run", revision: "sha256:record" };
  assert.equal(await recordStatus(visit), notice);
  const links = [];
  const text = recordNotice({ href(page, state) { links.push(writeAddress(page, state)); return links.at(-1); } }, notice);
  assert.match(text.textContent, /Run refused.*capacity must be a nonnegative number/);
  assert.match(text.textContent, /line 4 \(line at the time of the run\)/);
  assert.equal(links.length, 1);
  assert.deepEqual(readAddress(links[0]), {
    page: "model", state: { file: "models/bad.yaml", left: "yaml", line: "4", column: "34" },
  });
});

test("a completed model without questions opens the questions control", () => {
  let link;
  const shown = recordNotice({ href(page, state) { link = writeAddress(page, state); return link; } },
    { status: "completed", no_questions: true, source: "model.yaml", issues: [] });
  assert.match(shown.textContent, /No questions/);
  assert.deepEqual(readAddress(link), {
    page: "model", state: { file: "model.yaml", left: "outline", focus: "questions" },
  });
});

test("a small loss is not zero, and an almost full link is not full", () => {
  assert.deepEqual([0, 1e-9, 0.001, 0.2236, 0.99999, 1, 1.2].map(percent), ["0%", "<0.000001%", "0.1%", "22.4%", "99.999%", "100%", "120.0%"]);
});

test("a rate over seconds is an amount of data, and over another unit the product is named", () => {
  const volume = (approx, ...unit) => readableQuantities([{ approx, unit }])[0];
  assert.equal(volume(24, "Gb/s", "s"), "24 Gb");
  assert.equal(volume(24, "Gb/s", "ms"), "0.024 Gb");
  assert.equal(volume(133300, "Gb/s", "ms"), "133 Gb");
  assert.equal(volume(24, "b/s", "ms"), "24 b/s × ms");
  assert.equal(volumeExactly(133300.25, "Gb/s", "ms"), "133300.25 Gb/s × ms");
});

test("the marks of an axis are round, start at zero and cover its end", () => {
  assert.deepEqual(ticks(0.309, 3), [0, 0.2, 0.4]);
  assert.deepEqual(ticks(12, 7), [0, 2, 4, 6, 8, 10, 12]);
  assert.deepEqual(ticks(0, 5), [0]);
});

test("an exact time is read as a number", () => assert.deepEqual(["12", "1/4", 3].map(exactNumber), [12, 0.25, 3]));

test("exact times retain their addresses when the ratio is too long for two Numbers", () => {
  const top = 10n ** 5900n, at = `${top}/${3n * top + 1n}`;
  assert.equal(exactNumber(at), 1 / 3);
  assert.equal(exactNumber(`-${at}`), -1 / 3);
  assert.equal(exactNumber(`${top}/${top << 1074n}`), Number.MIN_VALUE);
  assert.equal(exactNumber(`${top}/${top << 1075n}`), 0);
  assert.equal(exactNumber(`${(top * (2n ** 53n - 1n)) << 971n}/${top}`), Number.MAX_VALUE);
  assert.equal(exactNumber(`${top << 1024n}/${top}`), Infinity);
  assert.equal(readAddress(writeAddress("case", { at })).state.at, at);
});

test("each demand name and expansion survives its own address", () => {
  for (const leaf of [["gold", 0], ["gold:0", 0], ["dc:pop|gold:0", 2]]) {
    const address = writeAddress("case", demandAddress(leaf));
    assert.deepEqual(demandChoice(readAddress(address).state), leaf);
  }
  assert.equal(demandChoice({ demand: "gold:0" }), null);
  assert.equal(demandChoice({ demand_part: "0" }), null);
  for (const demand_part of ["", "-1", "1.0", "0x1", "9007199254740992"]) {
    assert.equal(demandChoice({ demand: "gold", demand_part }), null);
  }
});

test("up leaves the link or the node first, and then the case", () => {
  const state = { record: "a.run.json", question: "loss", case: "3", at: "1/3", tab: "nodes", failure_group: "g" };
  assert.deepEqual(up({ ...state, node: "A" }), { page: "case", state });
  assert.deepEqual(up({ ...state, wire: wireKey(["w|a", "s/b:c", "z:q"]) }), { page: "case", state });
  assert.deepEqual(up(state), { page: "results", state: { record: "a.run.json", question: "loss" } });
});

test("a moment of a run keeps the interval that the run has chosen", () => {
  const run = { record: "a.run.json", question: "timed", run: "0", from: "10", to: "20" };
  assert.deepEqual(up({ ...run, at: "12", tab: "nodes" }), { page: "run", state: { ...run, at: "12" } });
});

test("a case that a table has opened leads back to that table as it was", () => {
  const table = writeAddress("tables", { record: "s/plan.json", table: "cases", filter: "loss>0" }), state = { record: "a.run.json", question: "loss", case: "3", above: table };
  const address = writeAddress("case", state);
  assert.deepEqual(readAddress(address).state, state);
  assert.deepEqual(up(state), { page: "tables", state: { record: "s/plan.json", table: "cases", filter: "loss>0" } });
  assert.deepEqual(up({ ...state, node: "A" }), { page: "case", state });
  assert.equal(up({ ...state, above: "https://example.org" }).page, "results");
});

test("a moment of a run leads back to the run at that time", () => {
  const run = { record: "a.run.json", question: "nights", study: "1", run: "0" }, state = { ...run, at: "1800/1", tab: "nodes", layer: "loss", ...demandAddress(["gold:0", 2]) };
  assert.deepEqual(up(state), { page: "run", state: { ...run, at: "1800/1" } });
  assert.deepEqual(up({ ...state, node: "A" }), { page: "case", state });
  // A word is no time of the run. The event that it belongs to is one.
  assert.deepEqual(up({ ...state, at: "before", event: "3600" }), { page: "run", state: { ...run, at: "3600" } });
  assert.deepEqual(up({ ...state, at: "after" }), { page: "run", state: run });
  assert.deepEqual(up(run), { page: "results", state: { record: "a.run.json", list: 1 } });
});

const parts = { without: "Without failures", units: { rate: "Gb/s", time: "s" }, network: { nodes: [{ address: "A" }, { address: "B" }] }, words: [], link: change => JSON.stringify(change), find: () => "", leaves: false, clock: at => `${at} s` };
const notKept = { reason: "delivery-not-recorded", state: "Not recorded", message: "Set delivery: true." };
const shown = nodes => nodes.map(one => one.textContent ?? String(one)).join("|");

test("a part of a case that the run did not record says so and claims no loss", () => {
  const moment = { demands: null, nodes: null, no_delivery_reason: notKept, places: null, loads: null, down: { wires: [], nodes: [], physical: [] },
    node_list: { names: ["A", "B"], total: 2 } }, course = { flows: null, no_delivery_reason: notKept, routes: true };
  assert.equal(shown(lossPanel({ ...parts, moment, course })), "Not recorded");
  assert.match(shown(lossPanel({ ...parts, moment: { ...moment, demands: { rows: [], found: 0, total: 0 } }, course })), /^No loss$/);
  assert.equal(shown(demandsPanel({ ...parts, moment, course })), "Recovery time|Not recorded");
  assert.equal(shown(demandsPanel({ ...parts, moment, course: null })), "Not simulated");
  // Every node still leads to its forwarding table.
  const nodes = shown(nodesPanel({ ...parts, moment, course }));
  assert.match(nodes, /^\|?Traffic to each node\|Not recorded\|/);
  assert.match(nodes, /NodeAB/);
});

test("a demand that only congestion cuts is not without loss", () => {
  const flow = (name, more) => ({ leaf: [`x${name}`, 0], from: [name], to: ["Z"], recovered: null, recovery_time: null, lasting: false, volume: 0, ...more });
  const rows = [flow("A"), flow("B", { volume: 5 }), flow("C", { recovered: "3", recovery_time: 3, volume: 9 }), flow("D", { lasting: true, volume: 9, to: ["Y"] })];
  const said = shown(demandsPanel({ ...parts, words: ["x"], course: { start: 0, flows: { rows, total: 4, losing: 3 } } }));
  for (const one of [/AZNo loss/, /BZCongestion only/, /CZ3 s/, /DYNot recovered/]) assert.match(said, one);
});

test("a loss location opens the link by its full identity in either direction", () => {
  const identity = ["w|a", "s/b:c", "z:q"], network = { wires: [{ identity: ["w|a", "x", "z:q"] }, { identity }] };
  const moment = {
    demands: { rows: [], found: 0, total: 1 },
    places: [
      { link: "w|a", from: identity[1], to: identity[2], cause: "congestion", lost: 1 },
      { link: "w|a", from: identity[2], to: identity[1], cause: "congestion", lost: 1 },
    ],
  };
  const table = lossPanel({ ...parts, network, moment }).find(one => one.tag === "table");
  for (const row of table.children.at(-1).children) {
    const change = JSON.parse(row.children[0].children[0].attributes.href);
    assert.equal(change.tab, "links");
    assert.deepEqual(readWireKey(change.wire), identity);
    assert.equal(change.link, undefined);
  }
});

test("the map shows the ends of a demand whose path is not recorded", () => {
  const down = { wires: [], nodes: [], physical: [] }, demands = {
    chosen: { leaf: ["bulk", 0], from: ["nyc"], to: ["den"] },
    rows: [{ leaf: ["bulk:0", 0], from: ["bwi"], to: ["den"] }],
  };
  assert.deepEqual(drawn({ down, demands }, ["bulk", 0]), { down, path: { steps: [], ends: ["nyc", "den"], title: "nyc → den" } });
  assert.deepEqual(drawn({ down, demands }, ["bulk:0", 0]), { down, path: { steps: [], ends: ["bwi", "den"], title: "bwi → den" } });
  assert.deepEqual(drawn({ down, demands }, ["bulk", 1]), { down });
  const path = { from: "nyc", to: "den", steps: [["nyc", "chi", 1]] };
  assert.deepEqual(drawn({ down, demands, path }, ["bulk", 0]).path, { steps: path.steps, ends: ["nyc", "den"], title: "nyc → den" });
  // Without a choice it is the path of the demand that waited longest.
  assert.deepEqual(drawn({ down, demands, path }, undefined).path, { steps: path.steps, ends: ["nyc", "den"], title: "nyc → den" });
});

test("the links of a case start with all that failed", () => {
  const moment = { down: { wires: [["bd", "B", "D"], ["uv", "U", "V"]] }, loads: [
    { wire: ["ab", "A", "B"], directions: [[5, 10], [0, 10]], utilization: [{ share: 0.5, rank: 1 }, { share: 0, rank: 2 }] },
    { wire: ["bd", "B", "D"], directions: [[0, 0], [0, 0]], utilization: [{ share: null, rank: 0 }, { share: null, rank: 0 }] },
  ] };
  const said = shown(linksPanel({ ...parts, moment, chosen: () => false }));
  assert.match(said, /^\|Failed links \(2\)\|B – DbdU – Vuv/);
  assert.match(said, /A → B51050.0%/);
});

test("loads are computed on demand only where they can be, and otherwise the case says why not", () => {
  const down = { wires: [] }, why = { reason: "case-has-no-placement", state: "Not calculated", message: "This case has no placement." }, asks = moment => {
    const drawn = linksPanel({ ...parts, moment: { down, loads: null, ...moment }, chosen: () => false });
    return [drawn.filter(one => one.tag === "button").map(one => shown([one])), /Not calculated/.test(shown(drawn)), /This case has no/.test(shown(drawn))];
  };
  assert.deepEqual(asks({ can_compute_loads: true, no_loads_reason: null }), [["Compute loads"], false, false]);
  assert.deepEqual(asks({ can_compute_loads: false, no_loads_reason: why }), [[], true, false]);
  assert.deepEqual(asks({ can_compute_loads: false, no_loads_reason: notKept, placement_loads: { question: "static", loads: null, no_loads_reason: null } }), [["Show loads"], false, false]);
  assert.deepEqual(asks({ can_compute_loads: false, no_loads_reason: notKept, placement_loads: { question: "static", loads: null, no_loads_reason: why } }), [[], true, false]);
});

test("the page of the largest scale starts with the links that limit it, and says when none is found", () => {
  const corridor = (from, to, wires, load) => ({ ends: [to, from], from, to, wires, load: { approx: load }, capacity: { approx: 60 } });
  const boundary = { capacity: { approx: 100, unit: "Gb/s" }, corridor_count: 3, corridors: [corridor("Chicago", "Denver", [["c1", "chi", "den"], ["c2", "chi", "den"]], 58.75), corridor("Atlanta", "Denver", [["a1", "atl", "den"]], 0)] };
  const scale = { text: "scale 1.27", bottleneck: { status: "established", facts: [{ label: "Bottleneck", value: "Denver, in", message: null }, { label: "Capacity", value: "100 Gb/s", message: null }, { label: "Needed at scale 1.28", value: "100.001 Gb/s", message: null }], boundary } };
  const said = shown(limitPanel({ ...parts, moment: { demands: null }, scale }));
  assert.match(said, /^BottleneckDenver, inCapacity100 Gb\/sNeeded at scale 1\.28100\.001 Gb\/s\|/);
  assert.match(said, /Chicago → Denverc1c258\.7560/);
  // Two of the three pairs are listed, and the header counts all.
  assert.match(said, /Between places \(3\)/);
  assert.match(said, /\+ 1 more pair of places$/);
  const heading = status => limitPanel({ ...parts, moment: { demands: null }, scale: { ...scale, bottleneck: { ...scale.bottleneck, status } } }).find(node => node.tag === "h3").textContent;
  assert.equal(heading("established"), "Boundary proving the limit");
  assert.equal(heading("unestablished"), "Nearest boundary");
  assert.deepEqual(limiting({ scale }).map(([id]) => id), ["c1", "c2", "a1"]);
  // The search can stop at its own limit, and then nothing is known to hold the traffic.
  const open = { text: "scale at least 4 (max_scale)", bottleneck: null };
  assert.equal(shown(limitPanel({ ...parts, moment: { demands: null }, scale: open })), "Scale at least 4 (max_scale)");
  const none = { text: "No scale fits at this resolution", stop: { reason: "no-feasible-scale", state: "No feasible scale", message: "No scale fits at this resolution." }, bottleneck: null };
  assert.equal(shown(limitPanel({ ...parts, moment: { demands: null }, scale: none })), "No feasible scale");
  assert.deepEqual(limiting({ scale: open }), []);
  assert.deepEqual([{ scale }, { scale: null }].map(one => partsOf(one)[0].id), ["limit", "nodes"]);
  // The parts are those that the answer can have, and the path of the demand that waited longest opens first.
  const ids = time => partsOf({ scale: null, time }).map(one => one.usual ? `${one.id}!` : one.id).join(" ");
  assert.equal(ids(null), "nodes loss links");
  assert.equal(ids({ routes: false, last_updates: [] }), "nodes demands loss links");
  assert.equal(ids({ routes: true, last_updates: [] }), "nodes demands path fib loss links");
  assert.equal(ids({ routes: true, last_updates: [{}] }), "nodes demands path! fib loss links");
});

test("failures that leave the same network are alternatives, and those at once are a sum", () => {
  const causes = ["a", "b", "c", "d", "e"].map(address => ({ address, ends: null }));
  assert.equal(failureName({ causes: causes.slice(0, 2), cause_sets: null }), "a + b");
  assert.equal(failureName({ causes: causes.slice(0, 3), cause_sets: [[1, 2], [0]] }), "b + c or a");
  assert.equal(failureName({ causes, cause_sets: [[0], [1], [2], [3], [4]] }), "a or b or c or 2 more");
});

test("a case without time names the reasons of its loss, also when only the whole demand has them", () => {
  const row = (name, loss) => ({ leaf: [name, 0], from: ["A"], to: [name], healthy: 8, delivered: 0, lost: 8, loss });
  const moment = { places: null, no_places_reason: notKept, reasons: { lost_capacity: 2, lost_path: 8 }, demands: { total: 2, found: 2, rows: [row("B", { lost_path: 8 }), row("D", { lost_path: null, lost_capacity: null })] } };
  const said = shown(lossPanel({ ...parts, moment, course: null }));
  assert.match(said, /Not enough capacity 2 Gb\/s, No path 8 Gb\/s/);
  assert.match(said, /A → B808No path/);
  assert.match(said, /A → D808No path or Not enough capacity/);
});

test("a cause of loss has one word on Case, Run and Study and among the metrics", () => {
  const { causes } = caseText, recorded = ["capacity", "down", "drop", "hard_drain", "loop", "no_route"];
  for (const cause of recorded) {
    const legend = shown([lossLegend({ causes: [{ cause, volume: { exact: "4", approx: 4, unit: "Gb" } }] }, () => "4 Gb", "Whole run")]);
    assert.equal(legend, `Whole run · 4 Gb · ${causes[cause]}`);
  }
  assert.equal(new Set(Object.values(causes)).size, Object.keys(causes).length);
  for (const id of ["lost_path", "lost_capacity"]) assert.equal(metricText(id).name, causes[id]);
  assert.equal(studyText.studyRows.caseColumns.path_share, causes.lost_path);
  assert.deepEqual([studyText.profile.path, studyText.profile.capacity], [causes.lost_path, causes.lost_capacity]);
});

const capacity = { exact: "60/1", approx: 60, unit: "Gb/s" }, wire = (name, a, b, ...cables) => ({ identity: [name, a, b], carriers: cables.map(address => ({ address })), directions: [{ capacity }, { capacity }] });
const stone = (address, more) => ({ address, ends: null, segments: [], segment_of: [], wires: [], length: null, ...more });
const net = {
  nodes: [["chi1", "Chicago"], ["chi2", "Chicago"], ["den", "Denver"], ["pod/a[1]", null], ["pod/a[2]", null]].map(([address, site]) => ({ address, site, is_leaf: true })),
  wires: [wire("up-1", "chi1", "den", "route"), wire("up-2", "chi2", "den", "route")],
  physical: [stone("Chicago"), stone("Denver"), stone("Omaha"), stone("east", { ends: ["Chicago", "Omaha"], segment_of: ["route"], wires: [["up-1", "chi1", "den"], ["up-2", "chi2", "den"]] }), stone("route", { ends: ["Chicago", "Denver"], segments: ["east", "west"], wires: [["up-1", "chi1", "den"], ["up-2", "chi2", "den"]] })],
};

test("the field of a case finds nodes, places, links and cables of the whole network", () => {
  const found = typed => objectsWith(typed, net).map(([label, , { node, place, wire, cable }]) => [label, node ?? place ?? readWireKey(wire)?.[0] ?? cable]);
  assert.deepEqual(found("chi"), [["chi1", "chi1"], ["chi2", "chi2"], ["Chicago", "Chicago"], ["chi1 – den", "up-1"], ["chi2 – den", "up-2"], ["east", "east"], ["route", "route"]]);
  assert.deepEqual(found("den chi2"), [["chi2 – den", "up-2"]]);
  // A place without nodes is a point of a cable.
  assert.deepEqual(found("omaha"), [["east", "east"]]);
  assert.deepEqual([found(""), found("x")], [[], []]);
});

test("a place has its resident nodes and a group address has its own list", () => {
  const group = ["Chicago/u", "Chicago/v"];
  assert.deepEqual(nodesAt(net, "Chicago"), ["chi1", "chi2"]);
  assert.deepEqual(nodesAt(net, "Omaha"), []);
  assert.deepEqual(readNodeGroup(JSON.stringify(group)), group);
  assert.deepEqual([["pod/a[1]", "pod/a[2]"], ["pod/a[1]", "pod/b[1]"], ["S[1]", "S[10]"], ["a", "b"]].map(sharedName), ["pod/a", "pod", "S", null]);
});

test("a case calls nodes and places as the answer does and keeps the addresses in tooltips", () => {
  // An address that begins with a city says nothing about where the node stands: metro-2/pop[1] stands in Atlanta.
  const rows = ["metro-1", "metro-2", "twin-1", "twin-2", "metro-1/pop[1]", "metro-1/pop[2]", "metro-1/pop[3]", "metro-2/pop[1]", "twin-1/pop[1]", "twin-2/pop[1]", "den"], at = name => rows.indexOf(name);
  const cities = { "metro-1": "Atlanta, GA", "metro-2": "Two--Rivers", "twin-1": "Portland", "twin-2": "Portland" }, called = (name, city, text) => [at(name), at(city), text];
  const nodeNames = [...[1, 2, 3].map(i => called(`metro-1/pop[${i}]`, "metro-1", `Atlanta, GA: pop[${i}]`)), called("metro-2/pop[1]", "metro-1", "Atlanta, GA: metro-2/pop[1]"), called("twin-1/pop[1]", "twin-1", null), called("twin-2/pop[1]", "twin-2", null)];
  const names = namesOf(recordNetworkOf({
    names: rows, wires: [], cables: [], units: {}, map_group_chord: 0,
    places: Object.entries(cities).map(([name, title]) => [at(name), null, null, title]), nodes: nodeNames.map(([name, city]) => [name, city, null, null, true]),
    node_names: nodeNames, place_names: [called("metro-1", "metro-1", "Atlanta, GA"), called("metro-2", "metro-2", "Two–Rivers"), called("twin-1", "twin-1", null), called("twin-2", "twin-2", null)],
  }));
  assert.deepEqual(["metro-1/pop[1]", "metro-2/pop[1]", "twin-1/pop[1]", "den", "unknown"].map(names.node), ["Atlanta, GA: pop[1]", "Atlanta, GA: metro-2/pop[1]", "twin-1/pop[1]", "den", "unknown"]);
  assert.deepEqual(["metro-1", "metro-2", "twin-1"].map(names.place), ["Atlanta, GA", "Two–Rivers", "twin-1"]);
  assert.equal(caseName({ causes: [names.cause({ kind: "link", address: "road", ends: ["metro-1/pop[1]", "den"] }), names.cause({ kind: "node", address: "metro-2/pop[1]" }), names.cause({ kind: "place", address: "metro-2" })], cause_sets: null, draw: null }), "Atlanta, GA: pop[1] – den + Atlanta, GA: metro-2/pop[1] + Two–Rivers");

  const leaf = ["web", 0], all = { ...parts, names, network: { wires: [{ identity: ["up", "metro-1/pop[1]", "den"] }] } }, titles = node => [node.attributes?.title, ...(node.children ?? []).flatMap(titles)].filter(Boolean);
  const moment = { demands: { rows: [{ leaf, from: ["metro-1/pop[1]"], to: ["den"], offered: 2, delivered: 1, lost: 1, loss: {}, healthy: null }], found: 1, total: 1 }, places: [{ node: "metro-1/pop[1]", cause: "no_route", lost: 1 }], reasons: null, down: { wires: [["up", "metro-1/pop[1]", "den"]], nodes: [], physical: [] }, loads: [] };
  const loss = lossPanel({ ...all, moment }), said = shown(loss);
  assert.match(said, /Atlanta, GA: pop\[1\]No route/);
  assert.match(said, /Atlanta, GA: pop\[1\] → den/);
  assert.deepEqual(loss.flatMap(titles), ["metro-1/pop[1]", "metro-1/pop[1] → den\nweb"]);
  const links = linksPanel({ ...all, moment, chosen: () => false });
  assert.match(shown(links), /Atlanta, GA: pop\[1\] – denup/);
  assert.deepEqual(links.flatMap(titles), ["metro-1/pop[1] – den"]);
  const course = { start: 0, routes: true, last_updates: [], flows: { rows: [{ leaf, from: ["metro-1/pop[1]"], to: ["den"], recovered: "3", recovery_time: 3, lasting: false, volume: 9 }], total: 1, losing: 1 } };
  assert.match(shown(demandsPanel({ ...all, course })), /Atlanta, GA: pop\[1\]den3 s/);
  const path = { leaf, from: "metro-1/pop[1]", to: "den", ways: [{ nodes: ["metro-1/pop[1]", "den"], outcome: "loop", share: 1 }, { nodes: ["den", "x"], outcome: "delivered", share: 1 }], ways_total: 2 }, way = pathPanel({ ...all, course, moment: { path, paths: null } });
  // Arrows stand between the nodes of a path, whose names can have spaces.
  assert.match(shown(way), /^Atlanta, GA: pop\[1\] → den\|.*Atlanta, GA: pop\[1\] → den, loop.*den → x/);
  assert.deepEqual(way.flatMap(titles), ["metro-1/pop[1] → den\nweb", "metro-1/pop[1] → den"]);
  const fib = { asn: null, changed: 0, total: 1, demands: {}, rows: [{ to: "metro-1/pop[1]", hops: [{ to: "metro-1/pop[2]" }], tunnels: [], was: null, protocol: "igp", next: null }] };
  assert.match(shown(nodesPanel({ ...all, fib: true, node: "metro-1/pop[3]", course, moment: { fib, updates: { rows: [], total: 0 }, loads: [], path: null } })), /\|Atlanta, GA: pop\[3\]\|.*Atlanta, GA: pop\[1\]Atlanta, GA: pop\[2\]IGP/);
  // The head has the AS, the time and as many routes as the table has rows, with that of the node itself.
  const own = { ...fib, asn: 65020, total: 2, rows: [...fib.rows, { to: "metro-1/pop[3]", local: true, hops: [], tunnels: [], was: null, protocol: "local", next: null }] };
  const table = shown(nodesPanel({ ...all, when: "25 ms", fib: true, node: "metro-1/pop[3]", course, moment: { fib: own, updates: { rows: [], total: 0 }, loads: [], path: null } }));
  assert.match(table, /\|AS 65020, 25 ms, 2 routes\|.*Atlanta, GA: pop\[3\]Local/);
  assert.doesNotMatch(table, /No route|First|Locallocal/);
  // Two routes lead to one node, and neither takes the name of the demand whose path is chosen.
  const twice = { ...fib, total: 2, demands: { den: { leaves: [["gold", 0], ["rest", 7]], total: 2 } }, rows: [{ to: "den", mesh: null, protocol: "igp" }, { to: "den", mesh: "net/gold", protocol: null }].map(one => ({ ...one, hops: [{ to: "x" }], tunnels: [], was: null, next: null })) };
  const routes = chosen => {
    const rows = nodesPanel({ ...all, fib: true, node: "metro-1/pop[3]", course, moment: { fib: twice, updates: { rows: [], total: 0 }, loads: [], path: chosen && { leaf: [chosen, 0], from: "metro-1/pop[3]", to: "den", label: chosen } } }).flatMap(one => tagged(one, "tbody")).flatMap(one => tagged(one, "tr"));
    return rows.map(one => tagged(one, "td")[0].textContent);
  };
  assert.deepEqual(routes(null), ["denChoose a demandgoldrest (expansion 7)", "den net/goldChoose a demandgoldrest (expansion 7)"]);
  for (const chosen of ["gold", "rest"]) assert.deepEqual(routes(chosen), routes(null));
  const updates = { total: 1, rows: [{ at: "3", node: "metro-1/pop[1]", routes: 2, changes: [{ was: { hops: [{ to: "metro-2/pop[1]", link: "x" }], tunnels: [] }, now: { hops: [], tunnels: [] }, routes: 2, to: ["metro-1/pop[2]", "metro-2/pop[1]"] }] }] };
  const updated = nodesPanel({ ...all, fib: true, course, moment: { fib: null, updates, nodes: [], node_list: { names: [], total: 0 } } });
  assert.match(shown(updated), /3 sAtlanta, GA: pop\[1\]Atlanta, GA: metro-2\/pop\[1\] → No routeAtlanta, GA: pop\[2\], Atlanta, GA: metro-2\/pop\[1\]\|\|/);
  assert.deepEqual(updated.flatMap(titles), ["metro-1/pop[1]", "metro-1/pop[2]", "metro-2/pop[1]"]);

  // The address and the name find a node and its links, and so does a name that two cities share.
  const network = { nodes: rows.slice(4).map(address => ({ address, site: null, is_leaf: true })), wires: [{ identity: ["w", "twin-1/pop[1]", "den"] }], physical: ["twin-1", "twin-2"].map(address => ({ address, ends: null, segments: [] })) };
  const found = typed => objectsWith(typed, network, names).map(([label, kind, , title]) => [label, kind, title]);
  assert.deepEqual(found("atlanta metro-2"), [["Atlanta, GA: metro-2/pop[1]", "Node", "metro-2/pop[1]"]]);
  assert.deepEqual(found("rivers"), []);
  assert.deepEqual(found("portland"), [["twin-1/pop[1]", "Node", null], ["twin-2/pop[1]", "Node", null], ["twin-1/pop[1] – den", "w", null]]);
});

test("a cable lists the links that it carries, and a link its cables and the links beside it", () => {
  const down = { wires: [["up-1", "chi1", "den"]], physical: ["east"], nodes: [] }, link = parts.link;
  assert.match(shown(cableCard({ network: net, down, link, name: "route" })), /EndsChicago – DenverLengthNot statedStateCut at eastSectionseast, west\|Links through it \(2\)\|chi1 – denup-1Failedchi2 – denup-2$/);
  // Of failures that leave the same network, only one is down at a time.
  const one = { ...down, physical: [], either: [["east"], ["west"]] }, card = name => shown(cableCard({ network: net, down: one, either: "east or west", link, name }));
  assert.match(card("east"), /StateEither east or west failed/);
  assert.match(card("route"), /StateCut at east or westSections/);
  assert.ok(!shown(cableCard({ network: net, down: { ...one, either: [["north"], ["south"]] }, either: "north or south", link, name: "east" })).includes("State"));
  assert.match(shown(linkCard({ network: net, down, link, wire: net.wires[0] })), /^chi1 – den\|Nameup-1StateFailedCapacity60 Gb\/sCablesrouteBeside itchi2 – den$/);
});

test("wire identities with punctuation give the same numbers in Links and on the map", () => {
  const failed = ["w|a", "s/b:c", "z:q"], healthy = ["w", "a|s/b:c", "z:q"];
  const entry = (wire, load, capacity) => ({
    wire, directions: [[load, capacity], null], utilization: [{ share: capacity ? load / capacity : null, rank: 1 }],
  });
  const bundleOf = wire => ({
    a: { name: wire[1] }, b: { name: wire[2] },
    links: [{ key: wireKey(wire), a: wire[1], b: wire[2] }],
  });
  const failure = { down: { wires: [failed] }, loads: [entry(healthy, 15, 20), entry(failed, 0, 0)] };
  const before = { down: { wires: [] }, loads: [entry(healthy, 15, 20), entry(failed, 2, 10)] };
  for (const [moment, hasFailure] of [[failure, true], [before, false]]) {
    const { bundle } = readState(moment, parts);
    const tables = linksPanel({ ...parts, moment, chosen: wire => wireKey(wire) === wireKey(healthy) }).filter(one => one.tag === "table");
    const rows = tables.at(-1).children.at(-1).children;
    const healthyRow = rows[0], healthyTip = bundle(bundleOf(healthy)), failedTip = bundle(bundleOf(failed));
    assert.deepEqual(healthyRow.children.map(cell => cell.textContent), ["a|s/b:c → z:q", "15", "20", "75.0%"]);
    assert.ok(healthyTip.said.includes("a|s/b:c → z:q: 15 of 20 Gb/s"));
    assert.deepEqual([healthyTip.failed, failedTip.failed], [false, hasFailure]);
    if (hasFailure) {
      assert.match(tables[0].textContent, /s\/b:c – z:qw\|a/);
      assert.ok(failedTip.said.includes("s/b:c → z:q: 0 of 0 Gb/s"));
      assert.equal(rows.length, 1);
    } else {
      assert.deepEqual(rows[1].children.map(cell => cell.textContent), ["s/b:c → z:q", "2", "10", "20.0%"]);
      assert.ok(failedTip.said.includes("s/b:c → z:q: 2 of 10 Gb/s"));
    }
  }
});

const file = `failures:
  any-link: {links: "**", any: 1}
questions:
  static: {type: placement, demands: big, failures: any-link}  # stays
`;
const changes = [
  { path: ["failures", "ab-fails"], value: { links: ["ab"] } },
  { path: ["questions", "static-over-time"], value: { type: "loss_over_time", demands: "big", failures: "ab-fails", horizon: 20 } },
];

test("a question over time is added, and the rest of the model stays", () => {
  const next = written(file, { changes, study: false }).file, lines = next.split("\n");
  assert.deepEqual(file.split("\n").filter(one => !lines.includes(one)), []);
  assert.deepEqual(lines.filter(one => !file.split("\n").includes(one)).map(one => one.trim().split(":")[0]), ["ab-fails", "static-over-time"]);
  assert.equal(written(file, { changes: [], study: false }).file, file);
});

test("a study file asks for what the pages of a failure show, and keeps what it asks for already", () => {
  const next = written(`${file}study:\n  time_outputs: {delivery: true}\n`, { changes, study: true });
  assert.deepEqual(next.value(["study", "time_outputs"]), { delivery: true, loads: true, recovery: true, fullest: true });
});

/** A page whose model is `draft`, and what it says and asks for. */
function desk(draft, reply) {
  const said = [], asked = [], visit = Object.assign(value => value, {
    record: { id: "run", revision: "recorded" },
    request: (path, body) => { asked.push([path, body]); return reply(path); },
  });
  const project = { inventory: [{ id: "7", name: "a.yaml", kind: "model" }] };
  return { said, asked, visit, app: { draft, state: {}, files: { project, beside: () => [] }, say: (...all) => said.push(all[0]), open() {} } };
}
const failure = { ask: { question: "static", causes: [{ element: { link: "ab" } }] }, source: { id: "7", row: "a" }, still: () => true };

test("Simulate leaves another draft alone, and says why NetLab refuses a question", async () => {
  const other = desk({ file: "b.yaml", changed: true, text: "mine" }, () => assert.fail("nothing is asked"));
  await simulate(other.app, failure, "A – B", other.visit);
  assert.deepEqual([other.said, other.app.draft.text], [["b.yaml has unsaved changes"], "mine"]);
  const refused = desk({ file: "a.yaml", id: "7", revision: "r", changed: true, text: file }, () => Promise.reject(new Error("AMES has no detection time")));
  await simulate(refused.app, failure, "A – B", refused.visit);
  assert.deepEqual(refused.said, ["AMES has no detection time"]);
  assert.deepEqual(refused.asked, [["/preview/over-time", { id: "7", revision: "r", text: file, name: "a", ...failure.ask, record: refused.visit.record }]]);
  const gone = desk({}, () => assert.fail("nothing is asked"));
  await simulate(gone.app, { ...failure, source: { id: null, row: "a" } }, "A – B", gone.visit);
  assert.deepEqual(gone.said, ["Model not found: open the project of this run to continue."]);
  await simulate(gone.app, { ...failure, source: { id: null, row: "a", name: "backbone.yaml" } }, "A – B", gone.visit);
  assert.equal(gone.said.at(-1), "Model not found: connect backbone.yaml to this project to continue.");
});

const later = () => { const one = {}; one.promise = new Promise((resolve, reject) => Object.assign(one, { resolve, reject })); return one; };
/** A proposal whose requests wait for the test, and the steps that it has shown. */
function proposing(first, unsaved = false) {
  const asked = [], steps = [];
  const request = (path, body, { signal }) => {
    const reply = later();
    signal.addEventListener("abort", () => reply.reject(signal.reason));
    asked.push({ path, text: body.text, signal, ...reply });
    return reply.promise;
  };
  const proposal = createProposal({ body: { text: file }, disk: unsaved ? `${file}# other\n` : file, first: { study: false, exists: false, missing: null, times: [], ...first }, request, holds: () => "", pause: 0, onChange: ({ step }) => steps.push(step) });
  return { asked, steps, proposal, turn: () => new Promise(done => { setTimeout(done); }) };
}

test("a proposal shows its changes at once, and is ready when the simulator has checked them", async () => {
  const { asked, steps, proposal, turn } = proposing({ changes }), work = proposal.fill();
  assert.deepEqual(steps, ["checking"]);
  assert.deepEqual(proposal.state.next.value(["questions", "static-over-time", "horizon"]), 20);
  assert.deepEqual([asked.length, asked[0].path, asked[0].text], [1, "/preview/over-time/check", proposal.state.next.file]);
  asked[0].resolve({});
  await work;
  await turn();
  assert.deepEqual(steps, ["checking", "ready"]);
});

const gaveWay = () => Object.assign(new Error("The operation was cancelled."), { code: "cancelled" });
test("a check that gave way to another reading of the page is made again", async () => {
  const { asked, steps, proposal, turn } = proposing({ changes }), work = proposal.fill();
  asked[0].reject(gaveWay());
  await turn();
  await turn();
  assert.deepEqual([asked.length, asked[1].path, asked[1].text, steps], [2, "/preview/over-time/check", asked[0].text, ["checking"]]);
  asked[1].resolve({});
  await work;
  assert.deepEqual(steps, ["checking", "ready"]);
});

test("a check that always gives way ends, and the person can ask for it again", async () => {
  const { asked, steps, proposal, turn } = proposing({ changes }), work = proposal.fill();
  for (let i = 0; i < 100 && proposal.state.step === "checking"; i += 1) { asked.at(-1).reject(gaveWay()); await turn(); await turn(); }
  await work;
  assert.deepEqual([asked.length, steps, proposal.state.code, proposal.state.problem], [triesOfCheck, ["checking", "refused"], "cancelled", "The operation was cancelled."]);
  const again = proposal.fill();
  asked.at(-1).resolve({});
  await again;
  assert.deepEqual([asked.length, proposal.state.step], [triesOfCheck + 1, "ready"]);
});

test("a check that gave way is not made again after the end of the proposal", async () => {
  const { asked, steps, proposal, turn } = proposing({ changes }), work = proposal.fill();
  asked[0].reject(gaveWay());
  await Promise.resolve();
  proposal.end();
  await work;
  await turn();
  assert.deepEqual([asked.length, steps], [1, ["checking"]]);
});

test("a refusal of the simulator is told, and a question of the file needs no check", async () => {
  const refused = proposing({ changes }), work = refused.proposal.fill();
  refused.asked[0].reject(Object.assign(new Error("ab has no metric"), { code: "invalid" }));
  await work;
  assert.deepEqual([refused.proposal.state.step, refused.proposal.state.problem, refused.proposal.state.code], ["refused", "ab has no metric", "invalid"]);
  const known = proposing({ changes: [], exists: true });
  await known.proposal.fill();
  assert.deepEqual([known.steps, known.asked, known.proposal.state.next.file], [["ready"], [], file]);
});

const given = (value, horizon) => ({ horizon, write: draft => draft.put(["domains", "all", "spf_delay"], value) });
test("the times of the form go into the text that NetLab is asked about, and into the one that is saved", async () => {
  const { asked, steps, proposal, turn } = proposing({ missing: "Write spf_delay on 'all'" });
  await proposal.fill(null);
  assert.deepEqual([steps, asked, proposal.state.next.file], [["needed"], [], file]);
  proposal.fill(given(0.05, 40));
  assert.equal(asked[0].path, "/preview/over-time");
  assert.equal(written(asked[0].text, {}).value(["domains", "all", "spf_delay"]), 0.05);
  // Another value takes its place, and the answer about the first one changes nothing.
  const work = proposal.fill(given(3, 60));
  assert.equal(asked[0].signal.aborted, true);
  asked[1].resolve({ study: false, exists: false, missing: null, times: [], changes });
  await turn();
  assert.deepEqual([asked[2].path, asked[2].text], ["/preview/over-time/check", proposal.state.next.file]);
  asked[2].resolve({ missing: null });
  await work;
  const { next, step } = proposal.state;
  assert.deepEqual([step, next.value(["domains", "all", "spf_delay"]), next.value(["questions", "static-over-time", "horizon"])], ["ready", 3, 60]);
  assert.deepEqual(steps.slice(1), ["asking", "asking", "checking", "ready"]);
});

test("a time that the simulator misses is told by its code", async () => {
  const { asked, proposal } = proposing({ changes }), work = proposal.fill();
  asked[0].resolve({ missing: "a: write local_repair" });
  await work;
  assert.deepEqual([proposal.state.step, proposal.state.code, proposal.state.problem], ["refused", "times", "a: write local_repair"]);
});

test("a question that the file has is checked again in a text with other changes", async () => {
  const { asked, steps, proposal } = proposing({ changes: [], exists: true }, true), work = proposal.fill();
  assert.deepEqual([steps, asked.map(one => one.path)], [["checking"], ["/preview/over-time/check"]]);
  asked[0].reject(new Error("the demands exceed the capacity"));
  await work;
  assert.equal(proposal.state.step, "refused");
  // The value that a person fills in changes the text as well.
  const filled = proposing({ changes: [], exists: true, missing: "Write spf_delay on 'all'" }), both = filled.proposal.fill(given(1, 60));
  filled.asked[0].resolve({ study: false, exists: true, missing: null, times: [], changes: [] });
  await filled.turn();
  assert.deepEqual(filled.asked.map(one => one.path), ["/preview/over-time", "/preview/over-time/check"]);
  filled.asked[1].resolve({});
  await both;
  assert.equal(filled.proposal.state.step, "ready");
});

test("a changed value takes back what was checked at once, also when the answer comes later", async () => {
  const { asked, proposal, turn } = proposing({ missing: "Write spf_delay on 'all'" }), work = proposal.fill(given(1, 60));
  const answer = { study: false, exists: false, missing: null, times: [], changes };
  asked[0].resolve(answer);
  await turn();
  proposal.change();
  asked[1].resolve({});
  await work;
  assert.deepEqual([asked[1].signal.aborted, proposal.state.step], [true, "changed"]);
  const again = proposal.fill(given(4, 60));
  asked[2].resolve(answer);
  await turn();
  asked[3].resolve({});
  await again;
  assert.deepEqual([proposal.state.step, proposal.state.next.value(["domains", "all", "spf_delay"])], ["ready", 4]);
  proposal.change();
  assert.equal(proposal.state.step, "changed");
});

test("the end of a proposal stops its check", async () => {
  const { asked, steps, proposal } = proposing({ changes }), work = proposal.fill();
  proposal.end();
  await work;
  assert.deepEqual([asked[0].signal.aborted, steps], [true, ["checking"]]);
});

test("a case starts with its limits, and names the demands that are late", () => {
  const exact = (exact, unit = null) => ({ exact, unit }), rate = approx => ({ approx, unit: "Gb/s" }), flow = (name, late) => ({ leaf: [name, 0], from: ["A"], to: ["B"], label: name, offered: rate(10), late: rate(late) });
  const rows = [
    { bound: "max_loss", text: "max_loss 5 Gb/s", limit: exact("5/1", "Gb/s"), broken: true, value: { ...exact("9/1", "Gb/s"), text: "9 Gb/s" } }, { bound: "max_utilization", text: "max_utilization 80%", limit: exact("4/5"), broken: false, value: null },
    { bound: "max_delay", text: "max_delay 2 ms", limit: exact("2/1", "ms"), broken: true, value: { ...exact("7/19"), text: "36.8421%" }, within: rate(14), offered: rate(38), late: { total: 2, rows: [flow("first", 10), flow("second", 4)] }, can_find_late: false },
  ];
  const said = shown(limitsPanel({ ...parts, limits: { verdict: "violated", rows } }));
  rows[2].value.approx = 7 / 19;
  assert.deepEqual(verdictOf({ verdict: "violated", rows }), ["Lost traffic 9 Gb/s · Limit 5 Gb/s · Exceeded", "Delay 36.8% in time · Limit 2 ms · Exceeded"]);
  assert.deepEqual(verdictOf({ verdict: "held", rows: [rows[1]] }), ["Limits held"]);
  // A share is written as in the figures, but never as the limit that it exceeds.
  const share = (approx, text) => [{ bound: "max_loss_ratio", text: "max_loss_ratio 10%", limit: { ...exact("1/10"), approx: 0.1 }, broken: true, value: { ...exact(`${approx}`), approx, text } }];
  assert.deepEqual(verdictOf({ verdict: "violated", rows: share(0.249331, "24.9331%") }), ["Lost traffic 24.9% · Limit 10% · Exceeded"]);
  assert.deepEqual(verdictOf({ verdict: "violated", rows: share(0.10004, "10.004%") }), ["Lost traffic 10.004% · Limit 10% · Exceeded"]);
  assert.match(said, /lost traffic 5 Gb\/sviolated9 Gb\/slink utilization 80%helddelay 2 msviolated14 of 38 Gb\/s in time, 36.8421%/);
  // Both demands go from A to B, so their names tell them apart.
  assert.match(said, /Late, delay 2 ms.*A → B \(first\)1010A → B \(second\)104/);
  const unknown = { ...rows[2], late: null, can_find_late: true };
  assert.match(shown(limitsPanel({ ...parts, limits: { verdict: "violated", rows: [unknown] } })), /Find late demands$/);
  assert.deepEqual(limitsPanel({ ...parts, limits: null }), []);
  const bounded = {
    ...rows[2], late: null,
    within: [{ ...rate(96), exact: "96/1" }, { ...rate(97), exact: "97/1" }],
    offered: { ...rate(98), exact: "98/1" },
    value: [{ ...exact("48/49"), text: "97.959184%" }, { ...exact("97/98"), text: "98.979592%" }],
  };
  assert.match(shown(limitsPanel({ ...parts, limits: { verdict: "violated", rows: [bounded] } })), /96 to 97 of 98 Gb\/s in time, 97.959184% to 98.979592%/);
  assert.match(verdictOf({ verdict: "violated", rows: [bounded] })[0], /97.959184% to 98.979592% in time/);
});

test("a demand is told from the others between its ends wherever it is named", () => {
  // The second demand from A to B loses nothing, so the page does not have it. The answer knows of it.
  const label = "first", ends = { leaf: ["first", 0], from: ["A"], to: ["B"], label }, amounts = { offered: 1, healthy: 1, delivered: 0, lost: 1, loss: {} };
  const demands = { rows: [{ ...ends, ...amounts }, { leaf: ["third", 0], from: ["A"], to: ["C"], label: null, ...amounts }], found: 2, total: 2 };
  const path = { leaf: ends.leaf, from: "A", to: "B", label, steps: [], ways: [], ways_total: 0 }, course = { routes: true, flows: { rows: [{ ...ends, recovered: null, recovery_time: null, volume: 0 }], total: 2, losing: 1 } };
  assert.match(shown(pathPanel({ ...parts, course, moment: { path, paths: null } })), /^A → B \(first\)\|/);
  assert.equal(drawn({ down: null, path }).path.title, "A → B (first)");
  assert.match(shown(demandsPanel({ ...parts, course, words: [] })), /AB \(first\)/);
  const chosen = { ...demands, chosen: { ...ends, ...amounts, lost: 0 }, rows: [] }, whole = { ...chosen, chosen: null, whole: { name: "rest", count: 56, offered: 2, delivered: 1, lost: 1 } };
  const loss = (demands, chosen = null) => shown(lossPanel({ ...parts, chosen, moment: { demands, places: [], reasons: null, down: { wires: [], nodes: [], physical: [] } } }));
  assert.match(loss(chosen, ends.leaf), /^A → B \(first\)\|Delivered in full/);
  assert.match(loss(whole), /^rest, 56 demands\|/);
  assert.match(loss(demands), /A → B \(first\)\d.*A → C\d/);
});

/** The nodes under one that pass, in the order of the page. */
const all = (node, wanted) => [...wanted(node) ? [node] : [], ...(node.children ?? []).flatMap(one => all(one, wanted))];
const tagged = (node, tag) => all(node, one => one.tag === tag);
const classed = (node, name) => all(node, one => one.attributes?.class?.split(" ").includes(name));
const fact = (label, value, more) => ({ label, metric: null, value, bound: null, of: null, share: null, count: null, interval: null, at: null, case: null, message: null, ...more });
const line = (text, name = null, capitalize = true, facts = []) => ({ text, name, capitalize, facts });
const question = (name, more) => ({ name, type: "placement", status: "answered", messages: [], text: [], studies: [], scales: [], broken: [], ...more });
/** A reading of several failures as the server says it, and that of a single row. */
const states = { stopped: "Not reached", not_reached: "Not reached", not_recorded: "Not recorded", not_run: "Not simulated", calculation_failed: "Not calculated", no_traffic: "No traffic", no_change: "No route changed", no_time: "No interval", interrupted: "Interrupted" };
const told = gap => ({ state: states[gap.kind], message: `Why ${gap.kind}.`, ...gap });
const read = (approx, known, more) => { const one = { value: approx === null ? null : { approx }, bound: approx === null ? null : "exact", known, total: known, gaps: [], losing: 0, higher: 0, lower: 0, base: { approx: 0 }, ...more }; return { ...one, gaps: one.gaps.map(told) }; };
const cut = (approx, kind = "stopped") => ({ value: approx === null ? null : { approx }, bound: approx === null ? null : "at_least", gap: { ...told({ kind }), count: 1, end: { approx: 150, unit: "ms" }, horizon: { approx: 300, unit: "ms" } } });
const exact = approx => ({ value: { approx }, bound: "exact", gap: null });
const list = (name, kind, failures, more) => ({ question: name, study: 0, name: "one", type: "placement", kind, failures, runs: { timed: 0, total: failures }, time_questions: [], several_events: false, units: { rate: "Gb/s", time: null },
  healthy: null, apart: [], ask: null, summary: { after: read(0.25, failures, { losing: 1, higher: 1 }), during: read(null, 0), simulated: read(null, 0), convergence: null, excused: 0, fullest: null, stretch: null, loss_recorded: null }, ...more });
const lost = (address, share) => ({ case: 1, causes: [{ kind: "link", address, ends: null }], cause_sets: null, draw: null, base: { approx: 0 }, after: { share, interval: null }, during: null, simulated: null, fullest: null, readings: { after: exact(share), during: cut(null, "not_run"), simulated: cut(null, "not_run"), peak: exact(share) } });
const filled = (address, fullest) => { const one = lost(address, 0); return { ...one, fullest, readings: { ...one.readings, ...fullest ? { utilization: exact(fullest.share) } : {} } }; };
/** The page of results after `answer`, the view of a record. `files` are the results of its model. */
async function results(answer, { state = {}, files = [], truncated = false, running = false, job = null, project = { rows: [], job: null }, compared = null, simulating = null, read = null } = {}) {
  const host = new Node("section"), moves = [], asked = [], opened = [], pins = [], said = [], ends = [];
  const app = { href: (page, to = {}) => writeAddress(page, to), state: { record: "a.run.json", ...state }, job, running, draft: { file: null }, files: { project },
    simulating, ended: () => new Promise(done => { ends.push(done); }), move: (...change) => moves.push(change), open: (...to) => opened.push(to), say: text => said.push(text) };
  const visit = async work => work;
  // Without another order, that of the questions, as NetLab gives it.
  if (answer.questions) answer = { tabs: answer.questions.filter(one => one.status === "answered").flatMap(({ name }) => {
    const lists = answer.lists.filter(one => one.question === name);
    return lists.length ? lists.map(({ study }) => ({ question: name, study })) : [{ question: name, study: null }];
  }), ...answer };
  Object.assign(visit, { signal: new AbortController().signal, pin: change => pins.push(change), refuse() {}, record: app.state.record ? { id: "a", kind: "run", revision: "one" } : undefined,
    request: async (path, body) => { asked.push([path, body]); if (path === "/screens/compare") return compared(host); return path === "/results" ? { files, truncated } : path === "/project" ? project : { warnings: [], issues: [], notice: null, source: { name: "net.yaml" }, list: null, ...answer, ...read?.(body) }; } });
  const page = mount(host, app);
  await page.show(app.state, visit);
  const navigate = change => {
    app.state = { ...app.state, ...change };
    return page.show(app.state, visit);
  };
  return { host, moves, asked, opened, pins, said, app, visit, navigate, end: async () => { app.simulating = null; ends.forEach(done => done()); await null; await null; } };
}

test("a network under planned work is named by the work, on its tab and in the answers", async () => {
  const work = "during work of plane", calm = standing => ({ ...lost("a", 0), case: 0, causes: [], standing });
  const quiet = (name, standing) => list(name, null, 0, { healthy: calm(standing), apart: [{ label: "Maintenance", value: work }, { label: "Demands", value: name }] });
  const lists = [quiet("drained", work), quiet("plain", null)];
  const { host } = await results({ questions: [question("drained"), question("plain")], lists, list: { ...lists[0], rows: [], found: 0 } });
  const tabs = classed(host, "head").flatMap(one => tagged(one, "button")).map(one => one.textContent);
  assert.deepEqual(tabs.slice(0, 2), ["During work of plane · Demands drained", "No failures · Maintenance during work of plane · Demands plain"]);
  const links = tagged(host, "a").filter(one => /case=0/.test(one.attributes.href ?? "")).map(one => one.textContent);
  assert.deepEqual([links.includes("During work of plane"), links.includes("No failure")], [true, true]);
});

test("the count of failures says how many of the rows had no traffic", async () => {
  const idle = read(0, 2, { gaps: [{ kind: "no_traffic", count: 1 }] }), one = list("lost", "node", 3);
  const summary = { ...one.summary, after: idle }, volume = { value: { approx: 6600, exact: "6600", unit: ["Gb/s", "s"] }, bound: "exact", at_case: lost("a", 0) };
  const shown = async more => { const each = { ...one, summary: { ...summary, ...more } }; return (await results({ questions: [question("lost")], lists: [each], list: { ...each, rows: [lost("a", 0)], found: 1 } })).host; };
  const host = await shown({ excused_volume: volume });
  const metric = id => classed(host, "metric").find(node => node.attributes["data-metric"] === id);
  assert.match(metric("loss_after").textContent, /0 of 2 failures · no traffic in 1 of 3/);
  // The excused volume stands among the other figures and not in a row above them.
  assert.equal(classed(host, "figures").length, 1);
  assert.match(metric("largest_excused_volume").textContent, /6,600 Gb/);
});

test("two losses of one failure have one decimal place each", async () => {
  const row = (address, after, during) => { const one = lost(address, after); return { ...one, during: { share: during, interval: null }, readings: { ...one.readings, during: exact(during) } }; };
  const one = list("cut", "link", 3);
  const { host } = await results({ questions: [question("cut")], lists: [one], list: { ...one, rows: [row("a", 0.2251, 0.2254), row("b", 0.2252, 0.4), row("c", 0, 0.0005)], found: 3 } });
  const shown = tagged(tagged(host, "tbody")[0], "tr").map(line => tagged(line, "td").slice(0, 2).map(cell => cell.textContent));
  assert.deepEqual(shown, [["22.5%", "22.5%"], ["40.0%", "22.5%"], ["0.05%", "0%"]]);
});

test("an answer stands as names and values, and the line of NetLab is its tooltip", async () => {
  const deadline = "finish_by 1 d 1 h: missed, the work was not over when the run ended", late = [fact("finish_by 1 d 1 h", "Not finished")], unit = "Gb/s";
  const lost = [fact(null, { approx: 3563.390625, exact: "228057/64", unit: [unit, "s"] }, { metric: "lost_volume", bound: "at_least" }), fact("Stopped at", { approx: 12, exact: "12", unit: "s" })];
  const shares = [fact(null, { approx: 0.0662, exact: "331/5000", unit: null }, { metric: "lost_volume_ratio" }), fact("Highest loss", { approx: 6, exact: "6", unit }, { bound: "exact" }), fact("BW@90", { approx: 0.7981, exact: "7981/10000", unit: null }, { case: { number: 4, study: 0, case: 3, run: null } })];
  const { host } = await results({
    questions: [question("nights", {
      text: [line("lost at least 3563.390625 Gb, the run stopped at 12 s", null, true, lost), line(deadline, "cuts", false, late), line(deadline, null, false, late)],
      studies: [{ label: line("under cuts"), text: [line("6.6% of the offered volume", null, true, shares)] }],
    })],
    lists: [list("nights", null, 0)], list: { ...list("nights", null, 0), rows: [] },
  });
  const [table] = classed(host, "questions"), answer = table.children[1].children[0].children[1];
  const shown = ["Lost volume at least 3,563 Gb · Stopped at 12 s", "cuts: finish_by 1 d 1 h Not finished", "finish_by 1 d 1 h Not finished", "Lost traffic 6.6% · Highest loss 6 Gb/s · BW@90 79.8%, case 4"];
  assert.deepEqual(answer.children.slice(0, 5).map(one => one.textContent), [...shown.slice(0, 3), "Under cuts", shown[3]]);
  assert.equal(answer.children[3].tag, "h3");
  assert.deepEqual(readAddress(tagged(answer.children[4], "a")[0].attributes.href), { page: "case", state: { record: "a.run.json", question: "nights", case: "3" } });
  // A name keeps its spelling, and other words begin with a capital.
  assert.deepEqual(tipsIn(answer).slice(0, 4), [[shown[0], "Lost at least 3563.390625 Gb, the run stopped at 12 s"], [shown[1], `cuts: ${deadline}`], [shown[2], deadline], [shown[3], "6.6% of the offered volume"]]);
});

test("a value of an answer stands with its whole, the draws behind it, its interval and its case", () => {
  const share = approx => ({ exact: null, approx, unit: null }), rate = approx => ({ exact: `${approx}/1`, approx, unit: "Gb/s" });
  const shown = (facts, link) => { const drawn = answerFacts(line("said", null, true, facts), link); return [drawn.textContent, tagged(drawn, "a").map(one => [one.textContent, one.attributes.href])]; };
  const draws = { count: null, total: 37, kind: "draws" }, level = { exact: "19/20", approx: 0.95, unit: null, text: "95%" };
  // A share of draws says how many of them it counts, and the number of all draws stands once.
  assert.equal(shown([fact(null, share(17 / 37), { metric: "loss_probability", count: { ...draws, count: 17 }, interval: { low: share(0.2949), high: share(0.6308), level } }),
    fact(null, share(0.115), { metric: "lost_volume_ratio", count: draws }), fact("Delivered in 90% of draws", share(0.75), { bound: "at_least", count: { count: null, total: 31, kind: "draws with demand" } })])[0],
  "Loss probability 45.9% (17 of 37 draws, 95% interval 29.5% to 63.1%) · Lost traffic 11.5% · Delivered in 90% of draws at least 75.0% (31 draws with demand)");
  // An exact chance has no number of draws.
  assert.equal(shown([fact(null, share(0.5), { metric: "loss_probability" })])[0], "Loss probability 50.0%");
  const place = { number: 3, study: 1, case: 2, run: null }, worst = [fact("Largest loss", rate(2), { share: share(0.25), case: place }), fact("Delivered in this case", rate(6), { of: rate(8) }), fact("BAC", share(0.875))];
  assert.deepEqual(shown(worst, one => `#${one.study}/${one.case}`), ["Largest loss 2 Gb/s (25.0%), case 3 · Delivered in this case 6 of 8 Gb/s · BAC 87.5%", [["case 3", "#1/2"]]]);
  assert.deepEqual(shown(worst), ["Largest loss 2 Gb/s (25.0%), case 3 · Delivered in this case 6 of 8 Gb/s · BAC 87.5%", []]);
  assert.equal(shown([fact("Delivered in time", rate(14), { of: rate(38) }), fact("max_delay", { exact: "2/1", approx: 2, unit: "ms", text: "2 ms" }), fact("Needed in time", { ...share(0.3), text: "30%" }, { bound: "at_least" })])[0],
    "Delivered in time 14 of 38 Gb/s · max_delay 2 ms · Needed in time at least 30%");
  assert.equal(shown([fact("Delivered in time", [rate(96), rate(97)], { of: rate(98) })])[0], "Delivered in time 96 to 97 of 98 Gb/s");
  assert.equal(shown([fact("Capacity", { ...rate(16), text: "16 Gb/s" }), fact("Scale across the boundary", { exact: "2/1", approx: 2, unit: null, text: "2" }, { bound: "at_most" }), fact("Needed at scale 1.25", { ...rate(10), text: "10 Gb/s" })])[0], "Capacity 16 Gb/s · Scale across the boundary up to 2 · Needed at scale 1.25: 10 Gb/s");
  // Over cases of which some have no answer, a largest or least value is a bound, and the numbers of its case are not.
  const answered = { count: 6, total: 8, kind: "cases answered" };
  assert.equal(shown([fact("Least in time for ny-chi", share(0.5), { bound: "at_most", count: answered, case: { ...place, number: 5 } }), fact("In time in this case", rate(40), { of: rate(80) }),
    fact("Largest loss", rate(11), { bound: "at_least", share: share(11 / 23), count: answered, case: place })])[0],
  "Least in time for ny-chi up to 50.0% (6 of 8 cases answered), case 5 · In time in this case 40 of 80 Gb/s · Largest loss at least 11 Gb/s (47.8%, 6 of 8 cases answered), case 3");
  assert.equal(shown([fact("Late", null, { count: { count: 3, total: 5, kind: "runs" } }), fact("Met", null, { interval: { low: share(0.2), high: share(0.6), level: null } }), fact("Scale", "No limit", { count: { count: 1, total: null, kind: "cases" } })])[0],
    "Late 3 of 5 runs · Met 20.0% to 60.0% · Scale No limit (1 case)");
});

test("Results begin with the kinds of failure, and all that is said in words is closed below", async () => {
  const links = list("lost-traffic", "link", 22), nodes = list("lost-traffic-2", "node", 18, { apart: [{ label: "Scale", value: "2" }] });
  const { host, moves } = await results({
    questions: [question("growth", { type: "max_scale", text: [line("scale 1.25", null, true, [fact("Largest scale", "1.25")])] }), question("lost-traffic"), question("lost-traffic-2")],
    lists: [links, nodes], list: { ...links, rows: [lost("a-b", 0.25), lost("b-c", 0)], found: 2, rest: null }, warnings: ["The unit looks like a slip"],
  });
  const [tabs] = classed(host, "segmented");
  assert.deepEqual(tabs.children.map(one => [one.textContent, one.attributes["aria-pressed"]]),
    [["Largest scale", "false"], ["One link fails (22)", "true"], ["One node fails (18) · Scale 2", "false"]]);
  tabs.children[2].listeners.click();
  assert.deepEqual(moves[0][0], { question: "lost-traffic-2", study: null, answer: null, find: null, all: null, list: null, overview: null });
  tabs.children[0].listeners.click();
  assert.deepEqual([moves[1][0].question, moves[1][0].answer], [null, "growth"]);
  // Nothing stands above the tabs, and the name of a question is no heading.
  const shown = host.children.filter(one => one !== "");
  assert.deepEqual([shown[0].attributes.class, shown[1].attributes.class], ["head", "figures"]);
  assert.deepEqual([tagged(host, "h2"), tagged(host, "h3")], [[], []]);
  assert.deepEqual(shown.slice(-2).map(one => [one.tag, one.attributes.open, one.children[0].textContent]),
    [["details", undefined, "1 warning"], ["details", undefined, "All answers"]]);
  const cells = classed(host, "losses")[0].children[1].children.map(row => row.children[1]);
  assert.deepEqual(cells.map(one => [one.textContent, one.attributes.class.includes("strong")]), [["25.0%", true], ["0%", false]]);
});

test("Results shows failed calculations beside a measured zero", async () => {
  const failure = "128 rounds of the loss rule were not enough on A–B";
  const initial = list("fit", "link", 3);
  const after = read(.25, 3, { bound: "at_least", known: 1, total: 3, gaps: [{ kind: "calculation_failed", count: 2 }] });
  const range = { ...initial, summary: { ...initial.summary, after } };
  const refused = { after: null, readings: { after: cut(null, "calculation_failed") } };
  const row = { ...lost("A–B", 0), ...refused, failure };
  const second = { ...lost("C–D", 0), ...refused, case: 3, failure: "No stable forwarding" };
  const { host: resultsHost } = await results({
    questions: [question("fit")], lists: [range],
    list: { ...range, rows: [row, { ...lost("B–C", 0), case: 2 }, second], found: 3, rest: null },
  });
  const cells = classed(resultsHost, "losses")[0].children[1].children.map(one => one.children[1]);
  assert.equal(cells[0].textContent, "No result");
  assert.equal(cells[0].children[0].dataset.tip, "");
  assert.match(cells[1].textContent, /^0%?$/);
  assert.equal(cells[2].textContent, "No result");
  assert.equal(cells[2].children[0].dataset.tip, "");
  const summary = classed(resultsHost, "metric").find(one => one.attributes["data-metric"] === "loss_after").textContent;
  assert.match(summary, /2 not calculated/);
  assert.doesNotMatch(summary, /not simulated/i);
  const failedCase = tagged(resultsHost, "a").find(one => one.textContent === "A–B");
  assert.equal(readAddress(failedCase.attributes.href).state.case, "1");
});

test("Case opens a failed calculation without figures and keeps the next address", async () => {
  const failure = "Capacity sharing did not settle on A–B";
  const range = list("fit", "link", 2);
  const row = { ...lost("A–B", 0), failure, after: null, readings: { after: cut(null, "calculation_failed") } };
  const host = new Node("section"), requests = [];
  const app = { state: { record: "a.run.json", question: "fit", case: "1" }, href: writeAddress };
  const visit = async work => work;
  visit.signal = new AbortController().signal;
  visit.record = { kind: "run", id: "a", revision: "one" };
  visit.request = async (_path, body) => {
    requests.push(body);
    if (body.view === "record_status") return { notice: null };
    if (body.view === "failure") return {
      ...range, row, rank: 0, list: { question: "fit", study: 0 }, time: null,
      next: { question: "fit", study: 0, case: 2 },
    };
    if (body.view === "failure_moment") return {
      failure, phase: "after", nodes: null, no_delivery_reason: notKept, node_list: { names: ["A", "B"], total: 2 },
    };
    throw new Error("No drawing in this test");
  };
  const page = casePage(host, app);
  await page.show(app.state, visit);
  assert.equal(requests.find(one => one.view === "failure_moment").at, "after");
  assert.ok(host.textContent.includes(failure));
  assert.ok(tagged(host, "a").some(one => one.textContent === "A"));
  assert.equal(classed(host, "figures").length, 0);
  const next = tagged(host, "a").find(one => one.attributes["aria-label"] === "Next failure");
  assert.equal(readAddress(next.attributes.href).state.case, "2");
  app.state = { ...app.state, tab: "loss" };
  await page.show(app.state, visit);
  assert.match(host.textContent, /Not calculated$/);
  assert.deepEqual(tipsIn(host).at(-1), ["Not calculated", failure]);
});

test("a simulated case from the list of a study begins with its lost volume", async () => {
  const above = "#/study?record=plan.json&revision=p&snapshot=s&tab=cases", loss = share => ({ share, lost: share, offered: 1, excused: 0, interval: null }), number = approx => ({ exact: `${approx}/1`, approx });
  const shown = async (time, { listed, ...own }) => {
    const host = new Node("section"), app = { state: { record: "a.run.json", revision: "one", question: "lost", case: "1", ...own }, href: writeAddress, files: { find: async () => ({ kind: "plan", id: "p" }) }, say() {} }, visit = async work => work;
    const row = { ...lost("a-b", 0.225), after: loss(0.225), during: loss(0.324), simulated: loss(0.248), readings: { after: exact(0.225), during: exact(0.324), simulated: exact(0.248), peak: exact(1), convergence: { value: { approx: 12, unit: "s" }, bound: "exact", gap: null } }, traffic_changes: false };
    const course = !time ? null : { start: 0, end: 60, duration: 60, horizon: 60, complete: true, ...own.course, whole_run: null, volume: { value: number(4836), bound: "exact", gap: null }, works: [], last_updates: [], course: [], history: { total: 0, rows: [] }, events: [], instants: [] };
    Object.assign(visit, { signal: new AbortController().signal, record: { kind: "run", id: "a", revision: "one" }, request: async (path, body) => {
      if (path === "/screens/table") return { runs: { used: 3, planned: 3 }, point_label: "seeds", offset: 0, total: 1, next: null, previous: null, case_records: {}, rows: [{ case_ref: { record_revision: "one", question: "lost", study_index: 0, case_index: 1 }, variant_label: "50", runs: 1, occurrences: number(1), total_occurrences: number(22), ...listed }] };
      if (body.view === "record_status") return { notice: null };
      if (body.view === "failure") return { ...list("lost", "link", 1), units: { rate: "kb/s", time: "s" }, row, rank: 0, weight: { kind: "occurrences", amount: 11, total: 300, share: 11 / 300, study: null }, list: { question: "lost", study: 0 }, time: course, reference: { kind: "healthy", loss: loss(0.003), reading: exact(0.003), course: [], until: null } };
      if (body.view === "failure_moment") return { phase: "after", nodes: null, no_delivery_reason: notKept, node_list: { names: ["A", "B"], total: 2 } };
      throw new Error("No drawing in this test");
    } });
    await casePage(host, app).show(app.state, visit);
    const more = classed(host, "more")[0];
    const figures = classed(host, "metric"), named = figures.map(one => one.attributes["data-metric"] ?? one.attributes["aria-label"]);
    return [named, more ? tagged(more, "dt").map(one => one.textContent) : [], figures[0].textContent, tagged(host, "a").find(one => one.attributes.title?.includes("ended the convergence")), host];
  };
  const walk = { above, case_walk: JSON.stringify(["lost", null, null, 0]) };
  const [first, below, volume] = await shown(true, walk);
  assert.deepEqual(first, ["lost_volume", "loss_before", "loss_after", "loss_simulated", "convergence"]);
  assert.deepEqual(below.slice(0, 2), ["Lost traffic without failures", "Frequency"]);
  // The volume grows until the simulation ends, not until convergence. One that was stopped has the time that it reached.
  assert.match(volume, /^Lost volume.*in 60 s$/);
  assert.match((await shown(true, { ...walk, course: { complete: false, duration: 20 } }))[2], /in 20 s$/);
  // From Results the loss comes first, with that of the network without failures in front.
  const [direct, more] = await shown(true, {});
  assert.deepEqual([direct[0], direct.includes("loss_healthy"), more.includes("Lost traffic without failures")], ["loss_after", true, false]);
  // The convergence names the update that ended it, if the record has it, and opens the FIB of its node.
  const [, , , last] = await shown(true, { course: { last_change: { at: "12", node: "PIT", to: "SAC", others: 2 } } }), { node, tab, at } = readAddress(last.attributes.href).state;
  assert.deepEqual([last.textContent, node, tab, at], ["PIT → SAC and 2 more", "PIT", "fib", "12"]);
  assert.equal((await shown(true, { course: { last_change: { at: "12", node: "PIT", to: null, others: 0 } } }))[3].textContent, "PIT");
  assert.equal((await shown(true, {}))[3], undefined);
  // A case without a simulation keeps how often it comes up.
  assert.ok((await shown(false, walk))[0].includes("Frequency"));
  // Its tooltip tells of the runs that the number covers: in a list of all variants, of one variant, and of one seed.
  const frequency = async (above, listed) => {
    const [, , , , host] = await shown(false, { ...walk, above, listed }), one = classed(host, "metric").find(one => one.attributes["aria-label"] === "Frequency");
    return [tagged(one, "output")[0].textContent, ...tipsIn(one)[0]];
  };
  const all = { point: "seed 11", runs: 3, runs_planned: 3, failure_kinds: ["one-cable", "one-link"], occurrences: number(26), total_occurrences: number(900) };
  const together = ["26 of 900 draws · all seeds · 2 kinds of failure", "Frequency", "How often this case comes up in 3 runs of the variant together\nKind of failure: one-cable, one-link\nThis run: 11 of 300 draws"];
  assert.deepEqual(await frequency(above, all), together);
  assert.deepEqual(await frequency(`${above}&variant=Today`, all), together);
  assert.deepEqual(await frequency(`${above}&variant=Today&seed=11`, { ...all, runs: 1, runs_planned: 1, occurrences: number(11), total_occurrences: number(300) }),
    ["11 of 300 draws · 2 kinds of failure", "Frequency", "How often this case comes up in this run\nKind of failure: one-cable, one-link"]);
  // One text can name several kinds. One kind needs no word beside the number, and a chance covers its kinds as a count does.
  assert.equal((await frequency(above, { ...all, failure_label: "1 cable, 1 link" }))[0], together[0]);
  assert.equal((await frequency(above, { ...all, failure_kinds: ["one-cable"] }))[0], "26 of 900 draws · all seeds");
  assert.equal((await frequency(above, { ...all, occurrences: null, total_occurrences: null, chance: number(0.25) }))[0], "25.0% · 2 kinds of failure");
});

test("the losses of a case have one decimal place, and the one at the end stands apart from 0.05 percentage points on", async () => {
  const shown = async (after, during, without, end = null) => {
    const host = new Node("section"), app = { state: { record: "a.run.json", question: "lost", case: "1" }, href: writeAddress, say() {} }, visit = async work => work;
    const loss = share => ({ share, lost: share, offered: 1, excused: 0, interval: null }), one = lost("a-b", after);
    const row = { ...one, after: loss(after), during: loss(during), readings: { ...one.readings, after: exact(after), during: exact(during), ...end === null ? {} : { simulated: exact(end) } }, simulated: end === null ? null : loss(end), traffic_changes: false };
    Object.assign(visit, { signal: new AbortController().signal, record: { kind: "run", id: "a", revision: "one" }, request: async (_path, body) => {
      if (body.view === "record_status") return { notice: null };
      if (body.view === "failure") return { ...list("lost", "link", 1), row, rank: 0, list: { question: "lost", study: 0 }, time: null, reference: { kind: "healthy", loss: loss(without), reading: exact(without), course: [], until: null } };
      if (body.view === "failure_moment") return { phase: "after", nodes: null, no_delivery_reason: notKept, node_list: { names: ["A", "B"], total: 2 } };
      throw new Error("No drawing in this test");
    } });
    await casePage(host, app).show(app.state, visit);
    return classed(host, "metric").map(one => [one.attributes["data-metric"], one.children[1].textContent]);
  };
  assert.deepEqual(await shown(0.2254, 0.5, 0.2251), [["loss_after", "22.5%"], ["loss_before", "50.0%"], ["loss_healthy", "22.5%"]]);
  assert.deepEqual(await shown(0.2249, 0.5, 0, 0.2254), [["loss_after", "22.5%"], ["loss_before", "50.0%"], ["loss_simulated", "22.5%"]]);
  for (const end of [0.2249, 0.22535, 0.22445]) assert.deepEqual(await shown(0.2249, 0.5, 0, end), [["loss_after", "22.5%"], ["loss_before", "50.0%"]]);
});

test("times and rates stand in a readable unit, and a failure says how much of it was simulated", async () => {
  const links = list("lost", "link", 2, { time_questions: ["lost"], units: { rate: "Gb/s", time: "ms" }, summary: { ...list("lost", "link", 2).summary, convergence: read(2050, 2, { same: false }), excused: 0.174 } });
  const row = { ...lost("a-b", 0.25), during: { share: 0.5, interval: { start: 0, end: 50 } }, timed_sets: { timed: 1, total: 2 } };
  row.readings = { ...row.readings, during: cut(0.5, "not_run") };
  const { host } = await results({ questions: [question("lost"), question("dark")], lists: [links, list("dark", "node", 1)], list: { ...links, rows: [row, { ...row, timed_sets: { timed: 2, total: 2 }, readings: { ...row.readings, during: exact(0.5) } }], found: 2, rest: null } });
  const value = id => classed(host, "metric").find(one => one.attributes["data-metric"] === id).children[1].children[0];
  assert.deepEqual([value("convergence").textContent, value("convergence").attributes.title], ["up to 2.05 s", "2,050 ms"]);
  assert.equal(value("excused").textContent, "up to 174 Mb/s");
  const cells = classed(host, "losses")[0].children[1].children.map(one => one.children[1].textContent);
  assert.deepEqual(cells, ["at least 50.0%1 of 2 simulated", "50.0%"]);
});

test("the loss at the end of a run stands apart from 0.05 percentage points on", async () => {
  const names = async end => {
    const links = list("lost", "link", 1, { summary: { ...list("lost", "link", 1).summary, simulated: read(end, 1, { losing: 1, higher: 1, differs: Number(end !== 0.25) }) } });
    const { host } = await results({ questions: [question("lost")], lists: [links], list: { ...links, rows: [{ ...lost("a-b", 0.25), simulated: { share: end, interval: null }, readings: { ...lost("a-b", 0.25).readings, simulated: exact(end) } }], found: 1, rest: null } });
    return [classed(host, "metric").some(one => one.attributes["data-metric"] === "loss_simulated"), classed(host, "losses")[0].children[1].children[0].children[1].textContent];
  };
  assert.deepEqual([await names(0.25), await names(0.25049), await names(0.2505), await names(0.5)], [[false, "25.0%"], [false, "25.0%"], [true, "25.0%25.1% at the end"], [true, "25.0%50.0% at the end"]]);
});

test("the loss with outages only is one figure if all rows have it, and else stands in each row", async () => {
  const names = async (...bases) => {
    const same = new Set(bases).size === 1 ? bases[0] : null, plain = list("lost", "link", 2);
    const links = { ...plain, healthy: { held: "outages" }, summary: { ...plain.summary, after: read(0.5, 2, { losing: 2, higher: 1, base: same === null ? null : { approx: same } }) } };
    const { host } = await results({ questions: [question("lost")], lists: [links], list: { ...links, summary: undefined, rows: bases.map(base => ({ ...lost("a-b", 0.5), base: { approx: base } })), found: 2, rest: null } });
    const figure = classed(host, "metric").find(one => one.attributes["data-metric"] === "loss_outages");
    return [figure?.children[1].textContent ?? null, ...classed(host, "losses")[0].children[1].children.map(row => row.children[1].textContent)];
  };
  assert.deepEqual(await names(0.25, 0.25), ["25.0%", "50.0%", "50.0%"]);
  assert.deepEqual(await names(0.25, 0), [null, "50.0%25.0% with outages only", "50.0%0% with outages only"]);
});

test("without any loss the fullest link stands for each failure, and what was not recorded is no zero", async () => {
  const full = (share, ties = 0, over_limit = null) => ({ link: "x-y", from: "x", to: "y", load: 1, capacity: 1, share, ties, over_limit });
  const shown = async (rows, most, recorded, limit = null) => {
    const empty = list("lost", "link", rows.length), links = { ...empty, summary: { ...empty.summary, after: { ...empty.summary.after, value: exact(0), losing: 0, higher: 0 }, fullest: most, utilization: recorded && read(most?.share ?? null, rows.filter(Boolean).length, recorded === true ? {} : { bound: most && "at_least", total: rows.length, gaps: [{ kind: "not_recorded", count: rows.filter(one => !one).length }] }), utilization_limit: limit } };
    const { host } = await results({ questions: [question("lost")], lists: [links], list: { ...links, rows: rows.map(fullest => filled("a-b", fullest)), found: rows.length, rest: null } });
    const metric = classed(host, "metric").find(one => one.attributes["data-metric"] === "utilization"), body = classed(host, "losses")[0].children[1];
    return { figure: metric?.children.slice(1).map(one => one.textContent).filter(Boolean) ?? null, rows: body.children.map(row => row.children.slice(1, 3).map(one => one.textContent)), over: classed(host, "over").length, key: classed(host, "key").map(one => one.textContent) };
  };
  assert.deepEqual(await shown([full(0.972, 2, true), full(0.5, 0, false), full(0, 7, false), null], full(0.972, 2, true), true, 0.9),
    { figure: ["up to 97.2%", "x – y"], rows: [["x → y and 2 more", "97.2%"], ["x – y", "50.0%"], ["–", "0%"], ["", "–"]], over: 2, key: ["above the limit of 90.0%"] });
  // The exact share is judged, also where it reads like its limit.
  assert.deepEqual(await shown([full(0.9001, 0, true)], full(0.9001, 0, true), true, 0.9), { figure: ["up to 90.0%", "x – y"], rows: [["x – y", "90.0%"]], over: 2, key: ["above the limit of 90.0%"] });
  assert.deepEqual(await shown([full(0.95)], full(0.95), true), { figure: ["up to 95.0%", "x – y"], rows: [["x – y", "95.0%"]], over: 0, key: [] });
  assert.deepEqual((await shown([full(0)], full(0), true)).figure, ["0%"]);
  assert.deepEqual((await shown([full(0.5), null], full(0.5), "some")).figure, ["at least 50.0%", "x – y"]);
  // Two nodes do not name one of several links between them.
  const second = { ...full(0.6), label: "x-y-2" };
  assert.deepEqual(await shown([second, { ...second, ties: 1 }], second, true),
    { figure: ["up to 60.0%", "x – y · x-y-2"], rows: [["x – y · x-y-2", "60.0%"], ["x → y · x-y-2 and 1 more", "60.0%"]], over: 0, key: [] });
  const missing = await shown([null], null, "some");
  assert.deepEqual([missing.figure, missing.rows], [["Not recorded"], [["0%", ""]]]);
  assert.equal((await shown([null], null, null)).figure, null);
});

test("one list of failures has no tabs", async () => {
  const links = list("lost-traffic", "link", 1);
  const { host } = await results({ questions: [question("lost-traffic")], lists: [links], list: { ...links, rows: [lost("a-b", 0.25)], found: 1, rest: null } });
  assert.deepEqual(classed(host, "segmented"), []);
});

test("a refused question and a broken limit stand above the results", async () => {
  const { host } = await results({
    questions: [question("fast", { status: "refused", messages: ["must state resolution"] }), question("late", { status: "not_answered" }),
      question("kept"), question("tight", { broken: [line("violated in 2 of 5 cases: max_loss 0 Gb/s", null, false, [fact(null, "Violated", { count: { count: 2, total: 5, kind: "cases" } }), fact("max_loss", { exact: "0/1", approx: 0, unit: "Gb/s", text: "0 Gb/s" })]), line("violated: max_loss 1", "cuts", false, [fact("max_loss", { exact: "1/1", approx: 1, unit: null, text: "100%" })])] })],
    lists: [list("kept", "link", 2)], list: { ...list("kept", "link", 2), rows: [], found: 0, rest: null },
  });
  const [refused, broken, head] = host.children.filter(one => one !== "");
  assert.deepEqual(refused.children.map(one => one.textContent), ["No answer", "fast: must state resolution", "late: Not answered"]);
  // A refusal is an error here and under All answers, and a broken limit is an answer.
  assert.deepEqual([refused, broken].map(strip => classed(strip, "problem").length), [2, 0]);
  assert.deepEqual(tagged(classed(host, "questions")[0], "p").filter(one => one.attributes.class === "problem").map(one => one.textContent), ["must state resolution"]);
  assert.deepEqual(broken.children.map(one => one.textContent), ["Broken limits", "tight: Violated (2 of 5 cases) · max_loss 0 Gb/s", "tight: cuts: max_loss 100%"]);
  assert.deepEqual(tipsIn(broken).map(([, said]) => said), ["violated in 2 of 5 cases: max_loss 0 Gb/s", "cuts: violated: max_loss 1"]);
  assert.equal(head.attributes.class, "head");
});

test("a list that nobody followed over time offers to simulate all failures of its question", async () => {
  const both = ["link", "node"].map((kind, i) => list("lost", kind, [22, 18][i], { study: i, ask: { question: "lost" }, ask_runs: 41 }));
  const answer = { questions: [question("lost")], lists: both, list: { ...both[0], rows: [], found: 0, rest: null } };
  const { host } = await results(answer), [figure] = all(host, one => one.attributes?.["data-metric"] === "loss_before");
  assert.deepEqual([tagged(figure, "button")[0].textContent, tagged(figure, "small")[0].textContent], ["Simulate", "41 failures"]);
  // The rows of a list are fewer than its runs where some failures leave the same network.
  const merged = both.map((one, i) => ({ ...one, ask_runs: 45, runs: { timed: 0, total: [25, 20][i] } }));
  const { host: fewer } = await results({ ...answer, lists: merged, list: { ...merged[0], rows: [], found: 0, rest: null } });
  assert.equal(tagged(all(fewer, one => one.attributes?.["data-metric"] === "loss_before")[0], "small")[0].textContent, "45 failures, joined in 40 rows");
  const { host: without } = await results({ ...answer, lists: both.map(one => ({ ...one, ask: null })) });
  assert.deepEqual(tagged(all(without, one => one.attributes?.["data-metric"] === "loss_before")[0], "button"), []);
});

test("what some of the runs measured says once over how many, also where one failure needs several", async () => {
  const gaps = [{ kind: "not_run", count: 1 }], during = read(0.309, 0, { bound: "at_least", total: 1, gaps }), one = list("lost", "link", 1, { runs: { timed: 1, total: 2 }, ask: { question: "lost" }, ask_runs: 2 });
  one.summary = { ...one.summary, during, simulated: { ...during, value: { approx: 0.5 }, differs: 1 }, convergence: { ...during, value: { approx: 12 }, same: true } };
  const { host } = await results({ questions: [question("lost")], lists: [one], list: { ...one, rows: [], found: 0, rest: null } });
  const [group] = classed(host, "part");
  assert.deepEqual(classed(group, "metric").map(one => one.attributes["data-metric"]), ["loss_before", "loss_simulated", "convergence"]);
  assert.deepEqual(tagged(group, "small").map(one => one.textContent), ["1 of 2 simulated Simulate"]);
  assert.deepEqual(classed(group, "metric-value").map(one => one.textContent), ["at least 30.9%", "at least 50.0%", "at least 12"]);
  one.runs.timed = 2;
  assert.deepEqual(classed((await results({ questions: [question("lost")], lists: [one], list: { ...one, rows: [], found: 0, rest: null } })).host, "part"), []);
});

test("a loss of which a part is unknown is a lower bound, and no loss in a part of the failures is no zero", async () => {
  const gaps = [{ kind: "stopped", count: 3 }, { kind: "stopped", count: 1 }], units = { rate: "Gb/s", time: "ms" };
  const figures = async (summary, more) => {
    const one = list("late", "link", 5, { units, time_questions: ["late"], runs: { timed: 5, total: 5 }, ...more });
    one.summary = { ...one.summary, ...summary };
    const { host } = await results({ questions: [question("late")], lists: [one], list: { ...one, rows: [], found: 0, rest: null } });
    return Object.fromEntries(classed(host, "metric").map(node => [node.attributes["data-metric"], node.children.slice(1).map(each => each.textContent ?? each).filter(Boolean)]));
  };
  const part = value => read(value, 1, { bound: value === null ? null : "at_least", total: 5, gaps, losing: 2 });
  assert.deepEqual(await figures({ after: part(null), during: part(0.5), convergence: { ...part(50), same: false } }), {
    loss_after: ["–", "no loss in 1 of 5, 4 not reached"], loss_before: ["at least 50.0%", "2 of 5 failures · 4 not reached"], convergence: ["at least 50 ms", "4 not reached"],
  });
  const reason = "Routing changes are not recorded: set recovery: true under study.time_outputs";
  const unrecorded = { ...part(50), gaps: [told({ kind: "not_recorded", reason, count: 4 })], same: false };
  assert.deepEqual((await figures({ convergence: unrecorded })).convergence, ["at least 50 ms", "4 not recorded"]);
  assert.deepEqual((await figures({ after: part(0.455) })).loss_after, ["at least 45.5%", "2 of 5 failures · 4 not reached"]);
  // Where nothing is known, the word for the reason stands in place of the number, another one for each reason.
  const none = kind => read(null, 0, { total: kind.startsWith("no_") ? 0 : 5, gaps: [{ kind, count: 5 }] });
  const words = await Promise.all(["stopped", "not_recorded", "no_traffic", "no_change"].map(async kind => (await figures({ during: none(kind) })).loss_before));
  assert.deepEqual(words, [["Not reached"], ["Not recorded"], ["No traffic"], ["No route changed"]]);
  assert.deepEqual(["stopped", "not_recorded", "no_traffic", "no_change"].map(kind => lackingTip(none(kind))), ["stopped", "not_recorded", "no_traffic", "no_change"].map(kind => [`Why ${kind}.`, {}]));
  assert.deepEqual(lackingTip({ ...none("not_recorded"), gaps: [{ ...told({ kind: "not_recorded" }), message: `${reason}.`, count: 5 }] }), [`${reason}.`, {}]);
  const both = read(null, 0, { gaps: [{ kind: "no_traffic", count: 4 }, { kind: "no_change", count: 1 }] });
  assert.deepEqual((await figures({ during: both })).loss_before, ["–", "4 no traffic · 1 no route changed"]);
});

test("the tooltip of a reading names every cause that it lacks something for, with its number and its own reason", () => {
  const recovery = "Routing changes are not recorded: set recovery: true under study.time_outputs.", gap = (kind, count, message) => ({ kind, count, ...message ? { message } : {} }), several = lines => [null, { lines, scroll: true }];
  const lacks = (approx, known, total, ...gaps) => lackingTip(read(approx, known, { total, gaps }));
  // One cause for all of it stands behind the state alone, with the reason that NetLab gave.
  assert.deepEqual(lacks(null, 0, 1, gap("calculation_failed", 1, "The iteration budget was exceeded.")), ["The iteration budget was exceeded.", {}]);
  assert.deepEqual(lacks(null, 0, 1, gap("stopped", 1, "Not reached before the end of the run: budget exceeded.")), ["Not reached before the end of the run: budget exceeded.", {}]);
  // Two causes of one kind stay two.
  assert.deepEqual(lacks(null, 0, 3, gap("calculation_failed", 2, "The iteration budget was exceeded."), gap("calculation_failed", 1, "The solver refused this case.")),
    several([["2 not calculated", "The iteration budget was exceeded."], ["1 not calculated", "The solver refused this case."]]));
  // The way to record a reading stands beside its own cause and hides no other.
  assert.deepEqual(lacks(null, 0, 4, gap("not_recorded", 1, recovery), gap("not_recorded", 1, "Mixed units."), gap("calculation_failed", 1, "The solver refused this case."), gap("not_run", 1)),
    several([["1 not recorded", recovery], ["1 not recorded", "Mixed units."], ["1 not calculated", "The solver refused this case."], ["1 not simulated", "Why not_run."]]));
  assert.deepEqual(lacks(null, 0, 0, gap("interrupted", 2), gap("no_time", 1), gap("no_change", 1)),
    several([["2 interrupted", "Why interrupted."], ["1 no interval", "Why no_time."], ["1 no route changed", "Why no_change."]]));
  // Beside a measured value, and where a part is known, one cause has its number too.
  assert.deepEqual(lacks(0.25, 2, 6, gap("not_recorded", 4, recovery)), [null, { lines: [["4 not recorded", recovery]], scroll: false }]);
  assert.deepEqual(lacks(null, 1, 5, gap("not_reached", 4)), [null, { lines: [["4 not reached", "Why not_reached."]], scroll: false }]);
  assert.deepEqual(lacks(0.25, 0, 1, gap("stopped", 1)), ["Why stopped.", {}]);
  assert.deepEqual(lacks(0.25, 1, 1, gap("no_change", 4))[1].lines, [["4 no route changed", "Why no_change."]]);
  // Runs that stopped at different times lack for one cause.
  const at = end => ({ ...gap("stopped", 1), end });
  assert.deepEqual(lacks(0.25, 0, 2, at(3), at(4))[1].lines, [["2 not reached", "Why stopped."]]);
  assert.deepEqual([read(0.25, 3), null].map(lackingTip), [[null, { lines: [], scroll: false }], [null, { lines: [], scroll: false }]]);
});

test("Results attaches every reason and count to the visible convergence and loss bounds", async () => {
  const gaps = [
    { kind: "not_recorded", count: 2, message: "Set recovery: true to record routing changes." },
    { kind: "not_recorded", count: 1, message: "The recorded times use mixed units." },
    { kind: "calculation_failed", count: 1, message: "The iteration budget was exceeded." },
  ];
  const one = list("late", "link", 5, { units: { rate: "Gb/s", time: "ms" }, time_questions: ["late"], runs: { timed: 5, total: 5 } });
  const bound = value => read(value, 1, { bound: "at_least", total: 5, gaps, losing: 1 });
  one.summary = { ...one.summary, during: bound(0.5), convergence: bound(50) };
  const { host } = await results({ questions: [question("late")], lists: [one], list: { ...one, rows: [], found: 0, rest: null } });
  for (const [id, shown] of [["loss_before", "at least 50.0%"], ["convergence", "at least 50 ms"]]) {
    const reading = classed(host, "metric").find(node => node.attributes["data-metric"] === id);
    const [, explanation = ""] = tipsIn(reading).find(([value]) => value === shown) ?? [];
    assert.match(explanation, /2 not recorded: Set recovery: true to record routing changes\./);
    assert.match(explanation, /1 not recorded: The recorded times use mixed units\./);
    assert.match(explanation, /1 not calculated: The iteration budget was exceeded\./);
  }
});

test("the failures that are not shown say what is known of them", async () => {
  const one = list("late", "link", 9);
  const said = async rest => classed((await results({ questions: [question("late")], lists: [one], list: { ...one, rows: [lost("a-b", 0.5)], found: 7, rest } })).host, "note").map(node => node.children.slice(0, -1).map(part => part.textContent ?? part).join(""));
  assert.deepEqual(await said(read(0.25, 6)), ["6 more failures, up to 25.0% "]);
  assert.deepEqual(await said(read(0.25, 2, { bound: "at_least", total: 6, gaps: [{ kind: "stopped", count: 4 }] })), ["6 more failures, at least 25.0% "]);
  assert.deepEqual(await said(read(0, 6)), ["6 more failures, without loss "]);
  assert.deepEqual(await said(read(null, 0, { total: 6, gaps: [{ kind: "not_recorded", count: 6 }] })), ["6 more failures, not recorded "]);
});

test("the lost volume of a run that ended early is a bound, and the list says that its order can be another", async () => {
  const one = list("late", null, 3, { several_events: true }), quantity = approx => ({ approx, exact: String(approx), unit: ["Gb/s", "s"] });
  const row = (run, approx, reading) => ({ run, lost: quantity(approx), bar: { approx: 1 }, broken: false, reading, readings: {} });
  const { host } = await results({ questions: [question("late", { type: "loss_over_time" })], lists: [one], list: { ...one, rows: [], found: 3 }, course: { question: "late", study: 0, count: 3, schedule: false },
    course_runs: { rows: [row(3, 1.5, exact(1.5)), row(5, 0.375, cut(0.375)), row(2, 0, cut(null))], remaining: 0, lost: read(1.5, 1, { bound: "at_least", total: 3, gaps: [{ kind: "stopped", count: 2 }] }), curves: {} } });
  assert.deepEqual(classed(host, "losses")[0].children[1].children.map(node => node.children[1].textContent), ["1.5 Gb", "at least 0.375 Gbended at 150 ms of 300 ms", "Not reachedended at 150 ms of 300 ms"]);
  const early = classed(host, "note")[0].children[0];
  assert.equal(early.textContent, "2 not reached");
  assert.ok(Object.hasOwn(early.dataset, "tip"));
});

test("All answers say a time as words", async () => {
  const shown = list("static", "link", 1), nodes = list("static", "node", 4, { study: 1, time_questions: ["timed"], units: { rate: "Gb/s", time: "ms" } });
  nodes.summary = { ...nodes.summary, during: read(0.5, 4), convergence: read(50, 4, { same: true }) };
  const { host } = await results({ questions: [question("static"), question("timed", { type: "loss_over_time" })], lists: [shown, nodes], list: { ...shown, rows: [], found: 0, rest: null } });
  const said = classed(host, "questions")[0].children[1].children[1].children[1].textContent;
  assert.equal(said, "Any one node (4) up to 50.0% lost during convergence, 50 ms");
});

test("the number of a case opens it wherever the API knows it, with a list of its own or without", async () => {
  const place = more => ({ number: 7, study: 0, case: null, run: null, ...more }), named = (name, more, one = {}) => question(name, { text: [line("said", null, true, [fact("Largest", "1", { case: place(more) })])], ...one });
  const placed = list("placed", "link", 2, { time_questions: ["joined"] }), events = list("events", "link", 2, { several_events: true });
  const { host } = await results({ questions: [question("placed"), named("joined", { run: 1 }), named("events", { run: 2 }), named("grown", { study: 1, case: 3 }), named("flow", { study: null })],
    lists: [placed, events], list: { ...placed, rows: [], found: 0, rest: null } });
  const links = tagged(classed(host, "questions")[0], "a").filter(one => one.textContent === "case 7").map(one => readAddress(one.attributes.href));
  assert.deepEqual(links.map(({ page, state }) => [page, state.question, state.study, state.case, state.run]),
    [["case", "joined", undefined, undefined, "1"], ["run", "events", undefined, undefined, "2"], ["case", "grown", "1", "3", undefined]]);
});

test("the tabs stand in the order that NetLab gives", async () => {
  const joined = list("a-static", "link", 4, { time_questions: ["zt"] }), middle = list("middle", "node", 3);
  const { host } = await results({ questions: ["zt", "middle", "a-static"].map(name => question(name)), lists: [joined, middle], tabs: [{ question: "a-static", study: 0 }, { question: "middle", study: 0 }], list: { ...joined, rows: [], found: 0, rest: null } });
  assert.deepEqual(classed(host, "segmented")[0].children.map(one => one.textContent), ["One link fails (4)", "One node fails (3)"]);
});

test("no scale stands beside failures whose loss was not recorded", async () => {
  const one = list("bgp", "link", 1), row = { ...lost("a-b", 0), after: null, readings: { after: cut(null, "not_recorded"), during: cut(null, "not_recorded") } };
  const shown = async row => classed((await results({ questions: [question("bgp")], lists: [one], list: { ...one, rows: [row], found: 1, rest: null } })).host, "bars").length;
  assert.deepEqual([await shown(row), await shown(lost("a-b", 0))], [0, 2]);
});

test("the only run of a question opens at once, unless a limit is broken or the person comes back from it", async () => {
  const { opened, host, asked } = await results({ only_run: { question: "nights", study: 0, run: 4 } });
  assert.deepEqual([opened, host.children.length], [[["run", { record: "a.run.json", question: "nights", study: null, run: 4 }, { replace: true }]], 1]);
  assert.deepEqual(asked.map(([path, { view, open_run }]) => [path, view, open_run]), [["/screens/record", "failures", true]]);
  const one = list("nights", null, 1, { several_events: true }), row = { case: 4, draw: null, readings: { peak: exact(0.3) } };
  const answer = { questions: [question("nights", { type: "loss_over_time", broken: [line("finish_by 1 h: missed", null, false, [fact("finish_by 1 h", "Late")])] })], lists: [one], list: { ...one, rows: [row], found: 1, rest: null } };
  for (const [state, wanted] of [[{}, true], [{ list: "1" }, undefined], [{ find: "4" }, undefined], [{ answer: "nights" }, undefined]]) {
    const { opened, host, asked } = await results(answer, { state });
    assert.deepEqual([opened, asked[0][1].open_run, tagged(classed(host, "losses")[0], "a")[0].textContent], [[], wanted, "Run 4"]);
  }
});

test("the loss curve plots every run and only the outlier's volume bar is broken", async () => {
  const one = list("nights", null, 3, { several_events: true });
  const row = (run, approx, broken) => ({ run, lost: { approx, exact: String(approx), unit: ["Gb/s", "s"] }, bar: { approx: approx / 100 }, broken, reading: exact(approx), readings: {} });
  const points = [0.8, 0.3, 0].map((approx, run) => ({ run, share: { approx, exact: String(approx), unit: null }, reading: exact(approx) }));
  const { host } = await results({
    questions: [question("nights", { type: "loss_over_time" })],
    lists: [one], list: { ...one, rows: [], found: 3 },
    course: { question: "nights", study: 0, count: 3, schedule: true },
    course_runs: { rows: [row(0, 100, true), row(1, 10, false)], remaining: 1, lost: read(100, 3),
      curves: { during: { ...read(0.8, 3), points }, after: { ...read(null, 0, { total: 3, gaps: [{ kind: "not_recorded", count: 3 }] }), points: [] } } },
  });
  const [biggest, next] = classed(host, "bar");
  assert.deepEqual([tagged(biggest, "path").length, tagged(next, "path").length], [1, 0]);
  const [curve] = tagged(host, "polyline");
  assert.deepEqual(curve.attributes.points.split(" ").map(point => point.split(",")[0]), ["0", "50", "100"]);
});

test("the work deadline keeps the range of possible finishes and the time left in one early run", async () => {
  const one = list("nights", null, 1, { several_events: true });
  const time = seconds => ({ exact: `${seconds}/1`, approx: seconds, unit: "s" });
  for (const [finish, shown] of [
    [{ in_time: null, in_time_bounds: [exact(0).value, exact(1).value], runs: { stopped: 1 }, text: "finish_by 300 s: not known, the run stopped before it" },
      "0%–100% · Stopped 1/1"],
    [{ in_time: exact(1).value, in_time_bounds: [exact(1).value, exact(1).value], runs: { in_time: 1 }, slack: time(30), text: "finish_by 300 s: met, work ended 30 s before" },
      "100% · 30 s early"],
  ]) {
    const { host } = await results({
      questions: [question("nights", { type: "loss_over_time" })], lists: [one], list: { ...one, rows: [], found: 1 },
      course: { question: "nights", study: 0, count: 1, schedule: false },
      course_runs: { rows: [], remaining: 0, lost: read(0, 0), finish: { ...finish, finish_by: time(300) } },
    });
    const deadline = tagged(classed(host, "failures")[0], "p")[0];
    assert.equal(deadline.textContent, `Finish by 300 s · ${shown}`);
    assert.deepEqual(tipsIn(deadline), [[shown, finish.text]]);
  }
});

test("the results of a folder are listed when no model is open", async () => {
  const files = [{ name: "results-1/1.run.json", kind: "run", model: "net.yaml", status: "completed", changed: 0 }, { name: "s/plan.json", kind: "plan", model: "study.yaml", status: null, changed: 0 }];
  const { host, asked } = await results({}, { state: { record: undefined }, files });
  assert.deepEqual(asked, [["/results", { model: null }]]);
  assert.deepEqual(tagged(host, "tr").slice(1).map(row => [row.children[0].textContent, row.children[2].textContent]), [["net.yaml", "completed"], ["study.yaml", "Study"]]);
  assert.equal((await results({}, { state: { record: undefined } })).host.textContent, "No results");
  assert.match((await results({}, { state: { record: undefined }, files, truncated: true })).host.textContent, /Newest 2$/);
});

test("a run that was stopped before its first record shows its count, above the earlier results of the model", async () => {
  const job = { id: "j", status: "cancelled", model: "net.yaml", rows: [{ name: "a" }, { name: "b" }] }, project = { job, rows: [] };
  const files = [{ name: "results-1/1.run.json", kind: "run", model: "net.yaml", status: "completed", changed: 0 }];
  const shown = (stopped, files) => results({}, { state: { record: undefined, file: "net.yaml", stopped }, project, files });
  assert.equal((await shown("j", [])).host.textContent, "Stopped · 0 of 2 runs finished");
  const { host, moves } = await shown("j", files);
  assert.match(host.textContent, /^Stopped · 0 of 2 runs finished.*net\.yaml/);
  assert.deepEqual([tagged(host, "tr").length, moves], [2, []]);
  // Once the server has another run, the address leads to the newest results again.
  assert.deepEqual((await shown("before", files)).moves[0][0], { file: null, stopped: null, record: "results-1/1.run.json" });
});

test("Results uses the current study of the open model and lists its published rows", async () => {
  const job = { model: "net.yaml", rows: [{ name: "a", status: "completed", record: { path: "results-1/1.run.json" } }, { name: "b" }] };
  const project = { job: null, rows: [{ name: "other", record: "old.run.json", status: "completed" }] };
  const shown = async (file, running) => (await results({}, { state: { record: undefined, file }, project, job, running })).host.textContent;
  assert.deepEqual([await shown("b/net.yaml", true), await shown("net.yaml", false)], ["No results", "No results"]);
  const text = await shown("net.yaml", true);
  assert.deepEqual([text.includes("completed"), text.includes("other")], [true, false]);
});

test("the results of a model open with the newest, and the earlier ones are in a list with their time and outcome", async () => {
  const files = [{ name: "b.run.json", kind: "run", status: "failed", changed: Date.UTC(2026, 11, 27, 12) }, { name: "a.run.json", kind: "run", status: "completed", changed: Date.UTC(2026, 11, 26, 12) }];
  const { moves, asked } = await results({}, { state: { record: undefined, file: "net.yaml" }, files });
  assert.deepEqual([asked, moves], [[["/results", { model: "net.yaml" }]], [[{ file: null, stopped: null, record: "b.run.json" }, { replace: true }]]]);

  const { host, opened } = await results({ questions: [question("q")], lists: [] }, { files }), [picker] = tagged(host, "select");
  assert.deepEqual(picker.children.map(one => [one.attributes.value, one.attributes.selected !== undefined, one.textContent.replace(/\d\d:\d\d/, "time")]),
    [["b.run.json", false, "27 Dec 2026, time · failed"], ["a.run.json", true, "26 Dec 2026, time · completed"]]);
  picker.value = "b.run.json";
  picker.listeners.change();
  assert.deepEqual(opened, [["results", { record: "b.run.json" }]]);
  // Two of one minute and outcome differ by the second, and two of one second by the name.
  const at = Date.UTC(2026, 11, 27, 12, 0, 5), near = [["a.run.json", at], ["b.run.json", at + 9000], ["c.run.json", at + 9000]].map(([name, changed]) => ({ name, kind: "run", status: "completed", changed }));
  const labels = tagged((await results({ questions: [question("q")], lists: [] }, { files: near })).host, "select")[0].children.map(one => one.textContent.replace(/, \d\d:/, ", "));
  assert.deepEqual(labels, ["27 Dec 2026, 00:05 · completed", "27 Dec 2026, 00:14 · b.run.json · completed", "27 Dec 2026, 00:14 · c.run.json · completed"]);
  // One result needs no list.
  assert.deepEqual(tagged((await results({ questions: [question("q")], lists: [] }, { files: files.slice(1) })).host, "select"), []);
});

const reading = (before, after, reason = null) => ({ before: before === null ? null : { approx: before, unit: null }, after: after === null ? null : { approx: after, unit: null }, delta: reason === null ? { approx: after - before, unit: null } : null, reason });
const saved = (name, model, day) => ({ id: `id-${name}`, name, model, kind: "run", status: "completed", changed: Date.UTC(2026, 11, day, 12) });
const two = () => {
  const links = list("lost", "link", 2);
  return { questions: [question("lost")], lists: [links], list: { ...links, rows: [lost("a-b", 0.25), { ...lost("b-c", 0), case: 2 }], found: 2, rest: null } };
};

test("another run stands below each figure and in a column of the list", async () => {
  const files = [saved("b.run.json", "net.yaml", 27), saved("a.run.json", "net.yaml", 26), saved("c.run.json", "old/net.yaml", 25), saved("d.run.json", "big.yaml", 24)];
  const compared = host => {
    assert.match(classed(host, "versus")[0].textContent, /Comparing…/);
    return { other_revision: "two", warnings: [], changes: [{ path: ["demands", "d", "rate"], before: 8, after: 7 }],
      lists: [{ question: "lost", study: 0, reason: null, warnings: ["Equal seeds do not guarantee equal failures."], theirs: {}, metrics: { after: reading(0.25, 0.1) }, rows: [{ case: 1, after: reading(0.25, 0.1) }], added: 1 }] };
  };
  const { host, moves, asked, pins, visit } = await results(two(), { files, state: { versus: "d.run.json" }, compared });
  const [, picker] = tagged(host, "select");
  assert.deepEqual(picker.children.map(one => one.tag === "optgroup" ? [one.attributes.label, ...one.children.map(each => each.attributes.value)] : one.textContent),
    ["Choose a run", ["This model", "b.run.json"], ["Other models", "c.run.json", "d.run.json"]]);
  assert.deepEqual(asked.at(-1), ["/screens/compare", { id: "a", revision: "one", other: "id-d.run.json" }]);
  // The address keeps the version that was compared, and the frame checks both records.
  assert.deepEqual([pins, visit.compared.revision], [[{ versus_revision: "two" }], "two"]);
  assert.deepEqual(classed(host, "vs").map(one => one.textContent), ["big: up to 10.0%"]);
  const [table] = classed(host, "losses");
  assert.deepEqual(table.children[0].children[0].children.map(one => one.textContent).slice(0, 3), ["Failed link", "Lost traffic after convergence", "big"]);
  assert.deepEqual(classed(table, "other").slice(1).map(one => one.textContent), ["10.0%", "–"]);
  assert.match(classed(host, "versus")[0].textContent, /1 failure only in big1 change in the modeldemands\.d\.rate · 8 → 7/);
  // A warning about the comparison stands with it, and not among those of this record.
  assert.match(classed(classed(host, "versus")[0], "compared")[0].textContent, /Equal seeds/);
  assert.deepEqual(classed(host, "warnings"), []);
  picker.value = "c.run.json";
  picker.listeners.change();
  assert.deepEqual(moves, [[{ versus: "c.run.json", versus_revision: null }]]);
});

test("another tab and search read ranked rows without comparing the records again", async () => {
  const first = two(), nodes = list("nodes", "node", 1), row = { ...lost("A", 0), causes: [{ kind: "node", address: "A" }] };
  const files = [saved("a.run.json", "net.yaml", 26), saved("b.run.json", "small.yaml", 25)];
  const answer = { ...first, questions: [...first.questions, question("nodes")], lists: [...first.lists, nodes] };
  const readingOf = (question, share) => ({ question, study: 0, reason: null, warnings: [], show_losses: true,
    theirs: {}, metrics: { after: reading(0, share) }, rows: [{ case: 1, their_after: exact(share) }] });
  const compared = () => ({ other_revision: "two", changes: [], warnings: [], lists: [readingOf("lost", 0.1), readingOf("nodes", 0.2)] });
  const read = ({ question, compare }) => {
    if (question === "nodes") return { list: { ...nodes, rows: [row], found: 1, rest: null } };
    if (compare) return { list: { ...first.list, rows: [...first.list.rows].reverse() } };
  };
  const { host, navigate, asked, visit } = await results(answer, { files, state: { versus: "b.run.json" }, compared, read });
  assert.equal(tagged(classed(host, "losses")[0], "tbody")[0].children[0].children[0].textContent, "b-c");
  await navigate({ question: "nodes", study: 0, versus_revision: "two" });
  assert.deepEqual(classed(classed(host, "losses")[0], "other").map(one => one.textContent), ["small", "20.0%"]);
  await navigate({ find: "A", all: true });
  assert.deepEqual(classed(classed(host, "losses")[0], "other").map(one => one.textContent), ["small", "20.0%"]);
  assert.equal(visit.compared.revision, "two");
  assert.equal(asked.filter(([path]) => path === "/screens/compare").length, 1);
  assert.deepEqual(asked.filter(([path]) => path === "/screens/record").slice(1).map(([, body]) =>
    [body.question, body.query, body.limit, body.compare]), [
    [undefined, undefined, 40, { id: "id-b.run.json", revision: "two" }],
    ["nodes", undefined, 40, { id: "id-b.run.json", revision: "two" }],
    ["nodes", "A", 1000, { id: "id-b.run.json", revision: "two" }],
  ]);
});

test("incomparable runs say why and keep the readings that they have", async () => {
  const files = [saved("a.run.json", "net.yaml", 26), saved("b.run.json", "net.yaml", 25), saved("c.run.json", "old/net.yaml", 25)], reason = "different offered traffic";
  const reply = more => () => ({ other_revision: "two", warnings: [], changes: [], lists: [{ question: "lost", study: 0, reason: null, unanswered: [], warnings: [], theirs: {}, added: 0, ...more }] });
  const said = async (versus, more) => {
    const { host, asked } = await results(two(), { files, state: { versus, versus_revision: "two" }, compared: reply(more) });
    assert.equal(asked.at(-1)[1].other_revision, "two");
    const notices = classed(classed(host, "versus")[0], "note");
    assert.ok(notices.every(one => one.children.some(child => child.dataset && Object.hasOwn(child.dataset, "tip"))));
    return [notices.map(one => one.textContent), classed(host, "vs").map(one => one.textContent), tipsIn(...notices)];
  };
  assert.deepEqual(await said("b.run.json", { metrics: { after: reading(0.25, 0.1, reason) }, rows: [{ case: 1, after: reading(0.25, 0.1, reason) }] }),
    [["Not compared"], ["other run: up to 10.0%"], [["Not compared", "No comparison: different offered traffic"]]]);
  // A difference that stands beside another rounding of the traffic says so.
  const quantum = ["1/8192", "1/4096"].map(exact => ({ exact, approx: 0.0002, unit: "Gb/s" })), moved = { exact: "1/8192", approx: 0.0001220703125, unit: "Gb/s" };
  const [rounded, , roundingTips] = await said("b.run.json", { rounding: { quantum, moved, text: "unused" }, metrics: { after: reading(0.25, 0.1) }, rows: [] });
  assert.deepEqual(rounded, ["Rounding step 1/8192 → 1/4096 Gb/s · Moved 0.0001221 Gb/s"]);
  assert.deepEqual(roundingTips, [[rounded[0], "Amounts rounded by 1/8192 and 1/4096 Gb/s, which moved 0.0001221 Gb/s to other pairs"]]);
  // A model of the same name in another folder is called by its path.
  // Which of the two has no answer is said by its name on the page.
  const lacking = async (versus, ...unanswered) => {
    const [[line], [figure]] = await said(versus, { reason: "of the API", unanswered, metrics: { after: reading(0.25, null, "of the API") }, rows: [] });
    return [line, figure];
  };
  assert.deepEqual(await lacking("c.run.json", { run: "after", lacks: "answers", reason: "did not find expected key." }), ["Not compared", "old/net.yaml: –"]);
  assert.deepEqual(await lacking("b.run.json", { run: "after", lacks: "question", reason: null }), ["Not compared", "other run: –"]);
  assert.deepEqual(await lacking("b.run.json", { run: "after", lacks: "study", reason: null }), ["Not compared", "other run: –"]);
  assert.deepEqual(await lacking("b.run.json", { run: "before", lacks: "answer", reason: "too many cases" }), ["Not compared", "other run: –"]);
  assert.deepEqual(await lacking("b.run.json", ...["before", "after"].map(run => ({ run, lacks: "answer", reason: null }))), ["Not compared", "other run: –"]);
});

test("a second run that ended early says so at its number, and the line above says whose window is short", async () => {
  const files = [saved("a.run.json", "net.yaml", 26), saved("b.run.json", "net.yaml", 25)], gaps = [{ kind: "stopped", count: 4 }];
  const compared = () => ({ other_revision: "two", warnings: [], changes: [], lists: [{ question: "lost", study: 0, reason: "incomplete time window", unanswered: [], warnings: [], added: 0, stopped: { before: 0, after: 4 },
    theirs: { after: read(null, 1, { total: 5, gaps }) }, metrics: { after: reading(0.25, 0, "incomplete time window") }, rows: [{ case: 1, after: reading(0.25, null, "incomplete time window"), their_after: cut(null) }] }] });
  const { host } = await results(two(), { files, state: { versus: "b.run.json", versus_revision: "two" }, compared });
  assert.deepEqual(classed(host, "vs").map(one => one.textContent), ["other run: – · no loss in 1 of 5, 4 not reached"]);
  assert.equal(classed(classed(host, "versus")[0], "note")[0].textContent, "Not compared");
  assert.deepEqual(classed(classed(host, "losses")[0], "other").slice(1).map(one => one.textContent), ["Not reached", "–"]);
});

test("the fullest links of a second run stand in the column, or why there are none", async () => {
  const files = [saved("a.run.json", "net.yaml", 26), saved("b.run.json", "net.yaml", 25)], full = { link: "x-y", from: "x", to: "y", load: 1, capacity: 1, share: 0.5, ties: 0, over_limit: null };
  const links = list("lost", "link", 2), calm = { ...links, summary: { ...links.summary, after: read(0, 2), fullest: full, utilization: read(0.5, 2) } };
  const answer = { questions: [question("lost")], lists: [calm], list: { ...calm, rows: [filled("a-b", full), { ...filled("b-c", full), case: 2 }], found: 2, rest: null } };
  const shown = async (fullest, ...rows) => {
    const compared = () => ({ other_revision: "two", warnings: [], changes: [], lists: [{ question: "lost", study: 0, reason: null, unanswered: [], warnings: [], added: 0, theirs: { fullest }, metrics: {}, rows: rows.map((their_fullest, i) => ({ case: i + 1, their_fullest })) }] });
    const { host } = await results(answer, { files, state: { versus: "b.run.json", versus_revision: "two" }, compared });
    return [classed(host, "vs").map(one => one.textContent), classed(classed(host, "losses")[0], "other").slice(1).map(one => one.textContent)];
  };
  assert.deepEqual(await shown(read(0.973, 2), exact(0.973), exact(0.25)), [["other run: up to 97.3%"], ["97.3%", "25.0%"]]);
  const gap = told({ kind: "not_recorded", count: 1 }), none = { value: null, bound: null, gap };
  assert.deepEqual(await shown(read(null, 0, { total: 2, gaps: [{ ...gap, count: 2 }] }), none, none), [["other run: Not recorded"], ["Not recorded", "Not recorded"]]);
  assert.deepEqual(await shown(read(0.25, 1, { bound: "at_least", total: 2, gaps: [gap] }), exact(0.25), none), [["other run: at least 25.0% · 1 not recorded"], ["25.0%", "Not recorded"]]);
});

test("readings of two runs stand beside each other as each of them is written alone", async () => {
  const files = [saved("a.run.json", "net.yaml", 26), saved("b.run.json", "net.yaml", 25)];
  const amount = (exact, unit = null) => { const [top, bottom] = exact.split("/").map(Number); return { exact, approx: top / bottom, unit }; };
  const known = value => ({ value, bound: "exact", gap: null }), all = value => ({ ...read(null, 2), value, bound: "exact" }), pair = (before, after) => ({ before, after, delta: amount("1/1000"), reason: null });
  const shown = async (summary, row, theirs) => {
    const plain = list("lost", "link", 2), links = { ...plain, units: { rate: "Gb/s", time: "s" }, summary: { ...plain.summary, ...summary } };
    const compared = () => ({ other_revision: "two", warnings: [], changes: [], lists: [{ question: "lost", study: 0, reason: null, unanswered: [], warnings: [], added: 0, theirs: {}, metrics: {}, ...theirs }] });
    const { host } = await results({ questions: [question("lost")], lists: [links], list: { ...links, rows: [row], found: 1, rest: null } }, { files, state: { versus: "b.run.json", versus_revision: "two" }, compared });
    const cells = classed(host, "losses")[0].children[1].children[0].children.filter(one => one.attributes.class?.startsWith("number"));
    return [classed(host, "metric").filter(one => one.attributes["data-metric"] !== "loss_before").map(one => [one.attributes["data-metric"], one.children[1].textContent, classed(one, "vs")[0]?.textContent.replace("other run: ", "")]), cells.map(one => one.textContent)];
  };
  // The loss of a failure: in the figure of the list and in its row, where only the comparison has the second run.
  const [one, two] = [amount("4/15"), amount("273/1024")], row = { ...lost("a-b", one.approx), base: amount("1/3") };
  const own = { ...row, readings: { ...row.readings, after: known(one) } };
  assert.deepEqual(await shown({ after: { ...all(one), base: amount("0/1") } }, own, { metrics: { after: pair(one, two) }, rows: [{ case: 1, after: pair(one, two) }] }),
    [[["loss_after", "up to 26.7%", "up to 26.7%"]], ["26.7%", "26.7%"]]);
  assert.deepEqual(await shown({ after: { ...all(one), base: one } }, own, { metrics: { after: pair(one, one), healthy: pair(one, one) }, rows: [{ case: 1, after: pair(one, one) }] }),
    [[["loss_after", "up to 26.7%", "up to 26.7%"], ["loss_healthy", "26.7%", "26.7%"]], ["26.7%", "26.7%"]]);
  // The fullest link, a time, a multiple of the path and the traffic without a path, each beside its own.
  const [full, fuller] = [amount("8192/10241"), amount("4/5")], link = { link: "x-y", from: "x", to: "y", load: 1, capacity: 1, share: full.approx, ties: 0, over_limit: null };
  const calm = filled("a-b", link), [figures, cells] = await shown({ after: { ...all(amount("0/1")), base: amount("0/1") }, fullest: link, utilization: all(full), convergence: { ...all(amount("3/1", "s")), same: true }, excused: 1 / 3, stretch: { ...lost("a-b", 0), most: 5 / 4, share: 0.99 } },
    { ...calm, readings: { ...calm.readings, utilization: known(full) } },
    { theirs: { fullest: all(fuller), convergence: { ...all(amount("30004/10000", "s")), same: true } }, rows: [{ case: 1, fullest: pair(full, fuller), their_fullest: known(fuller) }],
      metrics: { excused: pair(amount("1/3", "Gb/s"), amount("1/3", "Gb/s")), stretch: pair(amount("5/4"), amount("12504/10000")), convergence: pair(amount("3/1", "s"), amount("30004/10000", "s")) } });
  assert.deepEqual(cells, ["80.0%", "80.0%"]);
  assert.deepEqual(figures.slice(1), [["convergence", "3 s", "3 s"], ["utilization", "up to 80.0%", "up to 80.0%"], ["case_stretch", "up to 1.25×", "up to 1.25×"], ["excused", "up to 333 Mb/s", "up to 333 Mb/s"]]);
});

test("results that cannot be compared leave this record on the screen", async () => {
  const files = [saved("a.run.json", "net.yaml", 26), saved("b.run.json", "net.yaml", 25)];
  const fail = error => () => { throw Object.assign(new Error("The record is damaged."), error); };
  const { host } = await results(two(), { files, state: { versus: "b.run.json" }, compared: fail({ code: "record-damaged" }) });
  assert.match(classed(host, "versus")[0].textContent, /The record is damaged\./);
  assert.equal(classed(host, "losses").length, 1);
  await assert.rejects(results(two(), { files, state: { versus: "b.run.json" }, compared: fail({ code: "comparison_changed" }) }), { code: "comparison_changed" });
  const gone = await results(two(), { files, state: { versus: "x.run.json" } });
  assert.deepEqual([gone.said, gone.asked.some(([path]) => path === "/screens/compare")], [["The comparison record is missing from this folder, so choose another record."], false]);
});

test("the tab of a question says that its failures are simulated, up to the end of the run", async () => {
  const links = list("lost", "link", 2, { ask: { question: "lost" }, ask_runs: 2 }), nodes = list("dark", "node", 2);
  const answer = { questions: [question("lost"), question("dark")], lists: [links, nodes], list: { ...links, rows: [lost("a-b", 0.25)], found: 1, rest: null } };
  const labels = host => classed(host, "segmented")[0].children.map(one => one.textContent);
  const { host, end } = await results(answer, { simulating: { question: "lost", model: "net.yaml" } });
  assert.deepEqual(labels(host), ["One link fails (2) · simulating", "One node fails (2)"]);
  const start = () => tagged(host, "button").find(one => one.textContent === "Simulate");
  assert.equal(start().attributes.disabled, "");
  await end();
  assert.deepEqual([labels(host), start().attributes.disabled], [["One link fails (2)", "One node fails (2)"], undefined]);
  // A run of another model says nothing about this record.
  assert.deepEqual(labels((await results(answer, { simulating: { question: "lost", model: "other.yaml" } })).host), ["One link fails (2)", "One node fails (2)"]);
});

test("a row of a plan says its state, or why its record cannot be read", () => {
  const row = (more, rule, message = "whole reason") => planned({ row: "a", record: null, revision: null, status: null, issues: rule ? [{ rule, message }] : [], ...more });
  assert.deepEqual(row({ record: "s/a.run.json", revision: "r", status: "completed" }), { name: "a", record: "s/a.run.json", content_sha256: "r", status: "completed" });
  // The record in the place of the planned one can be of a refused run.
  assert.deepEqual(["record-foreign", "topology-unknown"].map(rule => row({ status: "refused" }, rule).status), ["The record is not the one that the study saved", "refused"]);
  assert.deepEqual([row({}, "record-reading"), row({}, "record-not-published"), row({}, "other")].map(one => one.status), ["Reading…", "Not finished", "whole reason"]);
});

test("a record notice names each recorded problem", () => {
  for (const [status, label] of Object.entries({
    refused: "Run refused", timeout: "Run timed out", failed: "Run failed", not_answered: "Run not answered",
  })) {
    const card = recordNotice({}, { status, issues: [], source: null, no_questions: false });
    assert.equal(card.textContent, label);
  }
});

test("records with equal reasons share one card and keep distinct links", () => {
  const message = "The input is too long. " + "x".repeat(9000);
  const notices = ["one", "two", "three"].map((row, i) => ({
    row, status: "refused", no_questions: false, source: null,
    issues: [{ message, places: [{ file: i === 1 ? "new.recipe.yaml" : "old.yaml", line: 4, column: 1 }] }],
  }));
  const addresses = [];
  const cards = recordNotices({ href(page, state) { addresses.push(state.file); return writeAddress(page, state); } },
    { rows: notices, total: 26 });
  const groups = cards.children.filter(child => child.tag === "section");
  assert.equal(groups.length, 1);
  assert.match(groups[0].textContent, /one, two, three/);
  const list = groups[0].children.find(child => child.tag === "ul");
  assert.equal(list.children.length, 1);
  const [details] = list.children[0].children;
  assert.equal(details.tag, "details");
  assert.equal(details.children[0].tag, "summary");
  assert.ok(details.children[0].textContent.length < 300);
  assert.equal(details.children[1].textContent, message);
  assert.deepEqual(addresses, ["old.yaml", "new.recipe.yaml"]);
  assert.match(cards.textContent, /3 of 26 runs shown/);
});


function noticeCards(...records) {
  return recordNotices({}, {
    total: records.length,
    rows: records.map(([status, issue], i) => ({
      row: `row-${i + 1}`, status, source: null, no_questions: false, issues: [issue],
    })),
  }).children.filter(node => node.tag === "section").map(node => node.textContent);
}

test("records with different refusal reasons have separate cards", () => {
  assert.deepEqual(noticeCards(
    ["refused", { message: "Capacity must be positive." }],
    ["refused", { message: "Delay is missing." }],
  ), ["row-1Run refusedCapacity must be positive.", "row-2Run refusedDelay is missing."]);
});

test("records with the same reason and different statuses have separate cards", () => {
  const issue = { message: "The run could not continue." };
  assert.deepEqual(noticeCards(["refused", issue], ["timeout", issue]),
    ["row-1Run refusedThe run could not continue.", "row-2Run timed outThe run could not continue."]);
});

test("missing input names distinguish reasons even when no message was recorded", () => {
  const issue = (...names) => ({ rule: "missing_input", names });
  assert.deepEqual(noticeCards(
    ["not_answered", issue("rate", "delay")],
    ["not_answered", issue("delay", "rate")],
    ["not_answered", issue("rate")],
  ), ['row-1, row-2Run not answeredMissing inputs: "delay", "rate"', 'row-3Run not answeredMissing inputs: "rate"']);
});

test("the greatest of several measured values reads as its own row, and only an unknown value is rounded outward", () => {
  // The share is 97.2222…%.
  const share = more => ({ value: { exact: "35/36", approx: 35 / 36 }, bound: "exact", gaps: [], ...more });
  assert.equal(readingText(share()), "97.2%");
  assert.equal(readingText(share(), { largest: true }), "up to 97.2%");
  assert.equal(readingText(share({ bound: "at_most" }), { largest: true }), "up to 97.3%");
  assert.equal(readingText({ ...share(), value: { exact: "35/36", approx: 35 / 36 }, bound: "at_least" }, { largest: true }), "at least 97.2%");
  assert.equal(greatest(time(18.000004, "ms"), 18.000004), "up to 18 ms");
  // These say themselves on which side the value is, and nothing is no greatest value.
  assert.deepEqual([1e-9, 1 - 1e-9, 0].map(value => greatest(percent(value), value)), ["<0.000001%", ">99.999999%", "0%"]);
});

test("a run of an earlier model says so and leads to the run of the model as it is now", async () => {
  const change = (name, current) => ({ name, recorded: ["sha256:old"], current }), said = [];
  const file = { id: "1", name: "old/plan.json", kind: "plan", revision: "r", source: { name: "a.yaml", read: {} } };
  const saved = [{ name: "new/plan.json", kind: "plan", changed: 2, model_sha256: "sha256:now" }, { name: "old/plan.json", kind: "plan", changed: 1, model_sha256: "sha256:old" }];
  const notice = async (changes, files = saved, more = {}) => {
    const visit = Object.assign(createVisit(async path => path === "/results" ? { files } : { changes }), { record: file }, more);
    const versions = createInputVersions(() => {}, { open: one => said.push(one.name), again: () => said.push("again") });
    await versions.read(visit);
    const { children: [line, actions] } = versions.root, menu = actions.children.at(-1);
    assert.equal(menu.textContent, "⋯", "a phone has the same actions in a menu");
    return { line: line.textContent, explained: line.children.some(one => one.dataset && Object.hasOwn(one.dataset, "tip")), buttons: actions.children.slice(0, -1) };
  };
  const { line, buttons } = await notice([change("a.yaml", "sha256:now")]);
  assert.deepEqual([line, buttons.map(one => one.textContent)], ["Model changed", ["Open the run of this model", "Run again", "Input versions"]]);
  for (const one of buttons.slice(0, 2)) one.listeners.click({ currentTarget: one });
  assert.deepEqual(said, ["new/plan.json", "again"]);
  // Without a run of the model as it is now there is only another run. An input beside the model is counted.
  const alone = await notice([change("a.yaml", "sha256:other"), change("map.csv", null)]);
  assert.deepEqual([alone.line, alone.buttons.map(one => one.textContent)], ["Model changed · 1 other input affected", ["Run again", "Input versions"]]);
  // A model that is gone, and another input, are named without their folders.
  assert.equal((await notice([change("a.yaml", null)])).line, "a.yaml · Unavailable");
  const input = await notice([change("maps/map.csv", "sha256:now")]);
  assert.deepEqual([input.line, input.explained, input.buttons.map(one => one.textContent)],
    ["map.csv · Changed", true, ["Input versions"]]);
  // The other run can be of an earlier text of this model, or of another file.
  const compared = { id: "2", name: "other/plan.json", kind: "plan", revision: "r", source: { name: "a.yaml", read: {} } };
  const beside = async (name, source) => {
    const visit = Object.assign(createVisit(async (path, { id }) => ({ changes: id === "2" ? [change(name, "sha256:now")] : [] })), { record: file, compared: { ...compared, source: { name: source } } });
    const versions = createInputVersions(() => {}, { open() {}, again() {}, restore() {} });
    await versions.read(visit);
    return [versions.root.children[0].textContent, versions.root.children[1].children[0].textContent];
  };
  assert.deepEqual(await beside("a.yaml", "a.yaml"), ["a.yaml · Changed", "Input versions"]);
  assert.deepEqual(await beside("b.yaml", "b.yaml"), ["b.yaml · Changed", "Input versions"]);
  assert.deepEqual(runLabels(saved, "sha256:now").map(([name, label]) => [name, label.endsWith("as the model is now")]), [["new/plan.json", true], ["old/plan.json", false]]);
  const libraryChanged = runLabels([{ ...saved[0], id: "new" }], "sha256:now", new Map([["new", "parts.yaml changed"]]));
  assert.match(libraryChanged[0][1], /^parts\.yaml changed · /);
});

test("nothing is said of a run of the present model, and its text can still be taken", async () => {
  const file = { id: "1", name: "a.run.json", kind: "run", revision: "r", source: { name: "a.yaml", read: {} } };
  const restored = [];
  const visit = Object.assign(createVisit(async () => ({ changes: [] })), { record: file });
  const versions = createInputVersions(() => {}, { open() {}, again() {}, restore: async one => restored.push(one) });
  versions.offer(visit);
  assert.equal(versions.root.hidden, true, "nothing stands there before the inputs have been compared");
  await versions.read(visit);
  assert.equal(versions.root.hidden, true);
  const [[label, use]] = versions.restoring();
  assert.equal(label, "Use the model of this run");
  // Another address of the same record keeps what is said, and the action works for the visit of the moment.
  let changes = [{ name: "a.yaml", recorded: ["sha256:old"], current: "sha256:now" }];
  const answers = async (path, asked) => path === "/results" ? { files: [] } : asked.restore ? { text: "a", changed_inputs: [] } : { changes };
  const second = Object.assign(createVisit(answers), { record: file });
  await versions.read(second);
  const button = versions.root.children[1].children[1];
  assert.equal(button.textContent, label);
  const later = Object.assign(createVisit(answers), { record: file });
  second.end();
  versions.offer(later);
  assert.deepEqual([versions.root.hidden, versions.root.children[1].children[1]], [false, button]);
  await use();
  assert.deepEqual(restored, [later]);
  // A record without its model has nothing to offer.
  versions.offer(Object.assign(createVisit(async () => ({ changes: [] })), { record: { ...file, id: "2", source: null } }));
  assert.deepEqual([versions.root.hidden, versions.restoring()], [true, []]);
});

test("saved run names use Model's wording for failures and sizing in a recipe", () => {
  const changed = (path, recorded) => recordedDifference(null, { path, recorded, status: "changed" });
  assert.equal(changed(["recipe", 7, "add", "failures", "mix", "modes", 3, "failures", 0, "links"], "*"),
    "mix: Links fail whole");
  assert.equal(changed(["recipe", 4, "sizing", "headroom"], 1.5), "Headroom 1.5");
  assert.equal(changed(["study", "vars", "cap"], [8, 10, 16]), "cap: 8, 10, 16");
});

test("each check of the inputs tells the page which model is on disk, and none is marked while nobody knows", async () => {
  const file = { id: "1", name: "old/plan.json", kind: "plan", revision: "r", source: { name: "a.yaml", read: {} } };
  const saved = [{ name: "new/plan.json", kind: "plan", changed: 2, model_sha256: "sha256:new" }, { name: "old/plan.json", kind: "plan", changed: 1, model_sha256: "sha256:old" }];
  const marks = [], change = current => ({ name: "a.yaml", recorded: ["sha256:old"], current });
  let found = [];
  const visit = Object.assign(createVisit(async path => {
    if (path === "/results") return { files: saved };
    if (found === null) throw new Error("The folder cannot be read");
    return { changes: found };
  }), { record: file, modelRead: now => marks.push(runLabels(saved, now(saved)).filter(([, label]) => label.endsWith("as the model is now")).map(([name]) => name)) });
  const versions = createInputVersions(() => {}, { open() {}, again() {} });
  // The file goes from the old text to the new one and back, is removed, comes back and cannot be read.
  for (found of [[], [change("sha256:new")], [], [change(null)], [change("sha256:new")], null]) await versions.read(visit);
  assert.deepEqual(marks, [["old/plan.json"], ["new/plan.json"], ["old/plan.json"], [], ["new/plan.json"], []]);
});

test("a tooltip has the exact shares that stand beside each other, and their difference where there is one", () => {
  const known = (exact, bound = "exact") => ({ value: { exact }, bound }), read = (one, other, ...more) => exactShares(["This run", { ...one, value: { ...one.value, approx: 1 } }], ["other", { ...other, value: { ...other.value, approx: 1 } }], ...more).map(line => line.join(" "));
  assert.deepEqual(read(known("99256/100000"), known("99257/100000")), ["This run 99.256%", "other 99.257%", "Difference −0.001 pp"]);
  assert.deepEqual(read(known("99256/100000"), known("99257/100000"), false), ["This run 99.256%", "other 99.257%"]);
  assert.deepEqual(read(known("1/2", "at_least"), known("1/4")), ["This run at least 50%", "other 25%"]);
  assert.deepEqual(exactShares(["This run", null], ["other", known("1/4")]), []);
  const end = (one, other) => exactEnd({ value: { exact: one, approx: 1 } }, { value: { exact: other, approx: 1 } });
  assert.deepEqual([end("1/4", "1/4"), end("1/4", "2501/10000").at(-1)], [[], ["Difference", "−0.01 pp"]]);
});
