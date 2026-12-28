import assert from "node:assert/strict";
import { setImmediate } from "node:timers/promises";
import test from "node:test";
import { writeAddress } from "../../../netlab_ui/static/frame/address.js";
import { createVisit } from "../../../netlab_ui/static/frame/visit.js";
import { mount } from "../../../netlab_ui/static/pages/tables/page.js";
import { Node } from "./document.mjs";

const record = "results-study/1.run.json";
const plan = "results-study/plan.json";
const selection = { question: "duct-cut", study: "duct-down" };
const filters = [{ key: "coordinate:design", op: "eq", value: "shared" }];
const address = {
  record, revision: "record-revision", table: "cases",
  selection: JSON.stringify(selection), filters: JSON.stringify(filters),
};
const runs = [{ name: record, kind: "run" }];
const plans = [{ name: plan, kind: "plan" }];
const job = { id: "job-id", location: "/project/results-study", rows: [{}, {}] };
const planFile = { id: "plan-id", revision: "plan-revision", kind: "plan" };

function tables(request) {
  const host = new Node("section"), moves = [];
  const page = mount(host, {
    href: writeAddress,
    move: (state, options) => moves.push([state, options]),
    place: new AbortController().signal,
    refresh() {}, say(words) { moves.push(words); return () => {}; },
  });
  async function show(state, record) {
    const visit = createVisit(request);
    visit.record = record;
    await page.show(state, visit);
    return visit;
  }
  return { host, moves, show, actions: page.actions };
}

function cases(running) {
  return {
    progress: { running }, table: "cases", tables: [{ key: "cases", label: "Cases" }],
    selection, choices: [], available_columns: [], columns: [], rows: [], filters: [],
    sort: [], group_by: [], matched: 0, available: 0,
  };
}

const all = (node, tag) => (node.children ?? []).flatMap(one => [...one.tag === tag ? [one] : [], ...all(one, tag)]);

const toPlan = [{ record: plan, revision: null, cursor: null, snapshot: null }, { replace: true }];

test("Tables reads the active job and follows its published plan with the same filters", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const requests = [];
  let published = false;
  const { host, moves, show, actions } = tables(async (path, body) => {
    requests.push([path, body]);
    if (path === "/results") return { files: published ? plans : runs };
    if (path === "/project") return { job };
    return cases(!published);
  });
  const visit = await show(address, { kind: "run" });
  const query = {
    include_axes: true, limit: 100, selection, table: "cases", filters,
    snapshot: undefined, cursor: undefined, sort: [], group_by: [],
    pivot: undefined, value: undefined, load_ref: undefined,
  };
  const readJob = ["/screens/table", { job: job.id, ...query }];
  assert.deepEqual(requests, [["/results", {}], ["/project", undefined], readJob]);
  assert.match(host.textContent, /Reading results/);
  assert.equal(actions()[0].disabled, true);
  assert.deepEqual(moves, []);

  published = true;
  t.mock.timers.tick(650);
  await setImmediate();
  assert.deepEqual(requests.slice(3), [readJob, ["/results", {}]]);
  assert.deepEqual(moves, [toPlan]);
  visit.end();

  await show({ ...address, ...moves[0][0], revision: planFile.revision }, planFile);
  assert.deepEqual(requests.at(-1), ["/screens/table", {
    ...query, plan: planFile.id, plan_revision: planFile.revision, cursor: null, snapshot: null,
  }]);
  assert.equal(actions()[0].disabled, false);
});

test("Tables follows an already published plan without reading the old job", async () => {
  const requests = [];
  const { moves, show } = tables(async (path, body) => {
    requests.push([path, body]);
    return path === "/results" ? { files: plans } : { job };
  });
  await show({ ...address, cursor: "old-page", snapshot: "old-snapshot" }, { kind: "run" });
  assert.deepEqual(requests, [["/results", {}]]);
  assert.deepEqual(moves, [toPlan]);
});

test("the question chooser matches a missing state to the empty state and keeps other states distinct", async () => {
  const states = [[], [["down", "maintenance", "link-a"]], [["down", "maintenance", "link-b"]]];
  const choices = states.map((state, index) => ({ ...selection, state, label: `Choice ${index}` }));
  const options = node => [
    ...node.tag === "option" ? [node] : [],
    ...node.children.filter(child => child instanceof Node).flatMap(options),
  ];
  for (const [chosen, wanted] of [[selection, 0], [{ ...selection, state: states[2] }, 2]]) {
    const { host, show } = tables(async () => ({ ...cases(false), selection: chosen, choices }));
    await show({ ...address, record: plan }, planFile);
    const shown = options(host).filter(option => option.attributes.selected !== undefined && option.textContent.startsWith("Choice"));
    assert.deepEqual(shown.map(option => option.textContent), [`Choice ${wanted}`]);
  }
});

test("the question chooser marks the question of a selection without a study, and no other one when it has several", async () => {
  const options = node => [...node.tag === "option" ? [node] : [], ...node.children.filter(child => child instanceof Node).flatMap(options)];
  const choice = (question, study) => ({ question, study, state: [], label: study ? `${question} · ${study}` : question });
  const choices = [choice("cut", "one"), choice("cut", "two"), choice("time:", null)];
  for (const [question, wanted] of [["time:", ["time:"]], ["cut", ["cut"]], ["gone", ["gone"]]]) {
    const { host, show } = tables(async () => ({ ...cases(false), selection: { question }, choices }));
    await show({ ...address, record: plan }, planFile);
    const chosen = options(host).filter(option => option.attributes.selected !== undefined && option.textContent !== "None");
    assert.deepEqual(chosen.map(option => option.textContent), wanted);
  }
});

test("no column is offered before a record tells which table opens, and a choice about columns keeps the table", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const column = { key: "case", label: "Case", kind: "dimension" };
  const answer = (running, ready) => ({ ...cases(running), progress: { running, ready }, columns: [column], available_columns: [column] });
  let now = answer(true, 0);
  const { host, moves, show } = tables(async path => path === "/results" ? { files: runs } : path === "/project" ? { job: null } : now);
  const state = { record, revision: "record-revision" }, file = { id: "record-id", revision: "record-revision", kind: "run" };
  const heads = () => all(host, "th").length;
  const visit = await show(state, file);
  assert.deepEqual([heads(), host.textContent.includes("Reading results…")], [0, true]);
  for (const [running, ready, table] of [[true, 1, { table: "cases" }], [false, 2, {}]]) {
    now = answer(running, ready);
    t.mock.timers.tick(650);
    for (let i = 0; i < 5; i += 1) await setImmediate();
    all(host, "th")[0].children.find(one => one.tag === "button").listeners.click();
    assert.deepEqual(moves.pop(), [{ cursor: null, snapshot: null, ...table, sort: '[{"key":"case","order":"asc"}]' }, undefined]);
  }
  visit.end();
});

test("an order that does not fit the table leaves the address, and another refusal stays", async () => {
  const invalid = message => Object.assign(new Error(message), { code: "invalid" });
  let filtersFit = true;
  const { host, moves, show } = tables(async (path, body) => {
    if (path === "/results") return { files: runs };
    if (path === "/project") return { job: null };
    if (!filtersFit) throw invalid("Unknown filter");
    if (body.sort.length) throw invalid("Unknown order");
    return cases(false);
  });
  const state = { record, revision: "record-revision", sort: '[{"key":"case","order":"asc"}]' }, file = { id: "record-id", revision: "record-revision", kind: "run" };
  await show(state, file);
  const [clean, reset] = moves;
  assert.deepEqual(clean, [{ sort: null, cursor: null, snapshot: null }, { replace: true }]);
  assert.equal(reset.textContent, "Sort reset");
  assert.ok(Object.hasOwn(reset.dataset, "tip"));
  assert.equal(host.textContent.includes("Unknown order"), false);
  moves.length = 0;
  filtersFit = false;
  await show(state, file);
  assert.deepEqual([moves, host.textContent.endsWith("Unknown filterReload table")], [[], true]);
});
