// How the pages of the results write numbers, and what their addresses mean.
import assert from "node:assert/strict";
import { test } from "node:test";

import { readAddress, writeAddress } from "../../../netlab_ui/static/next/frame/address.js";
import { exactNumber, percent, ticks, volume } from "../../../netlab_ui/static/next/metrics/values.js";
import { up } from "../../../netlab_ui/static/next/pages/case/page.js";
import { demandsPanel, leafKey, linksPanel, lossPanel, nodesPanel, readLeaf } from "../../../netlab_ui/static/next/pages/case/panels.js";
import { createDraft } from "../../../netlab_ui/static/next/frame/draft.js";
import { createProposal, written } from "../../../netlab_ui/static/next/pages/case/proposal.js";
import { agree, simulate, undo } from "../../../netlab_ui/static/next/pages/case/simulate.js";
import { save } from "../../../netlab_ui/static/next/pages/model/save.js";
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
  assert.deepEqual(next.value(["study", "time_outputs"]), { delivery: true, loads: true, recovery: true });
});

/** A page whose model is `draft`, and what it says and asks for. */
function desk(draft, reply) {
  const said = [], asked = [], visit = Object.assign(value => value, { request: (path, body) => { asked.push([path, body]); return reply(path); } });
  const project = { inventory: [{ id: "7", name: "a.yaml", kind: "model" }] };
  return { said, asked, visit, app: { draft, state: {}, files: { project, beside: () => [] }, say: (...all) => said.push(all[0]), open() {} } };
}
const failure = { ask: { question: "static", causes: [{ element: { link: "ab" } }] }, source: { id: "7", row: "a" } };

test("Simulate leaves another draft alone, and says why NetLab refuses a question", async () => {
  const other = desk({ file: "b.yaml", changed: true, text: "mine" }, () => assert.fail("nothing is asked"));
  await simulate(other.app, failure, "A – B", other.visit);
  assert.deepEqual([other.said, other.app.draft.text], [["b.yaml has unsaved changes"], "mine"]);
  const refused = desk({ file: "a.yaml", id: "7", revision: "r", changed: true, text: file }, () => Promise.reject(new Error("AMES has no detection time")));
  await simulate(refused.app, failure, "A – B", refused.visit);
  assert.deepEqual(refused.said, ["AMES has no detection time"]);
  assert.deepEqual(refused.asked, [["/preview/over-time", { id: "7", revision: "r", text: file, inputs: [], libraries: [], results: [], name: "a", ...failure.ask }]]);
  const gone = desk({}, () => assert.fail("nothing is asked"));
  await simulate(gone.app, { ...failure, source: { id: null, row: "a" } }, "A – B", gone.visit);
  assert.deepEqual(gone.said, ["The model of this record is not in the project"]);
});

/** A project on disk with the draft of a page, whose files are { id: { name, text } }. `wait` runs while a file that a model names is read. */
function project(disk, wait = () => {}) {
  const draft = createDraft(), said = [], revision = id => `r:${disk[id].text}`;
  const app = {
    draft, state: {}, files: { beside: () => [{ id: "t", name: "table.csv", kind: "input" }] }, say: (...words) => said.push(words),
    async request(path, body) {
      if (path === "/source") return { text: disk[body.id].text, revision: revision(body.id) };
      if (path === "/input") { await wait(); return { revision: "t" }; }
      assert.equal(path, "/save");
      if (body.revision !== revision(body.id)) throw new Error("The source changed");
      disk[body.id].text = body.text;
      return { id: body.id, revision: revision(body.id) };
    },
  };
  return { app, said, open: id => draft.open({ id }, disk[id].name, app) };
}
const asked = "a: 1\nquestions: {}\n", first = { file: "a.yaml", id: "a", revision: `r:${asked}` };

test("Undo writes the old text into the file that Simulate has saved", async () => {
  const disk = { a: { name: "a.yaml", text: asked } }, { app, said, open } = project(disk);
  await open("a");
  await undo(app, first, asked, "a: 1\n");
  assert.equal(disk.a.text, "a: 1\n");
  assert.equal(said.at(-1)[0], "a.yaml is as it was before");
});

test("Undo leaves a copy of that file alone, also when the text is the same", async () => {
  const disk = { a: { name: "a.yaml", text: asked }, b: { name: "copy.yaml", text: asked } }, { app, said, open } = project(disk);
  await open("b");
  await undo(app, first, asked, "a: 1\n");
  assert.deepEqual([disk.a.text, disk.b.text, app.draft.text], [asked, asked, asked]);
  assert.match(said.at(-1)[0], /a\.yaml/);
});

test("Undo leaves a file alone that has changed since, on the page or on disk", async () => {
  const later = `${asked}# later\n`;
  for (const change of [app => app.draft.edit(later), async (app, disk, open) => { disk.a.text = later; await open("a"); app.draft.edit(asked); }, (app, disk) => { disk.a.text = later; }]) {
    const disk = { a: { name: "a.yaml", text: asked } }, { app, open } = project(disk);
    await open("a");
    await change(app, disk, open);
    const { text } = app.draft, kept = disk.a.text;
    await undo(app, first, asked, "a: 1\n");
    assert.deepEqual([disk.a.text, app.draft.text], [kept, text]);
  }
});

test("a save goes into the file whose text it has, also when another one is opened meanwhile", async () => {
  const disk = { a: { name: "a.yaml", text: "a: table.csv\n" }, b: { name: "b.yaml", text: "b: 1\n" } };
  const { app, open } = project(disk, () => open("b"));
  await open("a");
  app.draft.edit("a: table.csv\nc: 2\n");
  const saved = await save(app, app);
  assert.deepEqual([disk.a.text, disk.b.text, app.draft.text], ["a: table.csv\nc: 2\n", "b: 1\n", "b: 1\n"]);
  assert.deepEqual([saved.file, saved.id], ["a.yaml", "a"]);
});

const spf = { path: ["domains", "all", "spf_delay"], label: "SPF delay", unit: "s", target: "all" };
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
  const proposal = createProposal({ body: { text: file }, unsaved, first: { study: false, exists: false, required: [], times: [], ...first }, request, holds: () => "", onChange: ({ step }) => steps.push(step) });
  return { asked, steps, proposal, turn: () => new Promise(done => { setTimeout(done); }) };
}

test("a proposal shows its changes at once, and is ready when the simulator has checked them", async () => {
  const { asked, steps, proposal, turn } = proposing({ changes }), work = proposal.fill([]);
  assert.deepEqual(steps, ["checking"]);
  assert.deepEqual(proposal.state.next.value(["questions", "static-over-time", "horizon"]), 20);
  assert.deepEqual([asked.length, asked[0].path, asked[0].text], [1, "/preview/over-time/check", file]);
  asked[0].resolve({});
  await work;
  await turn();
  assert.deepEqual(steps, ["checking", "ready"]);
});

test("a refusal of the simulator is told, and a question of the file needs no check", async () => {
  const refused = proposing({ changes }), work = refused.proposal.fill([]);
  refused.asked[0].reject(Object.assign(new Error("ab has no metric"), { code: "invalid" }));
  await work;
  assert.deepEqual([refused.proposal.state.step, refused.proposal.state.problem, refused.proposal.state.code], ["refused", "ab has no metric", "invalid"]);
  const known = proposing({ changes: [], exists: true });
  await known.proposal.fill([]);
  assert.deepEqual([known.steps, known.asked, known.proposal.state.next.file], [["ready"], [], file]);
});

test("a value that only the person knows is asked for, and what follows from it is asked again", async () => {
  const { asked, steps, proposal, turn } = proposing({ changes, required: [spf] });
  await proposal.fill([undefined]);
  await proposal.fill([-1]);
  assert.deepEqual([steps, asked], [["needed", "needed"], []]);
  assert.equal(proposal.state.next.value(["domains", "all", "spf_delay"]), null);
  assert.equal(proposal.state.next.value(["questions", "static-over-time", "horizon"]), null);
  proposal.fill([0.05]);
  assert.equal(asked[0].path, "/preview/over-time");
  assert.equal(written(asked[0].text, { changes: [] }).value(["domains", "all", "spf_delay"]), 0.05);
  // Another value takes its place, and the answer about the first one changes nothing.
  const work = proposal.fill([3]);
  assert.equal(asked[0].signal.aborted, true);
  asked[1].resolve({ study: false, exists: false, required: [], times: [], changes: [changes[0], { ...changes[1], value: { ...changes[1].value, horizon: 60 } }] });
  await turn();
  assert.deepEqual([asked[2].path, asked[2].text], ["/preview/over-time/check", asked[1].text]);
  asked[2].resolve({});
  await work;
  const { next, step } = proposal.state;
  assert.deepEqual([step, next.value(["domains", "all", "spf_delay"]), next.value(["questions", "static-over-time", "horizon"])], ["ready", 3, 60]);
  assert.deepEqual(steps.slice(2), ["asking", "asking", "checking", "ready"]);
});

test("a question that the file has is checked again in a text with other changes", async () => {
  const { asked, steps, proposal } = proposing({ changes: [], exists: true }, true), work = proposal.fill([]);
  assert.deepEqual([steps, asked.map(one => one.path)], [["checking"], ["/preview/over-time/check"]]);
  asked[0].reject(new Error("the demands exceed the capacity"));
  await work;
  assert.equal(proposal.state.step, "refused");
  // The value that a person fills in changes the text as well.
  const filled = proposing({ changes: [], exists: true, required: [spf] }), both = filled.proposal.fill([1]);
  filled.asked[0].resolve({ study: false, exists: true, required: [], times: [], changes: [] });
  await filled.turn();
  assert.deepEqual(filled.asked.map(one => one.path), ["/preview/over-time", "/preview/over-time/check"]);
  filled.asked[1].resolve({});
  await both;
  assert.equal(filled.proposal.state.step, "ready");
});

test("a changed value takes back what was checked at once, also when the answer comes later", async () => {
  const { asked, proposal, turn } = proposing({ changes, required: [spf] }), work = proposal.fill([1]);
  const answer = { study: false, exists: false, required: [], times: [], changes };
  asked[0].resolve(answer);
  await turn();
  proposal.change();
  asked[1].resolve({});
  await work;
  assert.deepEqual([asked[1].signal.aborted, proposal.state.step], [true, "changed"]);
  const again = proposal.fill([4]);
  asked[2].resolve(answer);
  await turn();
  asked[3].resolve({});
  await again;
  assert.deepEqual([proposal.state.step, proposal.state.next.value(spf.path)], ["ready", 4]);
  proposal.change();
  assert.equal(proposal.state.step, "changed");
});

test("the end of a proposal stops its check", async () => {
  const { asked, steps, proposal } = proposing({ changes }), work = proposal.fill([]);
  proposal.end();
  await work;
  assert.deepEqual([asked[0].signal.aborted, steps], [true, ["checking"]]);
});

/** The dialog of Simulate without its look: fields, a model on disk with a table beside it, and a check that waits. */
async function agreeing({ unsaved = false } = {}) {
  const sent = [], checks = [], ran = [], said = [], disk = { a: { text: file, turn: 1 }, b: { text: "b: 1\n", turn: 1 }, t: { turn: 1 } };
  const answer = { study: false, exists: false, required: [], times: [], changes, question: "static-over-time" }, fields = ["1"];
  const refuse = () => { throw Object.assign(new Error("The source changed"), { code: "conflict" }); };
  const app = {
    draft: createDraft(), state: {}, running: false, said, files: { beside: () => [] }, say: (...words) => said.push(words),
    async run(body, then) { sent.push("/jobs"); if (body.model.inputs[0].revision !== disk.t.turn) refuse(); ran.push([body, then]); },
    async request(path, body, { signal } = {}) {
      if (path === "/source") return { text: disk[body.id].text, revision: disk[body.id].turn };
      if (path === "/preview/over-time") return answer;
      if (path === "/preview/over-time/check") { const reply = later(); signal.addEventListener("abort", () => reply.reject(signal.reason)); checks.push(reply); return reply.promise; }
      sent.push(path);
      if (body.revision !== disk[body.id].turn || body.inputs?.some(one => one.revision !== disk[one.id].turn)) refuse();
      Object.assign(disk[body.id], { text: body.text, turn: disk[body.id].turn + 1 });
      return { id: body.id, revision: disk[body.id].turn };
    },
  };
  await app.draft.open({ id: "a" }, "a.yaml", app);
  if (unsaved) app.draft.edit(`${file}# mine\n`);
  const { draft } = app, holds = () => ({ id: draft.id, text: draft.text, revision: draft.revision, values: [...fields] });
  const body = { id: "a", revision: draft.revision, text: draft.text, inputs: [{ id: "t", revision: 1 }], libraries: [], results: [] };
  const proposal = createProposal({ body, first: { ...answer, required: [spf] }, unsaved, request: app.request, holds, onChange() {} });
  const press = () => proposal.act(mine => agree(app, mine, { row: "a", done() {} }))(), turn = () => new Promise(done => { setTimeout(done); });
  return { app, disk, fields, proposal, press, sent, checks, ran, said, turn, fill: () => proposal.fill(fields.map(Number)) };
}

test("Save and simulate writes and runs what was checked, with the files of the check", async () => {
  const one = await agreeing(), work = one.fill();
  await one.turn();
  await one.press();
  assert.deepEqual([one.proposal.ready, one.sent], [false, []]);
  one.checks[0].resolve({});
  await work;
  // The press during the check is not kept.
  assert.deepEqual([one.proposal.ready, one.sent], [true, []]);
  assert.equal(await one.press(), null);
  assert.deepEqual(one.sent, ["/save", "/jobs"]);
  assert.equal(written(one.disk.a.text, { changes: [] }).value(spf.path), 1);
  assert.deepEqual(one.ran[0][0].model, { id: "a", revision: 2, inputs: [{ id: "t", revision: 1 }], libraries: [], results: [], settings: one.ran[0][0].model.settings });
  assert.equal(one.said.length, 1);
});

test("nothing is written when a field, the text or the file has changed while the check was held back", async () => {
  for (const change of [one => { one.fields[0] = "4"; }, one => one.app.draft.edit(`${file}# later\n`), one => one.app.draft.open({ id: "b" }, "b.yaml", one.app)]) {
    const one = await agreeing(), work = one.fill(), kept = one.disk.a.text;
    await one.turn();
    await change(one);
    one.checks[0].resolve({});
    await work;
    assert.equal(one.proposal.ready, false);
    await one.press();
    assert.deepEqual([one.sent, one.disk.a.text, one.disk.b.text], [[], kept, "b: 1\n"]);
  }
});

test("a file that the model names and that has changed since the check stops the save", async () => {
  const one = await agreeing(), work = one.fill(), kept = one.disk.a.text;
  await one.turn();
  one.checks[0].resolve({});
  await work;
  one.disk.t.turn = 2;
  assert.equal((await one.press()).code, "conflict");
  assert.deepEqual([one.sent, one.disk.a.text, one.app.draft.text], [["/save"], kept, file]);
});

test("a run that is refused after the save says so and leaves Undo", async () => {
  const one = await agreeing(), work = one.fill();
  await one.turn();
  one.checks[0].resolve({});
  await work;
  one.app.run = async () => { throw new Error("Another run is in progress"); };
  await one.press();
  assert.match(one.said[0][0], /a\.yaml.*Another run is in progress/);
  assert.equal(one.said[0][1].textContent, "Undo");
});

test("another file that is opened while the model is saved is neither run nor changed", async () => {
  const one = await agreeing(), work = one.fill(), { request } = one.app;
  await one.turn();
  one.checks[0].resolve({});
  await work;
  one.app.request = async (path, ...rest) => { const reply = await request(path, ...rest); if (path === "/save") await one.app.draft.open({ id: "b" }, "b.yaml", { request }); return reply; };
  await one.press();
  assert.deepEqual([one.sent, one.disk.b.text, one.app.draft.text], [["/save"], "b: 1\n", "b: 1\n"]);
});
