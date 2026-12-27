// NetLab's answer about a text belongs to one opening of one file, and a run takes the versions that were checked.
import assert from "node:assert/strict";
import test from "node:test";
import { createSeen } from "../../../netlab_ui/static/frame/seen.js";
import { byCheck, createSend } from "../../../netlab_ui/static/frame/send.js";
import { patient } from "../../../netlab_ui/static/frame/visit.js";
import { createCheck, subjectOf } from "../../../netlab_ui/static/pages/model/check.js";
import { run, standard } from "../../../netlab_ui/static/pages/model/run.js";

const questions = [{ name: "q", type: "placement" }];

function page(library = { revision: "1" }, more = {}) {
  const asked = [], answers = [], rows = [], question = { text: "network: {}\n", id: "a", revision: "r", row: 0, opening: 1, files: [{ id: "lib", name: "lib.yaml", kind: "model" }], chosen: { libraries: ["lib.yaml"], results: [] }, ...more };
  const request = async (path, body) => { asked.push([path, body]); return path === "/input" ? { ...library } : { nodes: [], rows: null }; };
  const seen = createSeen({ holds: () => subjectOf(question) });
  const check = createCheck(request, () => question, {
    onAnswer(said, about) { answers.push(said); seen.take(subjectOf(about), { text: about.text, valid: !said.issues, questions, study: false, read: said.read, proof: said.issues ? null : byCheck(about.text) }); },
    onWait() {}, onRow: (row, issue) => rows.push([row, issue]), onStale: () => seen.drop(),
  });
  const quiet = async () => { do await new Promise(done => setTimeout(done, 2)); while (check.waiting); await new Promise(done => setTimeout(done, 2)); };
  return { check, seen, question, library, asked, answers, rows, quiet };
}
/** The part of the frame that a run uses, with the file of the question open. */
function frame({ id, revision, text }) {
  const started = [], draft = { id, revision, text, changed: false };
  return { started, draft, ...createSend({ draft, start: async body => { started.push(body.model); } }) };
}

test("a file that is opened again gets its answer again", async () => {
  const { check, question, answers, quiet } = page();
  check.start();
  await quiet();
  check.start();
  await quiet();
  assert.equal(answers.length, 1, "nothing has changed");
  question.opening = 2;
  check.start();
  await quiet();
  assert.equal(answers.length, 2);
});

test("returning to Model uses the answer to an unchanged draft", async () => {
  const { question } = page(undefined, { files: [], chosen: { libraries: [], results: [] } });
  const draft = new AbortController(), first = new AbortController(), back = new AbortController();
  const sent = [], published = [];
  let release, started, answered;
  const inFlight = new Promise(done => { started = done; });
  const response = new Promise(done => { release = done; });
  const ready = new Promise(done => { answered = done; });
  const issue = { message: "Bad capacity", places: [] };
  const check = createCheck(async (path, body, { signal }) => {
    sent.push(signal);
    started();
    await response;
    throw Object.assign(new Error(issue.message), { issues: [issue] });
  }, () => question, {
    onAnswer({ issues }) { published.push(...issues); answered(); },
    onWait() {},
  });
  check.show(first.signal, draft.signal);
  await inFlight;
  first.abort();
  release();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(published, []);
  check.show(back.signal, draft.signal);
  await ready;
  assert.deepEqual(sent, [draft.signal]);
  assert.deepEqual(published, [issue]);
});

test("a check leaves with its draft and can restart in another project", async () => {
  const { question } = page(undefined, { files: [], chosen: { libraries: [], results: [] } });
  const old = new AbortController(), back = new AbortController();
  const published = [], sent = [];
  let release, started, answered;
  const inFlight = new Promise(done => { started = done; });
  const stale = new Promise(done => { release = done; });
  const ready = new Promise(done => { answered = done; });
  const check = createCheck(async (path, body, { signal }) => {
    sent.push(signal);
    if (sent.length === 1) { started(); return stale; }
    return { name: "current" };
  }, () => question, {
    onAnswer({ answer }) { published.push(answer.name); answered(); },
    onWait() {},
  });
  check.show(old.signal, old.signal);
  await inFlight;
  old.abort();
  check.show(back.signal, back.signal);
  release({ name: "old" });
  await ready;
  assert.deepEqual(sent, [old.signal, back.signal]);
  assert.deepEqual(published, ["current"]);
});

test("the results of the same draft use its pending check and Model can reuse the answer", async () => {
  const { question } = page(undefined, { files: [], chosen: { libraries: [], results: [] } });
  const draft = new AbortController(), model = new AbortController(), results = new AbortController();
  const sent = [], published = [];
  let release, started, answered;
  const inFlight = new Promise(done => { started = done; });
  const response = new Promise(done => { release = done; });
  const ready = new Promise(done => { answered = done; });
  const check = createCheck(async (path, body, { signal }) => {
    sent.push(signal);
    started();
    return response;
  }, () => question, {
    onAnswer({ answer }) { published.push(answer); answered(); },
    onWait() {},
  });
  check.show(model.signal, draft.signal);
  await inFlight;
  model.abort();
  check.watch(results.signal);
  assert.equal(check.waiting, true);
  const drawing = {};
  release(drawing);
  await ready;
  results.abort();
  check.show(new AbortController().signal, draft.signal);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(sent, [draft.signal]);
  assert.deepEqual(published, [drawing]);
});

test("a run takes the library that was checked, and not the one that came after it", async () => {
  const { check, seen, question, library, quiet } = page(), app = frame(question), press = seen.act(mine => run(app, mine, standard, null));
  check.start();
  await quiet();
  library.revision = "2";
  await press();
  assert.deepEqual(app.started.map(one => [one.id, one.libraries]), [["a", [{ id: "lib", revision: "1" }]]]);
  const found = check.look();
  assert.deepEqual(await found, ["lib.yaml"], "the page names what has changed and checks again");
  assert.equal(seen.ready, false);
  await press();
  await quiet();
  assert.equal(app.started.length, 1, "a press before the new answer is not kept");
  await press();
  assert.deepEqual(app.started[1].libraries, [{ id: "lib", revision: "2" }]);
  assert.deepEqual(await check.look(), []);
});

test("a text that NetLab refuses keeps the versions that it was checked with, so that it can be saved with them", async () => {
  const { question, library } = page(), refused = Object.assign(new Error("refused"), { issues: [{ message: "refused" }] }), said = [];
  const check = createCheck(async path => { if (path === "/input") return { ...library }; throw refused; }, () => question, { onAnswer: one => said.push(one), onWait() {}, onRow() {}, onStale() {} });
  check.start();
  while (!said.length) await new Promise(done => setTimeout(done, 2));
  assert.deepEqual(said[0].read.libraries, [{ id: "lib", revision: "1" }]);
});

test("the whole recipe is checked after the network of a chosen step", async () => {
  const { check, asked, rows, quiet } = page(undefined, { upto: 1 });
  check.start();
  await quiet();
  assert.deepEqual(asked.filter(([path]) => path !== "/input").map(([path, { upto }]) => [path, upto]), [["/preview/drawing", 1], ["/preview/row", undefined]]);
  assert.deepEqual(rows, [[0, null]]);
});

test("a single full check gives facts or issues for every variant at an equipment step", async () => {
  const { question } = page(undefined, { upto: 7, files: [], chosen: { libraries: [], results: [] } });
  const rows = Array.from({ length: 42 }, () => ({})), asked = [], seen = [];
  const issue = { message: "The next recipe step failed", places: [] };
  const report = { message: "Unknown study question", places: [{ key_path: ["study", "placement"] }] };
  let finished;
  const done = new Promise(resolve => { finished = resolve; });
  const check = createCheck(async (path, { row, upto, metric_choices }) => {
    asked.push([path, row, upto, metric_choices]);
    if (path === "/preview/drawing") return { row, rows };
    if (row === 1) throw Object.assign(new Error(issue.message), { issues: [issue] });
    return { warnings: [], fabric_optics: { pairs: { "leaf->spine": [`optic-${row}`] } }, ...row === 0 ? { report_issues: [report] } : {} };
  }, () => question, {
    onAnswer() {}, onWait() {}, allRows: asked => asked.upto === 7,
    onRow(row, issue, answer) { seen.push([row, issue, answer?.fabric_optics.pairs["leaf->spine"][0]]); if (row === 41) finished(); },
  });
  check.start();
  await done;
  assert.deepEqual(asked, [["/preview/drawing", 0, 7, undefined], ...rows.map((_, row) => ["/preview/row", row, undefined, row === 0 ? true : undefined])]);
  assert.deepEqual(seen, [[0, report, "optic-0"], [1, issue, undefined], ...rows.slice(2).map((_, i) => [i + 2, null, `optic-${i + 2}`])]);
});

test("the drawing limits background checks to the first forty variants", async () => {
  const { question } = page(undefined, { files: [], chosen: { libraries: [], results: [] } });
  const rows = Array.from({ length: 42 }, () => ({})), asked = [];
  let finished;
  const done = new Promise(resolve => { finished = resolve; });
  const check = createCheck(async (path, { row }) => {
    if (path === "/preview/drawing") return { row, rows, check_inferred_report: true };
    asked.push(row);
    return {};
  }, () => question, {
    onAnswer() {}, onWait() {},
    onRow(row) { if (row === 39) finished(); },
  });
  check.start();
  await done;
  assert.deepEqual(asked, rows.slice(1, 40).map((_, index) => index + 1));
});


test("a lost background request is tried once more and an unanswered row is skipped", async () => {
  const { question } = page(undefined, { files: [], chosen: { libraries: [], results: [] } });
  const rows = Array.from({ length: 5 }, () => ({})), asked = [], seen = [];
  const issue = { message: "Invalid equipment in variant 4", places: [] };
  let finished;
  const done = new Promise(resolve => { finished = resolve; });
  const check = createCheck(async (path, { row }) => {
    if (path === "/preview/drawing") return { row, rows, check_inferred_report: true };
    asked.push(row);
    if (row === 2 || row === 1 && asked.filter(one => one === row).length === 1) {
      throw Object.assign(new Error("The connection broke"), { unanswered: true });
    }
    if (row === 1) return {};
    if (row === 3) throw Object.assign(new Error("Build timed out."), { code: "timeout" });
    throw Object.assign(new Error(issue.message), { issues: [issue] });
  }, () => question, {
    onAnswer() {}, onWait() {},
    onRow(row, issue, answer) { seen.push([row, issue, answer]); if (row === 4) finished(); },
  });
  check.start();
  await done;
  assert.deepEqual(asked, [1, 1, 2, 2, 3, 4]);
  assert.deepEqual(seen, [[1, null, {}], [4, issue, undefined]]);
});

for (const code of ["busy", "cancelled"]) {
  test(`leaving Model stops background row requests after ${code} and returning finishes the remaining rows`, async () => {
    const { question } = page(undefined, { files: [], chosen: { libraries: [], results: [] } });
    const first = new AbortController(), back = new AbortController();
    const asked = [], rows = [];
    let started, refuse, finished, settled;
    const inFlight = new Promise(done => { started = done; });
    const outcome = new Promise((_, fail) => { refuse = fail; });
    const left = new Promise(done => { settled = done; });
    const done = new Promise(resolve => { finished = resolve; });
    const send = patient(async (path, { row }) => {
      asked.push([path, row]);
      if (path === "/preview/drawing") return { row, rows: [{}, {}, {}] };
      if (asked.length === 2) { started(); return outcome; }
      return {};
    }, { pause: 0 });
    const request = async (...args) => {
      try { return await send(...args); } finally {
        if (first.signal.aborted && args[2]) settled();
      }
    };
    const check = createCheck(request, () => question, {
      onAnswer() {}, onWait() {}, onStale() {},
      onRow(row, issue) { rows.push([row, issue]); if (row === 2) finished(); },
    });
    check.show(first.signal);
    await inFlight;
    first.abort();
    refuse(Object.assign(new Error(code), { code }));
    await left;
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(asked, [["/preview/drawing", 0], ["/preview/row", 1]]);
    assert.deepEqual(rows, []);
    check.show(back.signal);
    await done;
    assert.deepEqual(asked, [["/preview/drawing", 0], ["/preview/row", 1], ["/preview/row", 1], ["/preview/row", 2]]);
    assert.deepEqual(rows, [[1, null], [2, null]]);
  });
}

test("the roster is available during the first drawing and choosing a variant stops that drawing", async () => {
  const { question } = page(undefined, { row: 1, files: [], chosen: { libraries: [], results: [] } });
  const roster = [{ name: "light" }, { name: "heavy" }], events = [];
  let started, answered;
  const heavy = new Promise(done => { started = done; });
  const ready = new Promise(done => { answered = done; });
  const check = createCheck(async (path, { row }, { signal }) => {
    events.push([path, row]);
    if (path === "/preview/variants") return { rows: roster };
    if (path === "/preview/drawing" && row === 1) {
      started();
      return new Promise((_, fail) => signal.addEventListener("abort", () => fail(signal.reason), { once: true }));
    }
    return { row, rows: roster };
  }, () => question, {
    hasVariants: () => true,
    onVariants(rows) { assert.deepEqual(rows, roster); events.push("roster"); },
    onAnswer({ answer }) { answered(answer.row); },
    onWait() {}, onRow() {},
  });
  check.start();
  await heavy;
  assert.deepEqual(events, [["/preview/variants", undefined], "roster", ["/preview/drawing", 1]]);
  question.row = 0;
  check.start();
  assert.equal(await ready, 0);
  assert.deepEqual(events.filter(Array.isArray).slice(0, 3), [["/preview/variants", undefined], ["/preview/drawing", 1], ["/preview/drawing", 0]]);
});

test("the page asks for row zero after a drawing refuses the selected row", async () => {
  const { question } = page(undefined, { row: 3, files: [], chosen: { libraries: [], results: [] } });
  const asked = [];
  let answered;
  const answer = new Promise(done => { answered = done; });
  const check = createCheck(async (path, { row }) => {
    asked.push([path, row]);
    if (row === 3) throw Object.assign(new Error("The study has no such row."), { code: "row_not_found" });
    return { row, rows: [{ coordinates: {} }] };
  }, () => question, {
    onAnswer: answered, onWait() {}, onRow() {}, onStale() {},
    onMissingRow() { question.row = 0; check.start(); },
  });
  check.start();
  assert.equal((await answer).answer.row, 0);
  assert.deepEqual(asked, [["/preview/drawing", 3], ["/preview/drawing", 0]]);
});

test("a save during the check asks again, and the refusal of the old version is not shown", async () => {
  const question = { text: "network: {}\n", id: "a", revision: "1", row: 0, opening: 1, files: [], chosen: { libraries: [], results: [] } }, asked = [], said = [];
  let saved, first;
  const saving = new Promise(done => { saved = () => { question.revision = "2"; done(); }; });
  const request = (path, body) => { asked.push(body.revision); return body.revision === "1" ? new Promise((_, fail) => { first = () => fail(Object.assign(new Error("changed"), { issues: [{ message: "changed" }] })); }) : Promise.resolve({ nodes: [], rows: null }); };
  const check = createCheck(request, () => question, { onAnswer: one => said.push(one), onWait() {}, onRow() {}, onStale() {}, saving: () => saving });
  check.start();
  while (!first) await new Promise(done => setTimeout(done, 2));
  first();  // The server has written the file, and its answer to the save is still on the way.
  await new Promise(done => setTimeout(done, 5));
  assert.equal(said.length, 0);
  saved();
  while (check.waiting) await new Promise(done => setTimeout(done, 2));
  assert.deepEqual(asked, ["1", "2"]);
  assert.deepEqual(said.map(one => Boolean(one.issues)), [false]);
});

test("a run does not start when the model has changed while it was saved", async () => {
  const { check, seen, question, quiet } = page();
  check.start();
  await quiet();
  const app = frame(question), press = seen.act(mine => { question.text += "# more\n"; return run(app, mine, standard, null); });
  await assert.rejects(press(), /has changed since it was checked/);
  assert.equal(app.started.length, 0);
});
