// NetLab's answer about a text belongs to one opening of one file, and a run takes the versions that were checked.
import assert from "node:assert/strict";
import test from "node:test";
import { createSeen } from "../../../netlab_ui/static/next/frame/seen.js";
import { byCheck, createSend } from "../../../netlab_ui/static/next/frame/send.js";
import { createCheck, subjectOf } from "../../../netlab_ui/static/next/pages/model/check.js";
import { run, standard } from "../../../netlab_ui/static/next/pages/model/run.js";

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
