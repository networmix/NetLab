// Simulate and Undo act only on what was checked and is shown: every action, and every change that can come before it.
import assert from "node:assert/strict";
import { afterEach, mock, test } from "node:test";
import { createDraft } from "../../../netlab_ui/static/frame/draft.js";
import { createSend } from "../../../netlab_ui/static/frame/send.js";
import { createVisit, patient } from "../../../netlab_ui/static/frame/visit.js";
import { failureKey } from "../../../netlab_ui/static/pages/case/page.js";
import { emptyAnswer } from "../../../netlab_ui/static/editing/view.js";
import { simulate, undo } from "../../../netlab_ui/static/pages/case/simulate.js";
import "./dialog.mjs";
import { tipsIn } from "./tips.mjs";

const question = "  timed: {type: loss_over_time, demands: all, failures: cut, horizon: 6}\n";
const plain = `demands: {all: {file: table.csv}}\ndomains:\n  net: {nodes: "**"}\nfailures: {}\nquestions:\n  static: {type: placement}\n`;
const filled = plain.replace('"**"', '"**", spf_delay: 1') + question, study = `${filled}study:\n  vars: {load: [1, 2]}\n`;
/** What NetLab draws of `plain`: one domain without its times. */
const drawn = { ...emptyAnswer(), domains: [{ address: "net", routing: "shortest_paths", admission: "none" }] };
const added = [{ path: ["failures", "cut"], value: { modes: [] } }, { path: ["questions", "timed"], value: { type: "loss_over_time", demands: "all", failures: "cut", horizon: 6 } }];
const turn = async () => { for (let i = 0; i < 12; i += 1) await new Promise(done => { setImmediate(done); }); };
mock.timers.enable({ apis: ["setTimeout"] });

/** A project on disk, the server that compares versions as the workspace does, and the page of a case. `held` is the path whose reply waits. */
async function page(text, held) {
  const disk = { a: { name: "a.yaml", text, turn: 1 }, b: { name: "b.yaml", text: "b: 1\n", turn: 1 }, t: { name: "table.csv", text: "1", turn: 1 } };
  const sent = [], tried = [], checked = [], drawings = [], waiting = [], said = [], draft = createDraft(), version = one => ({ id: one, revision: `${one}${disk[one].turn}` });
  const known = (id, revision) => { if (revision !== version(id).revision) throw Object.assign(new Error("The source changed"), { code: "conflict" }); };
  const answer = (path, body) => {
    if (path === "/source") return { text: disk[body.id].text, revision: version(body.id).revision };
    if (path === "/input") return version(body.id);
    if (path === "/save" || path === "/jobs") sent.push([path, body]);
    const file = path === "/jobs" ? body.model ?? body.study : body;
    known(file.id, file.revision);
    for (const one of file.inputs ?? []) known(one.id, one.revision);
    if (path === "/save") { Object.assign(disk[body.id], { text: body.text, turn: disk[body.id].turn + 1 }); return version(body.id); }
    if (path === "/jobs") return {};
    if (path === "/preview/over-time/check") { checked.push(body.text); return { missing: body.text.includes(held.lacks) ? "a: write local_repair" : null }; }
    if (path === "/preview/drawing") { drawings.push(body); return drawn; }
    const exists = body.text.includes("timed:"), missing = body.text.includes("spf_delay") ? null : "Write spf_delay on 'net'";
    const read = { inputs: body.inputs ?? [], libraries: [], results: [] };
    const about = { study: body.text.includes("study:"), row: 0, missing, read, input_changes: held.inputChanges ?? [] };
    return missing ? about : { ...about, question: "timed", exists, times: held.times ?? [], changes: exists ? [] : added };
  };
  const once = async (path, body, { signal } = {}) => {
    if (path === "/save" || path === "/jobs") tried.push(path);
    if (held.refuse) throw Object.assign(new Error(held.refuse), { code: held.refuse });
    if (path === held.busy) throw Object.assign(new Error("Busy"), { code: "busy" });
    const captured = body.record ? { ...body, inputs: [version("t")] } : body;
    if (path === held.path) await new Promise((done, stop) => { waiting.push(done); signal?.addEventListener("abort", () => stop(signal.reason)); });
    return answer(path, captured);
  }, request = patient(once);
  const project = new AbortController(), app = {
    draft, request, running: false, state: { record: "r.run.json", question: "static", case: "1" },
    files: { signal: project.signal, project: { inventory: [{ id: "a", name: "a.yaml", kind: "model" }] }, beside: () => [{ id: "t", name: "table.csv", kind: "input" }] },
    say: (...words) => said.push(words), open() {}, opened() {},
  };
  Object.assign(app, createSend({ request, draft, files: app.files, start: body => once("/jobs", body) }));
  const visit = createVisit(request), key = failureKey(app.state), sheet = () => document.body.children.at(-1);
  visit.record = { id: "run", revision: "recorded" };
  const failure = { ask: { question: "static", causes: [] }, source: { id: "a", row: "a" }, still: () => key === failureKey(app.state) };
  await draft.open({ id: "a" }, "a.yaml", app);
  return {
    app, failure, disk, sent, tried, checked, drawings, said, visit, sheet, held, project,
    follow: () => simulate(app, failure, "A – B", visit).catch(error => { if (error.name !== "AbortError") throw error; }),
    type(value) { const box = sheet().querySelector("input"); box.value = value; box.send("input"); },
    release() { held.path = null; for (const go of waiting.splice(0)) go(); },
    async press() { await sheet()?.querySelector("form").send("submit"); await turn(); },
  };
}
const pause = () => mock.timers.tick(400);  // The field waits for the end of the typing.

// A dialog that a failed test leaves open would go on counting the seconds of its check.
afterEach(() => { for (const sheet of [...document.body.children]) sheet.close(); });

const actions = {
  "a new question is saved and run": {
    text: plain, path: "/preview/over-time/check", field: true, requests: ["/save", "/jobs"],
    async start(one) { await one.follow(); one.type("1"); pause(); await turn(); },
  },
  "a question that the file has is saved with other edits and run": {
    text: filled, path: "/preview/over-time/check", requests: ["/save", "/jobs"],
    async start(one) { one.app.draft.edit(`${filled}# mine\n`); await one.follow(); await turn(); },
  },
  "a question that a study file has is saved with its readings and run": {
    text: study, path: "/preview/over-time/check", requests: ["/save", "/jobs"],
    async start(one) { await one.follow(); await turn(); },
  },
  "a question that the file has is run": {
    text: filled, path: "/preview/over-time", requests: ["/jobs"],
    async start(one) { one.follow(); await turn(); },
  },
};
const moved = change => async one => { one.visit.end(); Object.assign(one.app.state, change); };
const changes = {
  field: one => one.type("4"),
  text: one => one.app.draft.edit(`${one.app.draft.text}# later\n`),
  "other file": one => one.app.draft.open({ id: "b" }, "b.yaml", { opened() {}, request: async () => ({ text: one.disk.b.text, revision: "b1" }) }),
  "same file again": one => one.app.draft.open({ id: "a" }, "a.yaml", { opened() {}, request: async () => ({ text: "c: 1\n", revision: "a9" }) }),
  case: moved({ case: "2" }), question: moved({ question: "other" }), study: moved({ study: "1" }), record: moved({ record: "s.run.json" }), "failure group": moved({ failure_group: "g" }),
};
/** What only the disk knows. The server compares the versions of the check before it writes or runs, and refuses. */
const outside = { "file on disk": one => { one.disk.a.turn += 1; }, "library on disk": one => { one.disk.t.turn += 1; } };

test("Simulate shows the effective changes and pins before starting a run", async () => {
  const one = await page(filled, { inputChanges: [{
    name: "a.yaml", recorded: ["sha256:0123456789"], current: "sha256:abcdef0123",
    basis: "Draft", fields: { total: 22, changes: [
      { kind: "nodes", address: "A", field: "detection_time", status: "changed", before: null, after: 1, count: 18, addresses: ["A", "B", "C"] },
      { kind: "links", address: "east", field: "capacity", status: "changed", before: 10, after: 20, count: 2, addresses: ["east", "west"] },
      { kind: "demands", address: "d", field: "rate", status: "changed", before: 2, after: 8 },
    ] },
  }] });
  await one.follow();
  await turn();
  const shown = one.sheet();
  assert.match(shown.textContent, /a.yaml · Recorded 01234567 · Draft abcdef01/);
  const changed = shown.querySelector("details").querySelectorAll("span");
  assert.deepEqual(changed.map(node => node.textContent), ["18 nodes / detection_time · 1", "2 links / capacity · 20", "demands / d / rate · 8"]);
  assert.ok(changed.every(node => Object.hasOwn(node.dataset, "tip")));
  assert.match(shown.textContent, /Showing 21 of 22 changes/);
  assert.deepEqual(one.sent, []);
  await one.press();
  assert.deepEqual(one.sent.map(([path]) => path), ["/jobs"]);
  assert.deepEqual(one.sent[0][1].model.inputs, [{ id: "t", revision: "t1" }]);
});

test("a time that the form does not ask for is a row of the same form", async () => {
  const row = (field, label, value, stated, targets, count = targets.length) => ({ field, label, value, unit: "s", stated, targets, count });
  const one = await page(filled, { times: [row("quiet_time", "Quiet time", 0, false, ["timed"]), row("detection_time", "Failure detection", 1.5, true, ["A", "B", "C"], 18), row("spf_delay", "SPF delay", null, false, ["net"])] });
  await one.follow();
  await turn();
  const rows = one.sheet().querySelectorAll("div").filter(node => node.attributes.class === "time-row");
  assert.deepEqual(rows.map(node => node.children.map(part => part.textContent)), [
    ["Quiet timeDefault", "0", "s", "quiet_time"], ["Failure detectionFrom the model · 18 places", "1.5", "s", "detection_time"], ["SPF delayDefault · net", "Not stated", "", "spf_delay"]]);
  assert.equal(one.sheet().querySelectorAll("table").length, 0);
});

test("the model that is open and has not changed is not opened again", async () => {
  const one = await page(filled, {}), { opening } = one.app.draft;
  await one.follow();
  assert.equal(one.app.draft.opening, opening);
  one.sheet().close();
  one.disk.a.turn += 1;
  await one.follow();
  assert.equal(one.app.draft.opening, opening + 1);
});

for (const [name, action] of Object.entries(actions)) {
  const open = async held => { document.body.children.length = 0; const one = await page(action.text, { path: held ? action.path : null }); await action.start(one); return one; };

  test(`${name}, and nothing but what was checked`, async () => {
    const one = await open(true);
    assert.deepEqual(one.sent, []);
    await one.press();
    assert.deepEqual(one.sent, [], "a press during the check is not kept");
    one.release();
    await turn();
    await one.press();
    await one.press();
    assert.deepEqual(one.sent.map(([path]) => path), action.requests);
    const [[path, body]] = one.sent;
    if (path === "/save") assert.equal(body.text, one.checked.at(-1));
    assert.equal(document.body.children.length, 0);
  });

  for (const [what, change] of Object.entries(changes)) {
    if (what === "field" && !action.field) continue;
    test(`${name}: not after a change of ${what}, before the reply or after it`, async () => {
      for (const late of [false, true]) {
        const one = await open(!late), kept = one.disk.a.text;
        if (late) assert.equal(one.sheet().querySelector("button[type=submit]").disabled, false);
        await change(one);
        // At the event itself: the button is off, and the dialog about anything else is closed.
        if (late && what === "field") assert.equal(one.sheet().querySelector("button[type=submit]").disabled, true);
        // A dialog that is open says that the same file has another text, and offers to ask again.
        if (what === "same file again" && (late || action.path !== "/preview/over-time")) {
          assert.match(one.sheet().textContent, /The model has changed since this form was opened\.\s*Check again/);
          assert.equal(one.sheet().querySelector("button[type=submit]").disabled, true);
          assert.ok(one.sheet().querySelectorAll("input").every(node => node.disabled));
        } else if (what !== "field") assert.equal(document.body.children.length, 0);
        one.release();
        await turn();
        await one.press();
        assert.deepEqual([one.sent, one.disk.a.text, one.disk.b.text], [[], kept, "b: 1\n"]);
      }
    });
  }

  for (const [what, change] of Object.entries(outside)) {
    test(`${name}: not after a change of the ${what}, before the reply or after it`, async () => {
      for (const late of [false, true]) {
        const one = await open(!late), kept = one.disk.a.text;
        change(one);
        one.release();
        await turn();
        await one.press();
        assert.deepEqual([one.sent.map(([path]) => path), one.disk.a.text], [late ? action.requests.slice(0, 1) : [], kept]);
      }
    });
  }

  if (action.requests[0] === "/save") for (const what of Object.keys(changes).filter(one => one !== "field")) {
    test(`${name}: no run after a change of ${what} during the save`, async () => {
      const one = await open(false);
      one.held.path = "/save";
      one.press();
      await turn();
      await changes[what](one);
      one.release();
      await turn();
      assert.deepEqual([one.sent.map(([path]) => path), one.disk.a.text, one.disk.b.text], [["/save"], one.checked.at(-1), "b: 1\n"]);
    });
  }
}

for (const [name, action] of Object.entries(actions)) {
  const ends = {
    "the dialog is closed": one => one.sheet().close(),
    // The address is the same again, and so is every field and text.
    "the person has left the case and come back": async one => { const { ...state } = one.app.state; await changes.case(one); Object.assign(one.app.state, state); },
  };
  for (const [what, end] of Object.entries(ends)) test(`${name}: nothing follows when ${what}`, async () => {
    // The dialog is there once NetLab has named the question, and then waits for the check or for its own request.
    for (const held of [action.path, action.requests[0]].filter(path => path !== "/preview/over-time")) {
      document.body.children.length = 0;
      const one = await page(action.text, { path: held === action.path ? held : null }), wrote = held === "/save";
      await action.start(one);
      if (held !== action.path) { one.held.path = held; one.press(); await turn(); }
      const old = one.sheet().querySelector("form");
      await end(one);
      one.release();
      await turn();
      await old.send("submit");
      await turn();
      // A write that was sent is finished, and the page says that no run has followed it.
      assert.deepEqual([one.sent.map(([path]) => path), one.disk.a.text === action.text], [held === action.path ? [] : [held], !wrote]);
      if (wrote) assert.equal(one.said.at(-1)[0], "a.yaml saved. The run has not started, because its page or window was closed.");
      assert.equal(document.body.children.length, 0);
    }
  });
}

for (const [name, action] of Object.entries(actions).filter(([, { requests }]) => requests[0] === "/save")) {
  const path = "/save", events = { ...changes, "dialog, which is closed": one => one.sheet().close() };
  delete events.field;  // The fields wait with the button.
  for (const [what, change] of Object.entries(events)) test(`${name}: a busy server gets no second ${path} after a change of ${what}`, async () => {
    const one = await page(action.text, { path: null });
    await action.start(one);
    one.held.busy = path;
    one.press();
    await turn();
    const before = one.tried.length, { text } = one.disk.a;
    assert.equal(one.tried.at(-1), path);
    mock.timers.tick(400);
    await turn();
    assert.equal(one.tried.length, before + 1, "it is asked again while nothing has changed");
    await change(one);
    one.held.busy = null;
    mock.timers.tick(400);
    await turn();
    assert.deepEqual([one.tried.length, one.disk.a.text, one.disk.b.text], [before + 1, text, "b: 1\n"]);
    assert.equal(document.body.children.length, 0);
  });
}

test("a run is sent once, and a busy server is told", async () => {
  const one = await page(filled, { path: null, busy: "/jobs" });
  await actions["a question that the file has is run"].start(one);
  await one.press();
  mock.timers.tick(400);
  await turn();
  assert.deepEqual([one.tried, one.said.at(-1)[0]], [["/jobs"], "The run has not started: Busy"]);
});

test("a save that is refused after the dialog has closed leaves the draft as it was, and is told", async () => {
  const one = await page(plain, { path: null });
  await actions["a new question is saved and run"].start(one);
  one.held.path = "/save";
  one.press();
  await turn();
  one.sheet().close();
  one.disk.a.turn += 1;
  one.release();
  await turn();
  assert.deepEqual([one.app.draft.text, one.app.draft.changed, one.disk.a.text, one.said.at(-1)[0]], [plain, false, plain, "The source changed"]);
});

for (const [how, go] of Object.entries({
  "the page is left": one => one.visit.end(),
  "Cancel is pressed": one => one.sheet().querySelectorAll("button").find(button => button.textContent === "Cancel").send("click"),
})) {
  test(`the check of Simulate stops as soon as ${how}, before the panel has closed`, async () => {
    const one = await page(plain.replace('"**"', '"**", spf_delay: 1'), { path: null }), { request } = one.app, asked = [];
    one.app.request = (path, body, options) => path !== "/preview/over-time/check" ? request(path, body, options) : new Promise((done, stop) => { asked.push({ stop, signal: options.signal }); });
    await one.follow();
    const sheet = one.sheet(), close = sheet.close.bind(sheet);
    let closed = false;
    // A browser tells of the closing in a later task.
    sheet.close = () => { closed = true; };
    go(one);
    assert.deepEqual([closed, asked.length, asked[0].signal.aborted], [true, 1, true]);
    asked[0].stop(Object.assign(new Error("The operation was cancelled."), { code: "cancelled" }));
    await turn();
    mock.timers.tick(5000);
    await turn();
    assert.equal(asked.length, 1);
    close();
  });
}

const back = { file: "a.yaml", id: "a", revision: "a1" };
test("an Undo waiting for a run ends when its project is left", async () => {
  const one = await page(filled, { path: null });
  let end;
  Object.assign(one.app, { running: true, ended: () => new Promise(done => { end = done; }) });
  const work = undo(one.app, back, filled, { disk: plain, draft: plain });
  const notices = one.said.length;
  one.project.abort();
  one.app.draft.start();
  end();
  await work;
  assert.deepEqual([one.said.length, one.tried, one.disk.a.text], [notices, [], filled]);
});

for (const what of ["text", "other file", "same file again", "file on disk"]) {
  test(`Undo writes nothing after a change of ${what}`, async () => {
    const one = await page(filled, { path: null });
    await { ...changes, ...outside }[what](one);
    await undo(one.app, back, filled, { disk: plain, draft: plain });
    assert.deepEqual([one.disk.a.text, one.disk.b.text], [filled, "b: 1\n"]);
    assert.equal(one.sent.length, what === "file on disk" ? 1 : 0);
  });
}

test("a changed value is saved after its own check", async () => {
  const one = await page(plain, { path: null });
  await actions["a new question is saved and run"].start(one);
  one.type("4");
  await one.press();
  assert.deepEqual(one.sent, []);
  pause();
  await turn();
  await one.press();
  assert.deepEqual(one.sent.map(([path]) => path), ["/save", "/jobs"]);
  assert.match(one.disk.a.text, /detection_time: 4/);
});

test("a model without times gets the form of times with its proposed values, and saves what the form holds", async () => {
  const one = await page(plain, { path: null });
  await one.follow();
  await turn();
  const labels = one.sheet().querySelectorAll("label").map(label => label.textContent);
  assert.deepEqual(labels, ["Failure detectionExamplesdetection_time", "SPF delayExamplesspf_delay", "FIB updateExamplesfib_update_time", "Simulated timeExampleshorizon", "Local repairExamplelocal_repair"]);
  assert.deepEqual(one.drawings.map(({ text, inputs }) => [text, inputs]), [[plain, [{ id: "t", revision: "t1" }]]]);
  assert.deepEqual([one.sent, one.disk.a.text], [[], plain], "nothing is written before the person agrees");
  one.sheet().querySelectorAll("input")[3].value = "90";
  one.type("");
  pause();
  await turn();
  assert.equal(one.sheet().querySelector("button[type=submit]").disabled, true, "a time is missing");
  assert.match(one.sheet().textContent, /Failure detection: enter a number of zero or more/);
  one.type("2");
  pause();
  await turn();
  await one.press();
  assert.deepEqual(one.sent.map(([path]) => path), ["/save", "/jobs"]);
  for (const line of [/detection_time: 2/, /fib_update_time: 1/, /spf_delay: 10/, /horizon: 90/]) assert.match(one.disk.a.text, line);
});

const again = async one => { await one.sheet().querySelectorAll("button").find(node => node.textContent === "Check again").send("click"); await turn(); };
const boxes = one => one.sheet().querySelectorAll("input").map(node => node.value);

/** The rows above the lines of the list of changes, by what they are about. */
const rowsOf = sheet => Object.fromEntries(sheet.querySelectorAll("div").filter(one => one.attributes["data-change"]).map(one => [one.attributes["data-change"], one.children.map(part => part.textContent)]));

test("the changes to the model name the admission that the simulation turns off", async () => {
  const [domain] = drawn.domains;
  domain.admission = "controlled";
  try {
    const one = await page(plain, {});
    await one.follow();
    await turn();
    assert.deepEqual(rowsOf(one.sheet()).admission, ["Admissionnet", "controlled → none"]);
  } finally { domain.admission = "none"; }
});

test("what the draft has changed before is named too when Simulate saves it", async () => {
  const one = await page(`${filled}rules: [{nodes: a, set: {switchover: true}}]\n`, {});
  one.app.draft.edit(one.app.draft.text.replace("switchover: true", "switchover: false").replace("spf_delay: 1", "spf_delay: 2, forwarding: {admission: none}"));
  await one.follow();
  await turn();
  const rows = rowsOf(one.sheet());
  assert.deepEqual(rows, { spf_delay: ["SPF delaynet", "1 → 2"], admission: ["Admissionnet", "not set → none"], switchover: ["Tunnel head switchovera", "on → off"] });
  await one.press();
  assert.match(one.disk.a.text, /switchover: false/);
});

test("the times are those of the draft while it has changes that are not saved", async () => {
  const row = (field, label, value, targets) => ({ field, label, value, unit: "s", stated: true, targets, count: targets.length });
  const one = await page(filled, { times: [row("detection_time", "Failure detection", 3, ["a"]), row("spf_delay", "SPF delay", 1, ["net"]), row("horizon", "Simulated time", 6, ["static"])] });
  one.app.draft.edit(`${filled}rules: [{nodes: a, set: {detection_time: 3}}]\n`);
  await one.follow();
  await turn();
  const origins = one.sheet().querySelectorAll("div").filter(node => node.attributes.class === "time-row").map(node => node.children[0].textContent);
  assert.deepEqual(origins, ["Failure detectionFrom the draft · a", "SPF delayFrom the draft · net", "Simulated timeFrom the draft · static"]);
  assert.equal(one.sheet().querySelectorAll("h3").at(-1).textContent, "Changes to the saved file");
});

test("a value that changes with a variable of the draft is not called one of the model", async () => {
  const beat = `${filled}vars: {beat: 1}\nrules: [{nodes: a, set: {detection_time: $beat}}]\n`;
  const one = await page(beat, { times: [{ field: "detection_time", label: "Failure detection", value: 2, unit: "s", stated: true, targets: ["a"], count: 1 }] });
  one.app.draft.edit(beat.replace("beat: 1", "beat: 2"));
  await one.follow();
  await turn();
  const [row] = one.sheet().querySelectorAll("div").filter(node => node.attributes.class === "time-row");
  assert.equal(row.children[0].textContent, "Failure detectionFrom the draft · a");
  assert.deepEqual(rowsOf(one.sheet()).beat.at(-1), "1 → 2");
});

test("a field of the form names the draft or the model as the origin of its value", async () => {
  const [before, was] = [drawn.times, "rules: [{nodes: a, set: {detection_time: 3}}]\n"];
  drawn.times = { ...before, detection_time: { stated: [{ value: 3, count: 1, places: [{ source: drawn.source, key_path: ["rules", { position: 0 }, "set", "detection_time"] }] }], without: [] } };
  try {
    const one = await page(plain, {}), note = () => one.sheet().querySelector("label").querySelector("small").textContent;
    one.app.draft.edit(plain + was);
    await one.follow();
    await turn();
    assert.equal(note(), "From the draft");
    one.type("4");
    assert.equal(note(), "Entered here, 3 in the draft");
    one.sheet().close();
    const saved = await page(plain + was, {});
    await saved.follow();
    await turn();
    assert.equal(saved.sheet().querySelector("label").querySelector("small").textContent, "From the model");
  } finally { drawn.times = before; }
});

test("a time that the draft has changed before has a row beside its field", async () => {
  const one = await page(plain, {});
  one.app.draft.edit(`${plain}rules: [{nodes: a, set: {detection_time: 3}}]\n`);
  await one.follow();
  await turn();
  assert.deepEqual(rowsOf(one.sheet()).detection_time, ["Failure detectiona", "not set → 3"]);
});

test("what was typed goes over into the form about the text that the file has now", async () => {
  const one = await page(plain, { path: null }), open = text => one.app.draft.open({ id: "a" }, "a.yaml", { opened() {}, request: async () => { Object.assign(one.disk.a, { text, turn: one.disk.a.turn + 1 }); return { text, revision: `a${one.disk.a.turn}` }; } });
  await one.follow();
  await turn();
  const proposed = boxes(one);
  one.type("4");
  one.sheet().querySelectorAll("input")[3].value = "90";
  pause();
  await turn();
  await open(`${plain}# later\n`);
  assert.equal(boxes(one)[0], "4", "the form that is out of date still shows what was typed");
  await again(one);
  assert.equal(document.body.children.length, 1);
  assert.deepEqual(boxes(one).slice(0, 4), ["4", proposed[1], proposed[2], "90"]);
  assert.doesNotMatch(one.sheet().textContent, /Not used/);
  await one.press();
  assert.deepEqual(one.sent.map(([path]) => path), ["/save", "/jobs"]);
  for (const line of [/# later/, /detection_time: 4/, /horizon: 90/]) assert.match(one.disk.a.text, line);
});

test("a typed time that the file has no place for any more is named with its value", async () => {
  const one = await page(plain, { path: null });
  await one.follow();
  await turn();
  one.type("4");
  one.sheet().querySelectorAll("input")[3].value = "90";
  await one.app.draft.open({ id: "a" }, "a.yaml", { opened() {}, request: async () => { Object.assign(one.disk.a, { text: filled, turn: 2 }); return { text: filled, revision: "a2" }; } });
  await again(one);
  assert.equal(boxes(one)[0], "4", "the file has its times now, and the form still opens for what was typed");
  assert.match(one.sheet().textContent, /Not used: Simulated time: 90 s/);
  const tips = new Map(tipsIn(one.sheet()));
  assert.match(tips.get("Not used: Simulated time: 90 s"), /no place in the model as it is now/);
  assert.match(tips.get("Existing question: timed"), /asks this already/);
});

test("the list of changes says that it has those of the draft too, and one of several equal failures says what is followed", async () => {
  const one = await page(filled.replace(question, ""), { path: null });
  one.app.draft.edit(`${one.app.draft.text}# mine\n`);
  await simulate(one.app, { ...one.failure, equal: 3 }, "A – B", one.visit);
  await turn();
  const tips = new Map(tipsIn(one.sheet()));
  assert.match(tips.get("1 of 3 equal failures"), /leaves the same network/);
  assert.match(tips.get("Changes to the saved file"), /your unsaved changes too/);
});

test("a form that cannot open leaves the one before with all that was typed", async () => {
  const one = await page(plain, { path: null });
  await one.follow();
  await turn();
  one.type("4");
  await one.app.draft.open({ id: "a" }, "a.yaml", { opened() {}, request: async () => { one.disk.a.turn += 1; return { text: `${plain}# later\n`, revision: `a${one.disk.a.turn}` }; } });
  one.held.refuse = "invalid";
  await again(one);
  assert.equal(one.said.at(-1)[0], "invalid");
  assert.deepEqual([document.body.children.length, boxes(one)[0]], [1, "4"]);
  assert.match(one.sheet().textContent, /The model has changed since this form was opened/);
  one.held.refuse = null;
  await again(one);
  assert.equal(boxes(one)[0], "4");
});

test("a time that only the simulator misses opens the same form, and a question of the file keeps its simulated time", async () => {
  const one = await page(filled, { path: null, lacks: "# mine\n" });
  one.app.draft.edit(`${filled}# mine\n`);
  await one.follow();
  await turn();
  const sheet = one.sheet(), lines = sheet.querySelectorAll("label");
  assert.equal(document.body.children.length, 1);
  assert.deepEqual(lines.map(line => [line.textContent, line.hidden]).slice(-2), [["Simulated timeFrom the draftshorizon", true], ["Local repairExamplelocal_repair", false]]);
  // The simulator still misses it, so the reason is shown and the form stays.
  assert.match(sheet.querySelectorAll("p").map(line => line.textContent).join(), /a: write local_repair/);
  assert.equal(one.checked.at(-1).match(/horizon: 6/g).length, 1);
});

test("a failure that the page does not show any more is not followed", async () => {
  const one = await page(filled, { path: null });
  one.app.state.case = "2";
  await one.follow();
  assert.deepEqual([one.sent, document.body.children.length], [[], 0]);
});

test("Undo waits for the end of the run, and stays when the server is still at it", async () => {
  const one = await page(filled, { path: null });
  let end = null;
  Object.assign(one.app, { running: true, ended: () => new Promise(done => { end = done; }) });
  const work = undo(one.app, back, filled, { disk: plain, draft: plain });
  await turn();
  assert.deepEqual([one.tried, one.said.at(-1)], [[], ["Undo after the run: a.yaml"]]);
  one.app.running = false;
  one.held.refuse = "running";
  end();
  await work;
  assert.equal(one.disk.a.text, filled);
  const [message, again] = one.said.at(-1);
  assert.deepEqual([message, again.textContent], ["running", "Undo"]);
  one.held.refuse = null;
  again.send("click");
  await turn();
  assert.equal(one.disk.a.text, plain);
});

test("the dialog shows every line that the file gets, also of earlier edits", async () => {
  const one = await page(filled, { path: null });
  one.app.draft.edit(filled.replace("horizon: 6", "horizon: 7").replace("failures: {}", "failures: {spare: {links: one}}"));
  await one.follow();
  await turn();
  const lines = one.sheet().querySelector("pre").children.map(line => line.textContent);
  assert.deepEqual(lines.map(line => line.slice(0, 1)), ["−", "+", "−", "+"]);
  assert.match(lines[1], /spare/);
  assert.match(lines[3], /horizon: 7/);
});

test("Undo gives back the file as it was on disk, and keeps the edits that were not saved", async () => {
  const one = await page(filled, { path: null });
  await undo(one.app, back, filled, { disk: plain, draft: `${plain}# mine\n` });
  assert.deepEqual([one.disk.a.text, one.app.draft.saved, one.app.draft.text], [plain, plain, `${plain}# mine\n`]);
});
