// A model that is too large for the editor is checked and run as a file, and its text is never taken for an empty one.
import assert from "node:assert/strict";
import test from "node:test";
import { createDraft } from "../../../netlab_ui/static/frame/draft.js";
import { createFiles } from "../../../netlab_ui/static/frame/files.js";
import { createVisit } from "../../../netlab_ui/static/frame/visit.js";

const { mount } = await import("../../../netlab_ui/static/pages/model/page.js");
const { Node } = await import("./document.mjs");
const settled = () => new Promise(done => { setTimeout(done, 5); });

/** The model page of a project with a large and a small model. `check` answers the check of the large one. */
async function opened(check) {
  const inventory = ["big.yaml", "small.yaml"].map((name, i) => ({ id: String(i), name, kind: "model" })), sent = [], shown = [], disk = { revision: "r" };
  const project = { files: inventory, inventory, examples: [], rows: [], limits: { editor_bytes: 2097152 } };
  const request = async (path, body) => {
    sent.push([path, body]);
    if (path === "/source") return body.id === "0" ? { text: null, size: 3e6, revision: disk.revision } : { text: "a: 1", revision: "s" };
    if (path === "/input") return { revision: disk.revision };
    return path === "/preview/file" ? check() : project;
  };
  const draft = createDraft(), files = createFiles({ request }, project), runs = [];
  const app = { request, files, draft, place: null, state: {}, say: one => shown.push(one), refresh() {}, move() {}, open: (page, state, options) => show(state.file, options), run: async (mine, options) => { runs.push([mine.answer.proof, options]); } };
  const work = (host, { draft }) => ({ show() { host.replaceChildren(draft.text); }, menu: () => [], actions: () => [], status: () => [] });
  const host = new Node("section"), page = mount(host, app, { work });
  let leave = new AbortController();
  const show = async (file, options) => {
    leave.abort();
    leave = new AbortController();
    app.place = leave.signal;
    await page.show({ file }, createVisit(request), options);
    await settled();
  };
  await show("big.yaml");
  return { page, host, draft, sent, runs, show, shown, disk };
}
const good = () => ({ study: false, rows: 0, questions: [{ name: "q", type: "placement" }] });
const checks = sent => sent.filter(([path]) => path === "/preview/file").length;

test("a large model runs as the file that was checked", async () => {
  const { page, host, runs, sent } = await opened(good), [run] = page.actions();
  assert.match(host.textContent, /3 MB.*2\.1 MB.*NetLab accepts this model/);
  assert.deepEqual(sent.find(([path]) => path === "/preview/file")[1], { id: "0", revision: "r", inputs: [], libraries: [], results: [] });
  assert.equal(run.disabled, false);
  await run.run();
  assert.deepEqual(runs, [[{ kind: "file", id: "0", revision: "r" }, { study: false, settings: { questions: [], settings: {} } }]]);
});

test("a large model with an error says it and does not run", async () => {
  const { page, host } = await opened(() => { throw Object.assign(new Error("/folder/big.yaml: No such node."), { issues: [{ message: "No such node." }] }); });
  assert.match(host.textContent, /No such node\.Check again/);
  assert.doesNotMatch(host.textContent, /folder/);
  assert.deepEqual(page.actions().map(one => one.disabled), [true, true]);
});

test("a person who comes back to a large model finds no empty editor", async () => {
  const { page, host, draft, sent, show } = await opened(good);
  await show("big.yaml");
  assert.match(host.textContent, /3 MB/);
  assert.equal(checks(sent), 1);
  assert.deepEqual(page.actions().map(one => one.id), ["run", "options"]);
  assert.throws(() => draft.edit("network: {}"), TypeError);
  assert.equal(draft.changed, false);
  await show("small.yaml");
  assert.equal(host.textContent, "a: 1");
  draft.edit("a: 2");
  assert.equal(draft.changed, true);
});

for (const [way, back] of [["to the page", one => one.show("big.yaml")], ["to the window", async () => { window.dispatchEvent(new Event("focus")); await settled(); }]]) {
  test(`a large model that another program has replaced is checked again when a person comes back ${way}`, async () => {
    const answers = [good, () => { throw new Error("No such node."); }], one = await opened(() => answers.shift()()), { page, host, sent, disk } = one;
    disk.revision = "later";
    const waits = back(one);
    assert.equal(page.actions()[0].disabled, true, "what was said before allows no run while the file is looked at");
    await waits;
    await settled();
    assert.match(host.textContent, /No such node/);
    assert.equal(page.actions()[0].disabled, true);
    assert.equal(sent.filter(([path]) => path === "/preview/file").at(-1)[1].revision, "later");
  });
}
