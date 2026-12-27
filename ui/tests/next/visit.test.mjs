// An answer that comes after the person has gone on changes nothing: no text, no page and no status.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { readAddress, writeAddress } from "../../../netlab_ui/static/next/frame/address.js";
import { createDraft } from "../../../netlab_ui/static/next/frame/draft.js";
import { createFiles } from "../../../netlab_ui/static/next/frame/files.js";
import { createVisit, patient } from "../../../netlab_ui/static/next/frame/visit.js";
import { pages } from "../../../netlab_ui/static/next/pages/index.js";

const page = id => new URL(`../../../netlab_ui/static/next/pages/${id}/page.js`, import.meta.url);
// The library of the editor looks at the document as soon as it is read, and has to find none.
const mounts = new Map(await Promise.all(pages.map(async ({ id }) => [id, (await import(page(id))).mount])));

// The little of a document that a page draws with.
class Node {
  constructor(tag) { Object.assign(this, { tag, attributes: {}, children: [], dataset: {}, listeners: {} }); }
  get ownerDocument() { return globalThis.document; }
  contains(node) { return this.children.includes(node); }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; }
  append(...nodes) { this.children.push(...nodes); }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  replaceChildren(...nodes) { this.children = nodes; }
  addEventListener(name, run) { this.listeners[name] = run; }
  matches() { return true; }
  get textContent() { return this.children.map(one => one.textContent ?? String(one)).join(""); }
}
globalThis.document = { createElement: tag => new Node(tag) };

/** A project of two models and two records whose answers come when the test lets them. */
function workspace(results = "run", readTable = table, source = "model") {
  const names = ["A.yaml", "B.yaml", `A.${results}.json`, `B.${results}.json`], waiting = [], said = [];
  const inventory = names.map((name, i) => ({ id: String(i), name, kind: name.endsWith("json") ? results : source }));
  const project = rows => ({ files: inventory, inventory, examples: [], rows });
  const request = (path, { id, plan }) => new Promise(resolve => waiting.push(() => {
    if (path === "/screens/table") resolve(readTable(names[plan]));
    else if (path === "/screens/run") resolve({ questions: [] });
    else if (path === "/source") resolve({ text: `text of ${names[id]}`, revision: id });
    else resolve(project([{ name: names[id], status: "completed" }]));
  }));
  const draft = createDraft(), files = createFiles({ request }, project([]));
  const app = { request, files, draft, state: {}, href: () => "#", move: (...all) => said.push(all), open: (...all) => said.push(all), say: one => said.push(one), refresh() {}, leaving: run => run(), help() {} };
  return { app, waiting, said, visit: () => createVisit(request) };
}
const table = label => ({
  table: "cases", tables: [{ key: "cases", label, available: true }],
  columns: [], available_columns: [], rows: [], group_by: [], sort: [], filters: [],
  selection: {}, choices: [], available: 0, matched: 0, progress: { running: false },
});
/** The editor of the model page needs a browser. The page itself opens the file. */
const work = (host, app) => ({ show() { host.replaceChildren(app.draft.text); }, actions: () => [], status: () => [] });
const settled = () => new Promise(done => setTimeout(done, 5));

for (const { id, section } of pages) {
  test(`${id}: the answer about A comes after the person has asked for B`, async () => {
    const results = id === "tables" ? "plan" : "run";
    const { app, waiting, said, visit } = workspace(results, table, id === "input" ? "input" : "model"), mount = mounts.get(id), host = new Node("section");
    const { show } = mount(host, app, { work }), key = section === "model" ? "file" : "record", end = section === "model" ? "yaml" : `${results}.json`;
    const first = visit(), second = visit();
    const gone = assert.rejects(first(show({ [key]: `A.${end}` }, first)), { name: "AbortError" });
    await settled();
    assert.equal(waiting.length, 1, "the page has asked for A");
    first.end();
    const shown = second(show({ [key]: `B.${end}` }, second));
    await settled();
    const before = JSON.stringify(host);
    waiting.shift()();
    await gone;
    await settled();
    assert.deepEqual([JSON.stringify(host), app.draft.file, app.draft.text, files(app), said], [before, null, "", [], []]);
    waiting.shift()();
    await settled();
    if (id === "run" || id === "tables") {
      assert.equal(waiting.length, 1, `the ${id} page has asked for the checked reading of B`);
      waiting.shift()();
      await shown;
    } else if (waiting.length) {  // The page has more to ask about B. The person goes on again before that comes.
      const drawn = JSON.stringify(host), over = assert.rejects(shown, { name: "AbortError" });
      second.end();
      for (const answer of waiting.splice(0)) answer();
      await over;
      assert.equal(JSON.stringify(host), drawn);
    } else await shown;
    if (id === "input") assert.equal(host.children.at(-1).textContent, "text of B.yaml");
    else assert.equal(section === "model" ? app.draft.text : files(app)[0], section === "model" ? "text of B.yaml" : `B.${end}`);
    assert.ok(!JSON.stringify(host).includes(`A.${end}`));
  });
}
const files = app => app.files.project.rows.map(row => row.name);

test("tables: an old query cannot replace the table of the current plan", async () => {
  const { app, waiting, said, visit } = workspace("plan"), { mount } = await import(page("tables")), host = new Node("section");
  const { show, actions } = mount(host, app), first = visit(), second = visit();
  const gone = assert.rejects(first(show({ record: "A.plan.json" }, first)), { name: "AbortError" });
  await settled();
  waiting.shift()();
  await settled();
  assert.equal(waiting.length, 1, "A is waiting for its table");
  const answerA = waiting.shift();
  first.end();
  const shown = second(show({ record: "B.plan.json" }, second));
  await settled();
  waiting.shift()();
  await settled();
  waiting.shift()();
  await shown;
  assert.match(host.textContent, /B\.plan\.json/);
  assert.equal(actions()[0].disabled, false);
  const before = JSON.stringify(host);
  answerA();
  await gone;
  assert.deepEqual([JSON.stringify(host), files(app), said], [before, ["B.plan.json"], []]);
});

test("tables: a response that fails to draw cannot be exported", async () => {
  const { app, waiting, visit } = workspace("plan", name => ({ ...table(name), columns: null }));
  const { mount } = await import(page("tables")), host = new Node("section");
  const { show, actions } = mount(host, app), current = visit();
  const shown = show({ record: "A.plan.json" }, current);
  await settled();
  waiting.shift()();
  await settled();
  waiting.shift()();
  await shown;
  assert.match(host.textContent, /Reload table/);
  assert.equal(actions()[0].disabled, true);
});

test("tables: a run named summary keeps its value and links back from Case to the current table", async () => {
  const names = ["first", "summary", "third", "fourth"];
  const { app, waiting, visit } = workspace("plan", name => ({
    ...table(name), table: "runs", tables: [{ key: "runs", label: "Runs", available: true }],
    columns: [{ key: "row", label: "Run", kind: "dimension" },
      { key: "area", label: "Delivered", kind: "metric", display: "percent", summary_label: "mean of runs" }],
    rows: names.map(row => ({ id: row, row, area: { exact: "1/2", approx: 0.5 },
      case_ref: { record_revision: row, question: "q", study_index: 0, case_index: 0 } })),
    case_records: Object.fromEntries(names.map(row => [row, `${row}.run.json`])),
    summary: { area: { exact: "1/4", approx: 0.25 } },
    total: names.length,
  }));
  const { mount } = await import(page("tables")), host = new Node("section"), current = visit();
  app.href = writeAddress;
  const state = {
    record: "A.plan.json", table: "runs", selection: '{"question":"q&next"}',
    filters: '[{"key":"area","text":"> 50%"}]', sort: '[{"key":"row","direction":"desc"}]',
    snapshot: "checked", cursor: "second/page",
  };
  const shown = mount(host, app).show(state, current);
  await settled();
  waiting.shift()();
  await settled();
  waiting.shift()();
  await shown;
  const descendants = node => [node, ...(node.children ?? []).flatMap(descendants)];
  const nodes = descendants(host);
  const body = nodes.find(node => node.tag === "tbody");
  const footer = nodes.find(node => node.tag === "tfoot");
  const links = descendants(body).filter(node => node.tag === "a");
  assert.deepEqual(links.map(node => node.textContent), names);
  const { page: target, state: destination } = readAddress(links[1].attributes.href);
  assert.equal(target, "case");
  assert.equal(destination.record, "summary.run.json");
  assert.equal(destination.case, "0");
  assert.deepEqual(readAddress(destination.above), { page: "tables", state });
  assert.equal(body.children[1].children[1].textContent, "50.00%");
  assert.deepEqual(footer.children[0].children.map(node => node.textContent), ["All", "25.00%mean of runs"]);
});

test("whatever a page waits for goes through its visit", () => {
  for (const { id } of pages) {
    const text = readFileSync(page(id), "utf8");
    assert.deepEqual(text.match(/^.*(?:\bawait (?!visit[(.])|\.then\().*$/gm) ?? [], [], id);
  }
});

test("a busy server is asked again, until the visit is over", async () => {
  const busy = () => Object.assign(new Error("Busy"), { code: "busy" });
  let calls = 0;
  const late = patient(async () => { calls += 1; if (calls < 3) throw busy(); return "answer"; }, { pause: 0 });
  assert.deepEqual([await late("/a", {}), calls], ["answer", 3]);
  const never = patient(async () => { calls += 1; throw busy(); }, { tries: 4, pause: 0 });
  calls = 0;
  await assert.rejects(never("/a", {}), /Busy/);
  assert.equal(calls, 5);
  const refused = patient(async () => { calls += 1; throw new Error("No"); }, { pause: 0 });
  calls = 0;
  await assert.rejects(refused("/a", {}), /No/);
  assert.equal(calls, 1);
  const visit = createVisit(never);
  calls = 0;
  const asked = visit.request("/a", {});
  visit.end();
  await assert.rejects(asked, { name: "AbortError" });
  assert.ok(calls <= 1, String(calls));
});
