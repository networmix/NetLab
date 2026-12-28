import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { readAddress, writeAddress } from "../../../netlab_ui/static/frame/address.js";
import { createDraft } from "../../../netlab_ui/static/frame/draft.js";
import { createFiles, fileAddress } from "../../../netlab_ui/static/frame/files.js";
import { currentRecord, recordAddress } from "../../../netlab_ui/static/frame/record.js";
import { leaveNumbers } from "../../../netlab_ui/static/frame/stale.js";
import { createVisit } from "../../../netlab_ui/static/frame/visit.js";
import { up as upFromCase } from "../../../netlab_ui/static/pages/case/page.js";
import { up as upFromRun } from "../../../netlab_ui/static/pages/run/page.js";
import { up as upFromStudy } from "../../../netlab_ui/static/pages/study/page.js";

test("an address gives back the page and its state", () => {
  const state = { record: "runs/a b & c.run.json", case: "12", at: "3.2", node: "leaf[1]/x=#ü?", tab: "fib" };
  const address = writeAddress("case", state);
  assert.deepEqual(readAddress(address), { page: "case", state });
  assert.match(address, /^#\/case\?record=runs\/a\+b/);
  assert.equal(writeAddress("model", { file: null, tab: undefined, part: "" }), "#/model");
  assert.deepEqual(readAddress(writeAddress("run", { run: 0 })), { page: "run", state: { run: "0" } });
});

test("the launch file has the same address as a file selected in the project", () => {
  for (const [kind, name, page, key] of [
    ["model", "a & b.yaml", "model", "file"],
    ["recipe", "a.recipe.yaml", "model", "file"],
    ["run", "a.run.json", "results", "record"],
    ["plan", "a.plan.json", "results", "record"],
    ["input", "a.csv", "input", "file"],
  ]) {
    assert.deepEqual(fileAddress(kind, name), { page, state: { [key]: name } });
  }
});

test("a session key and other fragments are no addresses", () => {
  for (const fragment of ["", "#", `#${"a".repeat(43)}`, "#edit", "#/Model", "#/model/x"]) assert.equal(readAddress(fragment), null);
});

test("links within one record keep its revision and recovery opens the current file", () => {
  const from = { record: "a.run.json", revision: "old", question: "q", case: 2, above: "#/study?record=x" };
  for (const page of ["results", "case", "run", "study", "tables"]) {
    const next = recordAddress({ record: from.record, question: "r" }, from);
    assert.equal(readAddress(writeAddress(page, next)).state.revision, "old");
    const current = currentRecord(page, from);
    assert.equal(current.page, page === "case" ? "results" : page);
    assert.deepEqual(readAddress(writeAddress(current.page, recordAddress(current.state, from))).state, { record: from.record });
  }
  assert.equal(recordAddress({ record: "b.run.json" }, from).revision, undefined);
  assert.equal(recordAddress({ record: from.record, revision: "new" }, from).revision, "new");
  const compared = { record: "study.plan.json", revision: "own", versus: "other.plan.json", versus_revision: "other" };
  assert.deepEqual(currentRecord("study", compared, true), { page: "study", state: { ...compared, versus_revision: null } });
});

test("an opening reports the checked revision and can read the same path again", async () => {
  const entry = { id: "file", name: "same.run.json", kind: "run" };
  const project = { files: [entry], inventory: [entry] };
  let version = "first", reads = 0;
  const request = async (path, body) => {
    assert.equal(path, "/open");
    assert.deepEqual(body, { id: "file" });
    reads++;
    if (!version) throw Object.assign(new Error("The selected file is unavailable"), { code: "not_found" });
    return { ...project, record_revision: version };
  };
  const files = createFiles(project), visit = createVisit(request);
  assert.equal((await files.openRecord(entry.name, visit)).revision, "first");
  assert.equal((await files.openRecord(entry.name, visit, { expected: "first" })).revision, "first");
  assert.equal(reads, 1);
  version = "second";
  assert.equal((await files.openRecord(entry.name, visit, { again: true })).revision, "second");
  assert.equal(reads, 2);
  assert.equal((await files.openRecord(entry.name, visit, { expected: "first" })).revision, "second");
  assert.equal(reads, 3);
  version = null;
  assert.equal(await files.openRecord(entry.name, visit, { expected: "second", again: true }), null);
  assert.equal(await files.openRecord(entry.name, visit, { expected: "second" }), null);
  assert.equal(reads, 5);
});

test("a new project drops the previous checked record and late file lists", async () => {
  const path = "same.run.json", entry = { id: "file", name: path, kind: "run" };
  const first = { name: "old", files: [entry], inventory: [entry], record_revision: "before" };
  const next = { ...first, name: "new", record_revision: "after" };
  let release, reads = 0;
  const request = async (path, body) => {
    if (path === "/files") return new Promise(done => { release = () => done(first); });
    if (body.example) return next;
    reads++;
    return reads === 1 ? first : next;
  };
  const files = createFiles(first), visit = createVisit(request);
  assert.equal((await files.openRecord(path, visit)).revision, "before");
  const refreshing = files.refresh(visit), previous = files.signal;
  files.replace(await files.openExample("timed", { request }));
  assert.equal(previous.aborted, true);
  release();
  await assert.rejects(refreshing, { name: "AbortError" });
  assert.equal(files.project.name, "new");
  assert.equal((await files.openRecord(path, visit)).revision, "after");
  assert.equal(reads, 2);
});

test("each level leads one level up and keeps the rest of the address", () => {
  const seen = (up, state) => {
    const steps = [];
    for (let at = { page: null, state }; at && at.page !== "results"; at = up(at.state)) steps.push(at.state);
    return steps.map(one => Object.keys(one).join());
  };
  assert.deepEqual(seen(upFromCase, { record: "a", case: "1", at: "2", node: "A" }), ["record,case,at,node", "record,case,at"]);
  assert.deepEqual(upFromCase({ record: "a", question: "q", case: "1", at: "2", tab: "fib" }), { page: "results", state: { record: "a", question: "q" } });
  // The record that stands beside this one stays there.
  assert.deepEqual(upFromCase({ record: "a", question: "q", case: "1", versus: "b", versus_revision: "two" }).state, { record: "a", question: "q", versus: "b", versus_revision: "two" });
  assert.deepEqual(seen(upFromRun, { record: "a", run: "1", from: "2", to: "3" }), ["record,run,from,to", "record,run"]);
  assert.deepEqual(seen(upFromStudy, { record: "a", variant: "b" }), ["record,variant", "record"]);
});

test("an event keeps the list of its Run and can still link directly to another page", () => {
  const parent = { record: "study.plan.json", tab: "cases", versus: "other.plan.json", other_variant: '["Wide"]' };
  const above = writeAddress("study", parent);
  const event = { record: "variant.run.json", question: "timed", run: "0", event: "864001/1", at: "before", run_above: above };
  const run = { page: "run", state: { record: event.record, question: "timed", run: "0", at: event.event, above } };
  assert.deepEqual(upFromCase(event), run);
  assert.deepEqual(upFromRun(upFromRun(run.state).state), { page: "study", state: parent });
  const direct = { record: "other.plan.json", table: "runs" };
  assert.deepEqual(upFromCase({ ...event, above: writeAddress("tables", direct) }), { page: "tables", state: direct });
});

// A project of nested folders, as the server lists it: one folder at a time, with ids that last for one session.
function project(tree) {
  const ids = new Map(), inventory = [], asked = [];
  const id = path => ids.get(path) ?? (ids.set(path, `id${ids.size}`), ids.get(path));
  const list = folder => {
    const inside = Object.entries(folder.split("/").filter(Boolean).reduce((at, step) => at[step], tree));
    const files = inside.map(([name, value]) => {
      const path = folder + name, kind = value === true ? "model" : "folder";
      if (value === true && !inventory.some(one => one.name === path)) inventory.push({ id: id(path), name: path, kind });
      return { id: id(value === true ? path : `${path}/`), name, kind };
    });
    if (folder) files.unshift({ id: id(folder.replace(/[^/]+\/$/, "")), name: "..", kind: "folder" });
    return { files, inventory: [...inventory] };
  };
  id("");
  const request = async (_, body) => { asked.push(body.id); return list([...ids].find(([, one]) => one === body.id)[0]); };
  return { asked, files: createFiles(list("")), visit: createVisit(request) };
}

test("a path finds its file in a folder that nobody has opened yet", async () => {
  const { asked, files, visit } = project({ "a.yaml": true, nets: { "b.yaml": true, old: { "a.yaml": true } }, more: { "c.yaml": true } });
  assert.equal((await files.find("a.yaml", visit)).name, "a.yaml");
  assert.equal(asked.length, 0);
  assert.equal((await files.find("nets/old/a.yaml", visit)).name, "nets/old/a.yaml");
  assert.equal((await files.find("more/c.yaml", visit)).name, "more/c.yaml");
  for (const path of ["gone.yaml", "nets", "nets/gone/a.yaml", "../a.yaml", "nets/../more/d.yaml"]) assert.equal(await files.find(path, visit), null, path);
  assert.equal(files.pathOf(files.project.files.at(-1)).includes("undefined"), false);
});

test("the files beside a model stay known when another folder is shown", async () => {
  const { files, visit } = project({ "a.yaml": true, nets: { "b.yaml": true, "c.yaml": true, old: { "d.yaml": true } } });
  await files.find("nets/old/d.yaml", visit);
  assert.deepEqual(files.beside("nets/b.yaml").map(one => one.name), ["b.yaml", "c.yaml"]);
  assert.deepEqual(files.beside("a.yaml").map(one => one.name), ["a.yaml"]);
  assert.deepEqual(files.beside(null).map(one => one.name), ["..", "d.yaml"]);
});

test("a draft tells whether it has changes that are not saved", async () => {
  const draft = createDraft(), visit = createVisit(async () => ({ text: "a: 1\n", revision: "r1" }));
  let calls = 0;
  draft.on(() => { calls += 1; });
  await draft.open({ id: "x" }, "a.yaml", visit);
  assert.deepEqual([draft.file, draft.text, draft.changed, draft.revision], ["a.yaml", "a: 1\n", false, "r1"]);
  draft.edit("a: 2\n");
  draft.edit("a: 2\n");
  assert.deepEqual([draft.changed, calls], [true, 2]);
  // The person went on writing while the server saved.
  const saving = draft.save(async text => { assert.equal(text, "a: 2\n"); return { file: "a.yaml", id: "x", revision: "r2" }; });
  draft.edit("a: 3\n");
  await saving;
  assert.deepEqual([draft.text, draft.changed, draft.revision], ["a: 3\n", true, "r2"]);
  // Another file was opened while the server saved.
  const late = draft.save(async () => ({ file: "a.yaml", id: "x", revision: "r3" }));
  await draft.open({ id: "y" }, "b.yaml", visit);
  await late;
  assert.deepEqual([draft.file, draft.revision, draft.changed], ["b.yaml", "r1", false]);
});

test("the page lists its own files only", () => {
  const page = readFileSync(new URL("../../../netlab_ui/static/index.html", import.meta.url), "utf8");
  assert.deepEqual([...page.matchAll(/(?:href|src)="([^"]+)"/g)].map(one => one[1]), [
    "/static/netlab.svg", "/static/style/base.css", "/static/style/frame.css", "/static/map/map.css", "/static/main.js"]);
});

test("the numbers of the choice before leave, and the control that made it stays", () => {
  const node = (...children) => ({ dataset: {}, children, contains: one => children.some(each => each === one || each.contains(one)) });
  const chosen = node(), beside = node(), row = node(chosen, beside), other = node(), page = { querySelectorAll: () => [row, other] };
  const marked = () => [row, chosen, beside, other].map(one => "old" in one.dataset), before = globalThis.document;
  globalThis.document = { activeElement: chosen };
  try {
    leaveNumbers(page, [["table", ["question"]]], { question: "a", tab: "x" }, { question: "a", tab: "y" });
    assert.deepEqual(marked(), [false, false, false, false]);
    leaveNumbers(page, [["table", ["question"]]], { question: "a" }, { question: "b" });
    assert.deepEqual(marked(), [false, false, true, true]);
  } finally { globalThis.document = before; }
});
