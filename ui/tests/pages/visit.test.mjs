// An answer that comes after the person has gone on changes nothing: no text, no page and no status.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { readAddress, writeAddress } from "../../../netlab_ui/static/frame/address.js";
import { createDraft } from "../../../netlab_ui/static/frame/draft.js";
import { createFiles } from "../../../netlab_ui/static/frame/files.js";
import { createInputVersions, readRecord } from "../../../netlab_ui/static/frame/record.js";
import { createVisit, patient, readingEnds, whileReading } from "../../../netlab_ui/static/frame/visit.js";
import { pages } from "../../../netlab_ui/static/pages/index.js";

const page = id => new URL(`../../../netlab_ui/static/pages/${id}/page.js`, import.meta.url);
// The library of the editor looks at the document as soon as it is read, and has to find none.
const mounts = new Map(await Promise.all(pages.map(async ({ id }) => [id, (await import(page(id))).mount])));
const { Node } = await import("./document.mjs");

/** A project of two models and two records whose answers come when the test lets them. */
function workspace(results = "run", readTable = table, source = "model") {
  const names = ["A.yaml", "B.yaml", `A.${results}.json`, `B.${results}.json`], waiting = [], said = [];
  const inventory = names.map((name, i) => ({ id: String(i), name, kind: name.endsWith("json") ? results : source }));
  const project = rows => ({ files: inventory, inventory, examples: [], rows });
  const record = { questions: [], tabs: [], lists: [], list: null, warnings: [], issues: [] };
  const request = (path, { id, plan }) => path === "/screens/record" ? Promise.resolve(record) : new Promise(resolve => waiting.push(() => {
    if (path === "/screens/table") resolve(readTable(names[plan]));
    else if (path === "/screens/run") resolve({ questions: [] });
    else if (path === "/source") resolve({ text: `text of ${names[id]}`, revision: id });
    else resolve({ ...project([{ name: names[id], status: "completed" }]), record_revision: id });
  }));
  const draft = createDraft(), files = createFiles(project([]));
  const app = { request, files, draft, state: {}, href: () => "#", move: (...all) => said.push(all), open: (...all) => said.push(all), say: one => said.push(one), refresh() {}, leaving: run => run(), help() {} };
  const open = show => async (state, visit) => {
    if (state.record) await readRecord(files, state, visit);
    return visit(show(state, visit));
  };
  return { app, waiting, said, open, visit: () => createVisit(request) };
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
    const { app, waiting, said, open, visit } = workspace(results, table, id === "input" ? "input" : "model"), mount = mounts.get(id), host = new Node("section");
    const show = open(mount(host, app, { work }).show), key = section === "model" ? "file" : "record", end = section === "model" ? "yaml" : `${results}.json`;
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

test("Study stops checking an unavailable finished job and leaves its reason visible", async () => {
  const host = new Node("section"), reason = "Output directory changed: results";
  const job = { id: "job", status: "failed", reason, location: "results",
    rows: [{ record: "results/1.run.json" }, { record: null }] };
  let requests = 0, waits = 0;
  const visit = createVisit(async path => {
    if (path === "/project") return { job };
    assert.equal(path, "/results");
    requests += 1;
    return { files: [] };
  });
  visit.waits = () => {
    assert.match(host.textContent, /Output directory changed/);
    assert.ok(++waits < 5, "a finished job has a bounded wait");
  };
  await mounts.get("study")(host, { href: () => "#" }).show({}, visit);
  assert.ok(requests > 1 && requests <= 5, "the listing has a limited time to catch up");
  assert.match(host.textContent, /Output directory changed/);
  assert.doesNotMatch(host.textContent, /Reading…|0 of/);
});

test("a saved plan opens from Results without listing all the files of its folder", async () => {
  const plan = { name: "results/plan.json", id: "plan", kind: "plan" };
  const project = { files: [], inventory: [], examples: [], rows: [] };
  const calls = [];
  const request = async (path, body) => {
    calls.push([path, body]);
    return path === "/results" ? { files: [plan] } : project;
  };
  const files = createFiles(project);
  assert.equal((await files.openRecord(plan.name, createVisit(request))).id, plan.id);
  assert.deepEqual(calls, [["/results", {}], ["/open", { id: plan.id }]]);
});

test("a run published by the workspace opens from a single-record project", async () => {
  const launch = { name: "original.run.json", id: "original", kind: "run" };
  const name = "results-0123456789abcdef/1.run.json";
  const run = { name, id: name, kind: "run" };
  const project = { files: [launch], inventory: [launch], launch_file: launch };
  const calls = [];
  const request = async (path, body) => {
    calls.push([path, body]);
    if (path === "/results") return { files: [run] };
    if (path === "/related") return null;
    return { ...project, record_revision: "published" };
  };
  const files = createFiles(project);
  assert.deepEqual(await files.openRecord(name, createVisit(request)), { ...run, revision: "published" });
  assert.deepEqual(calls, [["/results", { path: name }], ["/open", { id: name }]]);
});

test("study names the saved file and revision in its request", async () => {
  for (const [kind, target] of [
    ["plan", { plan: "saved", plan_revision: "checked" }],
    ["run", { record: "saved", record_revision: "checked" }],
  ]) {
    const calls = [], stop = new Error("request captured");
    const visit = createVisit(async (path, body) => {
      if (path === "/results") return { files: [] };
      if (path === "/screens/record") return { notice: null };
      calls.push([path, body]);
      throw stop;
    });
    visit.record = { kind, id: "saved", revision: "checked" };
    const host = new Node("section");
    const { show } = mounts.get("study")(host, { href: () => "#" });
    await show({ record: `example.${kind}.json` }, visit);
    assert.match(host.textContent, /request captured/);
    assert.deepEqual(calls, [["/screens/variants", { ...target, use_study_question: true, cost_normalization: "total" }]]);
  }
});

test("tables: an old query cannot replace the table of the current plan", async () => {
  const { app, waiting, said, open, visit } = workspace("plan"), { mount } = await import(page("tables")), host = new Node("section");
  const tables = mount(host, app), { actions } = tables, show = open(tables.show), first = visit(), second = visit();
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

test("tables: Link loads replaces the working status as soon as one record has rows", async () => {
  let reading = true, ready = false;
  const { app, waiting, open, visit } = workspace("plan", name => ({
    ...table(name), table: "link_loads", tables: [{ key: "link_loads", label: "Link loads", available: true }],
    columns: [{ key: "link", label: "Link", kind: "dimension" }],
    rows: ready ? [{ id: "l", link: "Alpha" }] : [],
    message: ready ? undefined : "No link directions are available for the selected cases.",
    progress: { running: reading, ready: ready ? (reading ? 1 : 2) : 0 }, missing_count: ready ? 0 : 2,
    missing: ready ? [] : [{ row: "one", message: "Reading results." }],
    available: ready ? 1 : 0, matched: ready ? 1 : 0,
    offset: 0, total: ready ? 1 : 0,
  }));
  const { mount } = await import(page("tables")), host = new Node("section"), current = visit();
  const { show, actions } = mount(host, app);
  const showing = open(show)({ record: "A.plan.json", table: "link_loads" }, current);
  await settled();
  waiting.shift()();
  await settled();
  assert.match(host.textContent, /Preparing link loads/);
  waiting.shift()();
  await showing;
  assert.match(host.textContent, /Preparing link loads/);
  assert.doesNotMatch(host.textContent, /0 of 0|Missing results|No link directions/);
  assert.equal(actions()[0].disabled, true);
  ready = true;
  await new Promise(done => setTimeout(done, 675));
  waiting.shift()();
  await settled();
  assert.match(host.textContent, /Alpha/);
  assert.doesNotMatch(host.textContent, /Preparing link loads/);
  assert.equal(actions()[0].disabled, true);
  reading = false;
  await new Promise(done => setTimeout(done, 675));
  waiting.shift()();
  await settled();
  assert.match(host.textContent, /Alpha/);
  assert.doesNotMatch(host.textContent, /Preparing link loads/);
  assert.equal(actions()[0].disabled, false);
});

test("tables: a response that fails to draw cannot be exported", async () => {
  const { app, waiting, open, visit } = workspace("plan", name => ({ ...table(name), columns: null }));
  const { mount } = await import(page("tables")), host = new Node("section");
  const { show, actions } = mount(host, app), current = visit();
  const shown = open(show)({ record: "A.plan.json" }, current);
  await settled();
  waiting.shift()();
  await settled();
  waiting.shift()();
  await shown;
  assert.match(host.textContent, /Reload table/);
  assert.equal(actions()[0].disabled, true);
});

test("tables: Link loads stays visible while a new query is pending and if it fails", async () => {
  const { app } = workspace("plan");
  const host = new Node("section");
  host.querySelector = selector => host.children.find(one => one.attributes.class === selector.slice(1));
  const answer = { ...table("loads"), table: "link_loads", tables: [{ key: "link_loads", label: "Link loads" }],
    columns: [{ key: "link", label: "Link", kind: "dimension" }], rows: [{ id: "l", link: "Alpha" }],
    available: 2, matched: 2, total: 2, offset: 0 };
  const { show, actions } = mounts.get("tables")(host, app);
  const path = { record: "A.plan.json", table: "link_loads" };
  const checked = request => Object.assign(createVisit(request), { record: { id: "1", kind: "plan", revision: "current" } });
  await show(path, checked(async () => answer));
  const previous = host.querySelector(".tables-content");
  previous.prepend = child => previous.children.unshift(child);
  const pending = Promise.withResolvers();
  const showing = show({ ...path, cursor: "next" }, checked(() => pending.promise));
  assert.equal(host.querySelector(".tables-content"), previous);
  assert.equal(actions()[0].disabled, true);
  await settled();
  pending.reject(new Error("Filter refused"));
  await showing;
  assert.match(host.textContent, /Filter refused.*Alpha/s);
  assert.doesNotMatch(host.textContent, /Preparing link loads/);
});

test("tables: Reload table drops a broken filter and retries a transient error", async () => {
  const scope = { record: "A.plan.json", table: "link_loads", filters: '[{"key":"case","op":"eq","value":"bad"}]',
    cursor: "next", snapshot: "checked" };
  for (const [filters, code, recovery] of [
    [scope.filters, "invalid", [{ cursor: null, snapshot: null, filters: null }]],
    ["{", "invalid", [{ cursor: null, snapshot: null, filters: null }]],
    [scope.filters, "timeout", ["tables", scope, { again: true }]],
  ]) {
    const { app, said } = workspace("plan"), host = new Node("section");
    const checked = Object.assign(createVisit(async () => { throw Object.assign(new Error("Refused"), { code }); }),
      { record: { id: "1", kind: "plan", revision: "current" } });
    await mounts.get("tables")(host, app).show({ ...scope, filters }, checked);
    const notice = host.children.find(one => one.attributes?.class === "tables-problem");
    const reload = notice.children.find(one => one.tag === "button" && one.textContent === "Reload table");
    reload.listeners.click();
    assert.deepEqual(said, [recovery]);
  }
});

test("tables: a run named summary keeps its value and links back from Case to the current table", async () => {
  const names = ["first", "summary", "third", "fourth"];
  const { app, waiting, open, visit } = workspace("plan", name => ({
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
  const shown = open(mount(host, app).show)(state, current);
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
  assert.equal(destination.revision, "summary");
  assert.equal(destination.case, "0");
  assert.deepEqual(readAddress(destination.above), { page: "tables", state });
  assert.equal(body.children[1].children[1].textContent, "50.0%");
  assert.deepEqual(footer.children[0].children.map(node => node.textContent), ["All", "25.0%mean of runs"]);
});

test("whatever a page waits for goes through its visit", () => {
  for (const { id } of pages) {
    const text = readFileSync(page(id), "utf8");
    assert.deepEqual(text.match(/^.*(?:\bawait (?!visit[(.])|\.then\().*$/gm) ?? [], [], id);
  }
});

test("a wait ends once, leaving a final refusal at the same place", async () => {
  for (const code of [null, "invalid", "too_large", "internal", "busy", "record-reading", "record_changed", "comparison_changed"]) {
    const visit = createVisit(() => {});
    const node = new Node("p"), refusal = Object.assign(new Error("Could not read the record"), { code });
    node.textContent = "Reading…";
    let ends = 0;
    const read = whileReading(visit, () => {
      if (code) throw refusal;
      return "answer";
    }, reason => { ends++; readingEnds(node, reason); });
    if (["busy", "record-reading", "record_changed", "comparison_changed"].includes(code)) {
      await assert.rejects(read, refusal);
    } else assert.equal(await read, code ? null : "answer");
    visit.end();
    assert.equal(ends, 1, code);
    const final = ["invalid", "too_large", "internal"].includes(code);
    assert.equal(node.textContent, final ? refusal.message : "", code);
    assert.equal(node.getAttribute("role"), final ? "alert" : null, code);
  }
  const visit = createVisit(() => {}), pending = Promise.withResolvers(), reasons = [];
  const read = whileReading(visit, () => pending.promise, reason => reasons.push(reason));
  visit.end();
  assert.deepEqual(reasons, [null], "the wait ends before a late answer");
  pending.reject(new Error("Late refusal"));
  await assert.rejects(read, { name: "AbortError" });
  assert.deepEqual(reasons, [null], "the refusal belongs to the old visit");
});

test("a server that answers later is asked until it does, fails, or the visit is over", async () => {
  const refusal = code => Object.assign(new Error(code), { code });
  let calls = 0, waits = [];
  const onWait = reason => { waits.push(reason); return () => waits.push(`end of ${reason}`); };
  const until = (last, answer, reason = () => "busy") => patient(async () => { calls += 1; if (calls < last) throw refusal(reason(calls)); return answer(); }, { pause: 0, moment: 0, onWait });
  assert.deepEqual([await until(100, () => "answer")("/a", {}), calls, waits], ["answer", 100, ["busy", "end of busy"]]);
  [calls, waits] = [0, []];
  await until(4, () => "answer", at => at < 3 ? "busy" : "record-reading")("/a", {});
  assert.deepEqual(waits, ["busy", "end of busy", "record-reading", "end of record-reading"]);
  [calls, waits] = [0, []];
  await assert.rejects(until(3, () => { throw new Error("Failed to fetch"); })("/a", {}), /Failed to fetch/);
  assert.deepEqual([calls, waits], [3, ["busy", "end of busy"]]);
  [calls, waits] = [0, []];
  await patient(async () => { calls += 1; if (calls < 3) throw refusal("busy"); }, { pause: 0, onWait })("/a", {});
  assert.deepEqual(waits, [], "a short wait is not told");
  const visit = createVisit(until(Infinity)), asked = visit.request("/a", {});
  calls = 0;
  visit.end();
  await assert.rejects(asked, { name: "AbortError" });
  await settled();
  assert.ok(calls <= 1, String(calls));
});

test("the versions of the inputs are asked for again when a record is being replaced", async () => {
  const refusal = code => Object.assign(new Error(code), { code });
  const asked = async (...replies) => {
    const visit = createVisit(async () => {
      const reply = replies.length > 1 ? replies.shift() : replies[0];
      if (typeof reply === "string") throw refusal(reply);
      return { changes: reply };
    });
    visit.record = { id: "a", name: "a.run.json", revision: "r", source: { read: true } };
    const versions = createInputVersions(() => {}, {});
    await versions.read(visit);
    return versions.root.hidden ? "" : versions.root.textContent;
  };
  await assert.rejects(asked("conflict", "record_changed"), { code: "record_changed" });
  assert.equal(await asked("conflict"), "Input versions unavailable", "what does not settle is said");
  const replies = ["conflict", { changes: [] }];
  const visit = createVisit(async () => {
    const reply = replies.shift();
    if (typeof reply === "string") throw refusal(reply);
    return reply;
  });
  visit.record = { id: "a", name: "a.run.json", revision: "r", source: { read: true } };
  await createInputVersions(() => {}, {}).read(Object.assign(visit, { modelRead: now => assert.equal(now([{ name: "a.run.json", model_sha256: "m" }]), "m") }));
  assert.deepEqual(replies, [], "the second answer was taken");
});


const descendants = node => [node, ...(node.children ?? []).flatMap(descendants)];

async function rendered(id, replies, state = {}) {
  const host = new Node("section"), name = id === "run" ? "A.run.json" : "A.plan.json";
  const request = async path => {
    assert.ok(Object.hasOwn(replies, path), path);
    return replies[path];
  };
  const visit = createVisit(request);
  visit.record = { kind: id === "run" ? "run" : "plan", id: "A", revision: "checked" };
  const address = { record: name, ...state };
  await mounts.get(id)(host, { href: writeAddress, state: address }).show(address, visit);
  return descendants(host);
}


test("Study polls the network line without replacing its details, numbers or pickers", async () => {
  const host = new Node("section"), name = "A.plan.json", beside = "B.plan.json";
  host.querySelector = selector => descendants(host).find(one => one.attributes?.class === selector.slice(1));
  host.clientWidth = 850;
  globalThis.getComputedStyle = () => ({ paddingLeft: "0", paddingRight: "0" });
  const variant = { variant: { type: "str", value: "thin" }, label: "thin", rows: [] };
  const entry = {
    own: ["thin-10"], other: ["thin-10"],
    network: { total: 1, fields: [{ kind: "links", status: "changed", field: "capacity", count: 1 }] },
    selection: [], different_seeds: [], different_samples: false,
  };
  const first = {
    variants: [variant], sources: [], metrics: [], questions: [], seeds: [],
    run_status: { completed: 2 }, progress: { total: 2, running: false },
  };
  const reply = (pending, unavailable = 0) => ({
    ...first, other_revision: "other",
    other: {
      variants: [variant], metrics: [], declared_metrics: [], scopes: [{ question: "fit", study: "wires" }], paired: [], matching_scopes: [],
      network_comparison: { pairs: 2, pending, unavailable, missing: 0 },
      network_differences: [entry, ...unavailable ? [{
        ...entry, own: ["wide-10"], other: ["wide-10"], network: { reading: { state: "Not compared", message: "Reading stopped" } },
      }] : []],
    },
  });
  const secondRead = Promise.withResolvers(), polling = Promise.withResolvers(), last = Promise.withResolvers(), interests = [];
  let checks = 0;
  const request = async (path, body) => {
    if (path === "/results") return { files: [{ name, id: "A" }, { name: beside, id: "B" }] };
    if (path === "/screens/network-interest") {
      interests.push(body);
      return { visit: "visit" };
    }
    assert.equal(path, "/screens/variants");
    if (!body.other) return first;
    assert.equal(body.network_visit, "visit");
    if (++checks === 1) return { ...reply(0), other_running: true };
    if (checks === 2) {
      secondRead.resolve();
      return reply(1);
    }
    polling.resolve();
    return last.promise;
  };
  const visit = Object.assign(createVisit(request), {
    record: { id: "A", kind: "plan", revision: "own" }, pin() {},
  });
  const state = { record: name, versus: beside };
  const app = {
    state, href: writeAddress,
    async request(path, body) {
      assert.equal(path, "/screens/network-interest");
      interests.push(body);
      return { visit: "visit" };
    },
  };
  const showing = mounts.get("study")(host, app).show(state, visit);
  await Promise.race([secondRead.promise, showing.then(() => assert.fail("Study stopped before the other rows were read"))]);
  await settled();
  const line = host.querySelector(".study-network-differences");
  const [status, details] = line.children, [summary] = details.children;
  assert.equal(status.textContent, "capacity of 1 link · 1 of 2 pairs");
  assert.match(status.getAttribute("data-comparison"), /Comparing networks/);
  details.setAttribute("open", "");
  const table = host.querySelector(".overview");
  const pickers = descendants(host).filter(node => node.tag === "select");
  assert.ok(pickers.length > 0);
  assert.ok(!host.textContent.includes("Its question"));
  assert.ok(!host.textContent.includes("Its variant"));
  await Promise.race([polling.promise, showing.then(() => assert.fail("Study stopped before its comparison settled"))]);
  last.resolve(reply(0, 1));
  await showing;
  assert.equal(host.querySelector(".study-network-differences"), line);
  assert.equal(host.querySelector(".overview"), table);
  const remaining = descendants(host).filter(node => node.tag === "select");
  pickers.forEach((picker, index) => assert.equal(remaining[index], picker));
  assert.equal(line.children[0], status);
  assert.match(status.textContent, /Not compared · 1 of 2 pairs/);
  assert.equal(line.children[1], details);
  assert.equal(details.children[0], summary);
  assert.equal(details.attributes.open, "");
  assert.match(details.textContent, /wide-10.*Not compared/);
  assert.deepEqual(interests, [{}, { leave: "visit" }]);
});

test("Study has the other run read ahead while its own is read, and leaves both visits", async () => {
  const name = "A.plan.json", beside = "B.plan.json", second = Promise.withResolvers(), asked = [];
  let polls = 0, opened = 0;
  const own = running => ({
    variants: [], sources: [], metrics: [], questions: [], seeds: [],
    run_status: { completed: 1 }, progress: { total: 2, running },
  });
  const interest = body => {
    asked.push(body);
    return Object.keys(body).length ? {} : { visit: `visit ${++opened}` };
  };
  const visit = Object.assign(createVisit(async (path, body, { signal }) => {
    if (path === "/results") return { files: [{ name, id: "A", kind: "plan" }, { name: beside, id: "B", kind: "plan" }] };
    if (path === "/screens/network-interest") return interest(body);
    if (!body.other) return own(++polls === 1);
    second.resolve();
    return new Promise((_, refuse) => { signal.addEventListener("abort", () => refuse(signal.reason)); });
  }), { record: { id: "A", kind: "plan", revision: "own" }, pin() {} });
  const state = { record: name, versus: beside };
  const app = { state, href: writeAddress, request: async (_, body) => interest(body) };
  const host = new Node("section");
  host.querySelector = selector => descendants(host).find(one => one.attributes?.class === selector.slice(1));
  const showing = mounts.get("study")(host, app).show(state, visit);
  await Promise.race([second.promise, showing.then(() => assert.fail("Study stopped before it asked for the other run"))]);
  assert.deepEqual(asked, [{}, { visit: "visit 1", plan: "B" }, {}]);
  visit.end();
  await assert.rejects(showing, { name: "AbortError" });
  assert.deepEqual(asked.slice(3), [{ leave: "visit 1" }, { leave: "visit 2" }]);
});

async function studyProgress(run_status, total) {
  const nodes = await rendered("study", {
    "/results": { files: [] },
    "/screens/variants": {
      variants: [], sources: [], metrics: [], questions: [], seeds: [],
      run_status, progress: { total, running: false },
    },
  });
  return nodes.find(node => node.attributes?.["aria-label"] === "Study progress")?.textContent;
}

test("Study names every kind of result in its progress line", async () => {
  assert.equal(await studyProgress({ completed: 3, refused: 2, timeout: 1, failed: 1, not_answered: 2, missing: 1 }, 10),
    "9 of 10 runs finished · 2 refused · 1 timed out · 1 failed · 2 not answered · 1 missing");
});

test("Study distinguishes a timed out run from a failed run", async () => {
  assert.equal(await studyProgress({ completed: 1, timeout: 2, failed: 3, missing: 0 }, 6),
    "6 of 6 runs finished · 2 timed out · 3 failed");
});

test("Tables groups only missing rows that have the same reason", async () => {
  const nodes = await rendered("tables", {
    "/screens/table": {
      ...table("Cases"), missing_count: 3,
      missing: [
        { row: "north", message: "Delay is missing." },
        { row: "east", message: "Capacity is missing." },
        { row: "west", message: "Delay is missing." },
      ],
    },
  });
  const missing = nodes.find(node => node.attributes?.class === "tables-missing");
  assert.deepEqual(descendants(missing).filter(node => node.tag === "li").map(node => node.textContent),
    ["north, west · Delay is missing.", "east · Capacity is missing."]);
});

test("Run displays the diagnostic for its refused question", async () => {
  const nodes = await rendered("run", {
    "/screens/record": { notice: null },
    "/screens/run": {
      questions: [],
      question_notice: { name: "moving", status: "refused", messages: ["Write detection_time on 'a'."] },
    },
  }, { question: "moving" });
  const notice = nodes.find(node => node.attributes?.class === "run-status-notice");
  assert.equal(notice?.textContent, "movingQuestion refusedWrite detection_time on 'a'.");
});
