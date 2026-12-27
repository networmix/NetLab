import assert from "node:assert/strict";
import { test } from "node:test";
import { createTransport } from "../../netlab_ui/static/transport.js";
import { mount } from "../../netlab_ui/static/case.js";
import { openScreens } from "../../netlab_ui/static/screens.js";
import { writeLink } from "../../netlab_ui/static/link.js";

test("a choice during the first map reaches the single reader and the screen", async t => {
  const { settle } = await import("./client_page.mjs");
  const ref = { record_revision: "record", case_index: 3 };
  const page = document.documentElement;
  const header = document.createElement("header");
  header.classList.add("workspace-header");
  const brand = document.createElement("div");
  brand.classList.add("workspace-brand");
  header.append(brand);
  document.body.append(header);
  Object.assign(window, { setTimeout, clearTimeout, history: { replaceState: (_, __, hash) => { window.location.hash = hash; } } });
  window.location = { origin: "http://127.0.0.1", hash: writeLink("case", { ref }) };

  let held = Promise.withResolvers();
  let selected = Promise.withResolvers();
  const served = [];
  const abandoned = [];
  const drawn = [];
  let lastMap;
  let reader = Promise.resolve();
  t.mock.method(globalThis, "fetch", async (url, options) => {
    const { map, demand, ref } = JSON.parse(options.body);
    const request = [ref.case_index, map, demand];
    const gone = Promise.withResolvers();
    const { signal } = options;
    const abort = () => {
      abandoned.push(request);
      gone.reject(signal.reason);
    };
    signal.addEventListener("abort", abort, { once: true });
    const response = reader.then(async () => {
      signal.throwIfAborted();
      served.push(request);
      if (map && options.body !== lastMap) {
        drawn.push(request);
        await (demand ? selected : held).promise;
        lastMap = options.body;
      }
      const rows = ["east", "west"].map(name => ({ demand: name, from: [], to: [] }));
      return Response.json({
        ref, snapshot: "s", progress: { running: false }, title: "Test", label: `Case ${ref.case_index}`,
        statement: { text: "Loss", details: [] }, same_loss: {}, losses: { rows, total: 2, text: "Two" },
        objects: { rows: [], total: 0 }, cases: { rows: [], total: 4 }, loads: {},
        map: { text: [demand ?? "original"], sites: [], lines: [], insets: [], routes: [], breaks: [], omitted: {}, map: {} },
      });
    });
    reader = response.catch(() => {});
    try {
      return await Promise.race([response, gone.promise]);
    } finally {
      signal.removeEventListener("abort", abort);
    }
  });
  function follow(hash) {
    window.location.hash = hash;
    window.dispatchEvent(new Event("hashchange"));
  }
  const study = { id: "study", mount: outlet => ({ update() { outlet.textContent = "Study"; } }) };
  openScreens(document, createTransport("test"), [{ id: "case", mount }, study]);
  await settle();
  const notice = page.querySelector(".screen-notice");
  assert.equal(notice.textContent, "");
  assert.deepEqual(served, [[3, false, undefined], [3, true, undefined]]);
  const demands = () => page.querySelectorAll(".case-demand");
  for (const i of [0, 1, 0, 1, 0]) {
    demands()[i].dispatchEvent(new Event("click"));
    assert.equal(demands()[i].getAttribute("aria-pressed"), "true");
    assert.equal(demands()[1 - i].getAttribute("aria-pressed"), "false");
  }
  await settle();
  assert.deepEqual(served, [[3, false, undefined], [3, true, undefined]]);
  assert.equal(notice.textContent, "");
  held.resolve();
  await settle();
  assert.deepEqual(served.slice(2), [[3, false, "east"], [3, true, "east"]]);
  assert.deepEqual(abandoned, [
    [3, true, undefined], [3, false, "east"], [3, false, "west"],
    [3, false, "east"], [3, false, "west"],
  ]);
  assert.equal(demands()[0].getAttribute("aria-pressed"), "true");
  // A newer object selection supersedes the pending drawing and adds its own list.
  follow(writeLink("case", { ref, snapshot: "s", demand: "east", picked: { query: "router" } }));
  selected.resolve();
  await settle();
  assert.equal(page.querySelector(".net-canvas").getAttribute("aria-label"), "Network. east");
  assert.equal(notice.textContent, "");
  assert.match(page.querySelector(".case-details").textContent, /router/);
  assert.deepEqual(served.slice(4), [[3, true, "east"], [3, false, undefined]]);
  assert.deepEqual(drawn, [[3, true, undefined], [3, true, "east"]]);

  // Leaving the screen discards work. Back starts the map named by the restored link.
  held = Promise.withResolvers();
  selected = Promise.withResolvers();
  const another = writeLink("case", { ref: { ...ref, case_index: 2 } });
  follow(another);
  await settle();
  assert.deepEqual(served.at(-1), [2, true, undefined]);
  demands()[1].dispatchEvent(new Event("click"));
  const back = window.location.hash;
  follow(writeLink("study"));
  assert.equal(page.querySelector(".screen").textContent, "Study");
  follow(back);
  held.resolve();
  await settle();
  assert.deepEqual(served.slice(6), [
    [2, false, undefined], [2, true, undefined], [2, false, "west"], [2, true, "west"],
  ]);

  window.dispatchEvent(new Event("pagehide"));
  assert.deepEqual(abandoned.at(-1), [2, true, "west"]);
  window.dispatchEvent(Object.assign(new Event("pageshow"), { persisted: true }));
  selected.resolve();
  await settle();
  assert.equal(notice.textContent, "");
  assert.match(page.querySelector("h1").textContent, /Case 2/);
  assert.equal(demands()[1].getAttribute("aria-pressed"), "true");
  assert.equal(page.querySelector(".net-canvas").getAttribute("aria-label"), "Network. west");
  assert.deepEqual(served.at(-1), [2, true, "west"]);
});

test("Case keeps the axis when a person asks for more losses or objects", async () => {
  const { settle } = await import("./client_page.mjs");
  const outlet = document.createElement("main");
  const ref = { record_revision: "record", case_index: 3, question: "placed" };
  const lost = demand => ({ demand, from: [], to: [] });
  const object = id => ({ ref: { kind: "node", id }, label: id, text: "" });
  const calls = [];
  const screen = mount(outlet, {
    crumbs() {},
    link() { return "#"; },
    change() {},
    async request(_, { page }) {
      if (page?.block === "objects") {
        return { objects: { rows: [object("first router")], next: "objects", total: 2 } };
      }
      return {
        ref, snapshot: "s", progress: { running: false }, title: "Test", label: "Case",
        statement: { text: "Loss", details: [] }, same_loss: {},
        losses: { rows: [lost("first demand")], next: "losses", total: 2, text: "Losses" },
        cases: { rows: [], total: 1 }, loads: {},
        map: { text: ["Network"], sites: [], lines: [], insets: [], routes: [], breaks: [], omitted: {}, map: {} },
      };
    },
    async more(name, request) {
      calls.push({ name, ...request });
      return request.page.block === "losses"
        ? { losses: { rows: [lost("second demand")], total: 2, text: "Losses" } }
        : { objects: { rows: [object("second router")], total: 2 } };
    },
  });
  await screen.update({ ref, axis: "design", picked: { query: "router" } }, new AbortController().signal);

  outlet.querySelector('[data-focus="more"]').dispatchEvent(new Event("click"));
  await settle();
  assert.ok(outlet.querySelector('[data-focus="demand:second demand"]'));
  outlet.querySelector('[data-focus="objects"]').dispatchEvent(new Event("click"));
  await settle();
  assert.ok(outlet.querySelector('[data-focus="object:node:second router"]'));
  assert.deepEqual(calls.map(({ name, snapshot, ref: record, axis, page }) =>
    [name, snapshot, record, axis, page.block, page.cursor]),
  [["case", "s", ref, "design", "losses", "losses"], ["case", "s", ref, "design", "objects", "objects"]]);
});

// A study of one record opens its case by itself, with a snapshot. A link to that case may name none, or another one.
test("the same case at another snapshot or axis keeps its map and links to the current records", async () => {
  await import("./client_page.mjs");
  const outlet = document.createElement("main");
  const ref = { record_revision: "record", case_index: 3, question: "placed" };
  const asked = [], links = [];
  let current = "s", running = false;
  const screen = mount(outlet, {
    crumbs() {},
    link(name, state) {
      if (state.table === "link_loads") links.push([state.snapshot, state.selection.axis]);
      return "#";
    },
    change() {},
    async request(_, { map, axis }) {
      asked.push(map);
      const table_query = { snapshot: current, table: "cases", selection: { question: "placed", axis }, filters: [] };
      return {
        ref, snapshot: current, progress: { running }, title: "Test", label: "Case",
        statement: { text: "Loss", details: [] }, same_loss: {}, losses: { rows: [], next: null, total: 0, text: "None" },
        cases: { rows: [], total: 1, table_query },
        // Only the answer with the map has the loads.
        ...map ? { loads: { source: "recorded", table_query: { ...table_query, table: "link_loads" } },
          map: { text: ["Network", "1 link"], sites: [], lines: [], insets: [], routes: [], breaks: [], omitted: {}, map: {} } } : {},
      };
    },
  });
  const show = async state => {
    await screen.update({ ref, ...state }, new AbortController().signal);
    assert.match(outlet.querySelector(".case-legend").textContent, /1 link.*Link loads/);
    return links.at(-1);
  };
  assert.deepEqual(await show({ snapshot: "s", axis: "design" }), ["s", "design"]);
  assert.deepEqual(await show({ axis: "design" }), ["s", "design"]);
  assert.deepEqual(await show({ snapshot: "s", axis: "seed" }), ["s", "seed"]);
  // Other rows of the study were added meanwhile, and then the last one.
  [current, running] = ["t", true];
  assert.deepEqual(await show({ snapshot: "t", axis: "seed" }), ["t", "seed"]);
  [current, running] = ["u", false];
  assert.deepEqual(await show({ snapshot: "t", axis: "seed" }), ["u", "seed"]);
  assert.deepEqual(asked.filter(Boolean), [true]);
});
