import assert from "node:assert/strict";
import { test } from "node:test";
import { createTransport } from "../../netlab_ui/static/app.js";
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
  const selected = Promise.withResolvers();
  const sent = [];
  let drawing = false;
  t.mock.method(globalThis, "fetch", async (url, options) => {
    const { map, demand, ref } = JSON.parse(options.body);
    sent.push([ref.case_index, map, demand]);
    if (drawing) return Response.json({ error: { code: "busy", message: "Reader busy" } }, { status: 409 });
    if (map) {
      drawing = true;
      await (demand ? selected : held).promise;
      drawing = false;
    }
    const rows = ["east", "west"].map(name => ({ demand: name, from: [], to: [] }));
    return Response.json({
      ref, snapshot: "s", progress: { running: false }, title: "Test", label: `Case ${ref.case_index}`,
      statement: { text: "Loss", details: [] }, same_loss: {}, losses: { rows, total: 2, text: "Two" },
      objects: { rows: [], total: 0 }, cases: { rows: [], total: 4 }, loads: {},
      map: { text: [demand ?? "original"], sites: [], lines: [], insets: [], routes: [], breaks: [], omitted: {}, map: {} },
    });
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
  assert.equal(drawing, true);
  const demands = () => page.querySelectorAll(".case-demand");
  for (const i of [0, 1, 0, 1, 0]) {
    demands()[i].dispatchEvent(new Event("click"));
    assert.equal(demands()[i].getAttribute("aria-pressed"), "true");
    assert.equal(demands()[1 - i].getAttribute("aria-pressed"), "false");
  }
  await settle();
  assert.equal(notice.textContent, "");
  assert.deepEqual(sent, [[3, false, undefined], [3, true, undefined]]);
  held.resolve();
  await settle();
  assert.equal(demands()[0].getAttribute("aria-pressed"), "true");
  assert.equal(page.querySelector(".net-canvas").getAttribute("aria-label"), "Network");
  // An object picked from a link needs the same drawing, then its own list.
  follow(writeLink("case", { ref, snapshot: "s", demand: "east", picked: { query: "router" } }));
  selected.resolve();
  await settle();
  assert.equal(page.querySelector(".net-canvas").getAttribute("aria-label"), "Network. east");
  assert.equal(notice.textContent, "");
  assert.match(page.querySelector(".case-details").textContent, /router/);
  assert.deepEqual(sent.slice(2), [[3, false, "east"], [3, true, "east"], [3, false, undefined]]);

  // Leave with a selection waiting. Back restores the link before the map has finished.
  held = Promise.withResolvers();
  const another = writeLink("case", { ref: { ...ref, case_index: 2 } });
  follow(another);
  await settle();
  assert.equal(drawing, true);
  demands()[1].dispatchEvent(new Event("click"));
  const back = window.location.hash;
  follow(writeLink("study"));
  assert.equal(page.querySelector(".screen").textContent, "Study");
  follow(back);
  await settle();
  assert.equal(sent.length, 7);
  held.resolve();
  await settle();
  assert.equal(notice.textContent, "");
  assert.match(page.querySelector("h1").textContent, /Case 2/);
  assert.equal(demands()[1].getAttribute("aria-pressed"), "true");
  assert.equal(page.querySelector(".net-canvas").getAttribute("aria-label"), "Network. west");
  assert.deepEqual(sent.slice(5), [
    [2, false, undefined], [2, true, undefined], [2, false, "west"], [2, true, "west"],
  ]);
});
