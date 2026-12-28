// A part of a page that is drawn again as it was stays, with what a person has set in it.
import assert from "node:assert/strict";
import test from "node:test";
import { Node } from "./document.mjs";
import { element, placesOf, replaceParts } from "../../../netlab_ui/static/frame/controls.js";
import { nameSavedFiles, watchRunLabels } from "../../../netlab_ui/static/pages/results/labels.js";

const page = (name, value) => [element("p", {}, name), "", element("div", { class: "both" }, element("table", {}, value), element("p", {}, name))];
const draw = (host, parts, keep = true) => replaceParts(host, parts, { keep, holders: ".both" });

test("only the parts with another markup are replaced, also inside an element that holds parts", () => {
  const host = new Node("section");
  draw(host, page("run 1", "80.0%"), false);
  const [line, both] = host.children, [table, name] = both.children;
  // What the page or a person changes later does not make the part another one.
  table.setAttribute("aria-describedby", "tip");
  draw(host, page("run 1", "80.0%"));
  assert.deepEqual([host.children[0] === line, host.children[1] === both, both.children[0] === table, both.children[1] === name], [true, true, true, true]);
  draw(host, page("run 1 · as the model is now", "80.0%"));
  assert.deepEqual([host.children[0] === line, host.children[1] === both, both.children[0] === table, both.children[1] === name], [false, true, true, false]);
  assert.equal(host.textContent, "run 1 · as the model is now80.0%run 1 · as the model is now");
  draw(host, page("run 1 · as the model is now", "80.1%"));
  assert.equal(both.children[0] === table, false);
  draw(host, [element("p", { role: "status" }, "2 of 9 runs"), ...page("run 1 · as the model is now", "80.1%")]);
  assert.deepEqual([host.children.length, host.children[2] === both], [3, true]);
  // The listeners of a page of other data read other data, so nothing of the page before stays.
  draw(host, page("run 1 · as the model is now", "80.1%"), false);
  assert.equal(host.children[1] === both, false);
});

test("a new table stands where the one before it stood, and what was open is open", () => {
  const make = (label, open) => Object.assign(new Node("div"), { label, open, scrollLeft: 0, getAttribute: () => label, className: label });
  const host = new Node("section"), show = (...nodes) => { host.querySelectorAll = selector => nodes.filter(one => selector.includes("details") === (one.open !== undefined)); };
  const places = placesOf(host), wide = make("Comparison"), other = make("Comparison"), more = make("answers", false);
  more.dataset.fold = "more";
  show(wide, other, more);
  Object.assign(other, { scrollLeft: 60 });
  more.open = true;
  places.read();
  show();  // The table is away while its numbers are read.
  places.read();
  const next = [make("Comparison"), make("Comparison"), make("other label", false), make("Another")];
  next[2].dataset.fold = "more";
  show(...next);
  places.unfold([host]);
  places.scroll();
  assert.deepEqual(next.map(one => one.open ?? one.scrollLeft), [0, 60, true, 0]);
  places.clear();
  next[1].scrollLeft = 5;
  places.scroll();
  assert.equal(next[1].scrollLeft, 5);
});

test("names that bring nothing new draw nothing", async () => {
  const files = [{ name: "a.run.json", id: "a", kind: "run", status: "completed", changed: 1, model: "a.yaml", model_sha256: "1" }];
  const visit = { signal: { aborted: false }, request: async () => ({ differences: {} }) }, drawn = [];
  nameSavedFiles(visit, files, () => drawn.push("saved"));
  watchRunLabels(visit, files, names => drawn.push(names[0][1]));
  await new Promise(done => setTimeout(done, 20));
  assert.equal(drawn.length, 1);
  visit.modelRead(() => "1", []);
  await new Promise(done => setTimeout(done, 20));
  assert.equal(drawn.length, 2, "the run of the model as it is now says so, once");

  // The same files are asked for again: the names that stand there are drawn again only when they have changed.
  const plain = drawn[0], again = [];
  watchRunLabels(visit, files, names => again.push(names[0][1]), [["a.run.json", plain]]);
  watchRunLabels(visit, files, names => again.push(names[0][1]), [["a.run.json", "another name"]]);
  await new Promise(done => setTimeout(done, 20));
  assert.deepEqual(again, [plain]);
});
