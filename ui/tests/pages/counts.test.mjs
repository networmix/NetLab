// While a study is computed, every number of its page says over how many runs it stands. The answers are real ones.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { Node as Element } from "./document.mjs";
import { lackingTip } from "../../../netlab_ui/static/metrics/reading.js";
import { createVisit } from "../../../netlab_ui/static/frame/visit.js";
import { pairedReadings, quantityName, readingTable } from "../../../netlab_ui/static/pages/study/compare.js";
import { often } from "../../../netlab_ui/static/pages/study/loss.js";
import { mount, parts } from "../../../netlab_ui/static/pages/study/page.js";

const script = fileURLToPath(new URL("study_view.py", import.meta.url));
const answers = JSON.parse(execFileSync(process.env.NETLAB_PYTHON ?? "python3", [script], { encoding: "utf8", maxBuffer: 2 ** 26 }));

class Node extends Element {
  parent = null;
  append(...nodes) { for (const one of nodes) { if (one instanceof Node) one.parent = this; this.children.push(one); } }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  contains() { return false; }
  get list() { return (this.attributes.class ?? "").split(" "); }
  find(wanted) { return this.children.flatMap(one => one instanceof Node ? [...wanted(one) ? [one] : [], ...one.find(wanted)] : []); }
  up(wanted) { return !this.parent || wanted(this.parent) ? this.parent : this.parent.up(wanted); }
}
globalThis.document = { createElement: tag => new Node(tag), createElementNS: (_, tag) => new Node(tag) };
globalThis.getComputedStyle = () => ({ paddingLeft: "0", paddingRight: "0" });

const tag = (...names) => one => names.includes(one.tag);
const count = / 1 of 2 (runs|pairs)/;

/** The page with one tab, as a person has it before the study has a plan or after it. */
async function drawn(answer, tab, clientWidth) {
  const host = Object.assign(new Node("section"), { clientWidth }), state = { record: "study.plan.json", versus: "other.plan.json", tab, metrics: "all" };
  const files = ["study.plan.json", "other.plan.json"].map((name, id) => ({ name, id: String(id), kind: "plan" }));
  // The page would ask again until the study is ready.
  const variants = { ...answer.variants, progress: { ...answer.variants.progress, running: false } };
  const replies = { "/results": { files }, "/screens/variants": variants, "/screens/study": answer.cases };
  const request = async (path, body) => {
    if (path === "/screens/network-interest") return body.leave ? {} : { visit: "compare" };
    if (path === "/screens/table") return answer.tables[body.table];
    return replies[path] ?? assert.fail(path);
  };
  const app = { state, request, href: page => `#/${page}`, move() {}, say(said) { assert.fail(said); } };
  const visit = createVisit(request);
  visit.record = { ...files[0], revision: "checked" };
  await mount(host, app).show(state, visit);
  return host;
}

/** What says for how much a cell stands: the cell, the names of its row and its column, and the count of its section. */
function saidFor(cell) {
  const row = cell.up(tag("tr")), table = cell.up(tag("table")), section = cell.up(tag("section"));
  const whole = section?.children.find(one => one.list?.includes("few")), name = row?.children.find(one => one.tag === "th");
  const column = table?.children.find(one => one.tag === "thead")?.children[0].children[row.children.indexOf(cell)];
  return [cell, name, column, whole].map(one => one?.textContent ?? "");
}

/** The cells that belong to one run, which they name. */
function ofOneRun(cell) {
  const table = cell.up(tag("table")), name = table?.attributes["aria-label"];
  if (name === "Boundary" || name === "Boundary of the selected run") return true;
  return (name === "Cost" || name === "Power") && cell.up(tag("tbody"))?.tag === "tbody";
}

const tabs = parts(answers.whole.variants).map(one => one.id);

test("the study has something for every tab, also while it is computed", () => {
  assert.deepEqual(tabs, ["overview", "cases", "demands", "equipment", "growth", "distribution", "loss"]);
  assert.deepEqual(parts(answers.part.variants).map(one => one.id), tabs);
});

for (const tab of tabs) for (const width of [1280, 390]) {
  test(`${tab} at ${width}: every number says that one of two runs is ready`, async () => {
    const host = await drawn(answers.part, tab, width);
    const numbers = host.find(one => tag("td", "dd")(one) || one.list.includes("metric-value")).filter(one => /\d/.test(one.textContent) && !ofOneRun(one));
    assert.ok(numbers.length);
    assert.deepEqual(numbers.filter(one => !saidFor(one).some(said => count.test(said))).map(one => saidFor(one)), []);
    // The other run is ready in part too, and has its own count. So has each curve.
    for (const one of host.find(each => each.list.includes("beside"))) if (/\d/.test(one.textContent)) assert.match(one.textContent, count);
    for (const chart of host.find(tag("svg")).filter(one => one.list.includes("curves"))) {
      const names = chart.up(tag("section")).find(one => one.list.includes("keys")).flatMap(one => one.children);
      assert.ok(names.length);
      for (const name of names) assert.match(name.textContent, count);
    }
  });
}

test("a study whose runs are all ready has no such note", async () => {
  for (const tab of tabs) assert.doesNotMatch((await drawn(answers.whole, tab, 1280)).textContent, /\d of 2 (runs|pairs)/);
});

test("each quantity that NetLab answers with has a name, and convergence says what it needs", () => {
  const needs = "Routing changes are not recorded: set recovery: true under study.time_outputs";
  const answer = readings => [{ label: "a", rows: [{ row: "one", readings }] }];
  for (const one of answers.quantities) for (const key of Object.keys(one.values)) assert.ok(quantityName(key));
  assert.throws(() => quantityName("speed"), /No name for the quantity speed/);
  const { same, missing } = answers.timed;
  const words = nodes => nodes.map(one => one.textContent).join("");
  assert.match(words(readingTable(same.other.descriptions)), /Convergence time1 .*Stable from/);
  const theirReadings = readingTable(missing.other.descriptions);
  assert.match(words(theirReadings), /Convergence timeNot recordedStable from/);
  const reason = theirReadings.flatMap(one => one.find(tag("span"))).find(one => one.textContent === "Not recorded");
  assert.equal(reason.dataset.tip, "");
  const gap = missing.other.descriptions[0].rows[0].readings[0].convergence_gap;
  assert.equal(lackingTip({ gap })[0], `${needs}.`);
  assert.match(words([pairedReadings(same.other.paired, "First", "Second")]), /Convergence time.*Stable from/);
  const pair = words([pairedReadings(missing.other.paired, "First", "Second")]);
  assert.match(pair, /Stable from/);
  assert.doesNotMatch(pair, /undefined|Convergence time/);
  assert.ok(JSON.stringify(missing.other.notes ?? missing.other).includes(needs));
  assert.match(words(readingTable(answer(answers.quantities))), /Maximum flow/);
});

test("draw losses show why volume is unavailable and still show zero losing draws", () => {
  const answer = answers.no_offered;
  const { losing, volume } = answer.draw_losses.rows[0].classes[0].cells;
  assert.deepEqual(volume, { value: null, text: "none", note: "nothing offered" });
  assert.equal(losing.value.count, 0);
  const shown = often(answer).find(tag("tbody"))[0].find(tag("td"));
  assert.deepEqual(shown.map(one => one.textContent), ["0%", "none", "0%"]);
  assert.equal(shown[1].find(tag("span"))[0].dataset.tip, "");
});


test("the comparison explains the chosen readings in a heading tooltip", async () => {
  const host = await drawn({ variants: answers.timed.same }, "overview", 1280);
  assert.doesNotMatch(host.textContent, /NetLab chose these readings/);
  const variants = host.find(one => one.list.includes("other-study"))[0].find(one => one.list.includes("answer-variant"));
  assert.ok(variants.length);
  for (const variant of variants) assert.equal(variant.find(tag("h3"))[0].find(tag("span"))[0].dataset.tip, "");
});
