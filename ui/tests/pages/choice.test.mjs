// The panel of a failure: what limits the choice, the numbers beside it, and what a click changes.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { readFields } from "../../../netlab_ui/static/editing/schema.js";
import { modelView } from "../../../netlab_ui/static/editing/view.js";
import { Node } from "./document.mjs";
import { drawing, languageFields, studied } from "./netlab.mjs";
const { createCompare } = await import("../../../netlab_ui/static/pages/model/compare.js");
const { createRecord } = await import("../../../netlab_ui/static/pages/model/record.js");

const schema = readFields(await languageFields());

/** A page with a text. For a study, `run` is the text of the variant on the page. */
async function page(text, run = text) {
  const draft = new Draft(text), answer = await drawing(run), study = run === text ? {} : { rows: (await studied(text)).rows.map(coordinates => ({ coordinates })) };
  assert.equal(answer.refused, undefined);
  const desk = { source: { draft }, view: modelView({ ...answer, ...study }, draft), schema, checked: true, editable: true, problems: () => [], repaint() {}, waitWith() {}, edit(change) { change(draft); desk.checked = false; } };
  desk.compare = createCompare(desk);
  const record = createRecord(desk), all = (node, test) => node instanceof Node ? [...test(node) ? [node] : [], ...node.children.flatMap(one => all(one, test))] : [];
  return {
    desk, panel(address) { const body = new Node("div"); body.append(...record.panel(address)); return body; }, value: name => draft.value(["failures", name]),
    async check() { desk.view = modelView({ ...await drawing(draft.text), ...study }, draft); desk.checked = true; },
    /** What the panel of a failure shows now, and what a person can do there. */
    open(name, kind) {
      const body = new Node("div"), draw = () => body.replaceChildren(...record.panel(`failures/${name}`));
      draw();
      if (kind !== undefined) {
        const row = all(body, one => one.attributes.class === "mode-name")[kind];
        row.closest = () => ({ querySelectorAll: () => [] });
        if (row.attributes["aria-expanded"] === "false") { row.listeners.click(); draw(); }
      }
      const find = test => all(body, test), control = one => ["input", "select", "textarea"].includes(one.tag), labelled = said => find(one => one.attributes["aria-label"] === said).flatMap(one => all(one, control)), chips = () => find(one => one.attributes.class === "chip");
      return {
        chips: () => chips().map(one => [one.children[0], one.children[1]?.textContent ?? null, one.attributes["aria-pressed"] === "true"]),
        rows: () => find(one => one.attributes.class === "mode-name").map(one => [one.textContent, one.attributes["aria-expanded"] === "true"]),
        notes: () => find(one => one.attributes.class === "note").map(one => one.textContent), counts: () => find(one => one.attributes.class === "found-count").map(one => one.textContent),
        fields: said => labelled(said), chosen: (said, i = 0) => all(labelled(said)[i], one => one.tag === "option" && one.attributes.selected === "").map(one => one.textContent)[0],
        offers: (said, i = 0) => all(labelled(said)[i], one => one.tag === "option").map(one => one.textContent),
        click(said) { chips().find(one => one.children[0] === said).listeners.click(); },
        pick(said, label) { const node = labelled(said)[0]; node.value = all(node, one => one.tag === "option").find(one => one.textContent === label).attributes.value; node.listeners.change(); },
        type(said, next) { const node = labelled(said)[0]; node.value = next; node.listeners.change(); },
      };
    },
  };
}

const places = `physical:
  W: {attrs: {kind: metro}}
  E: {attrs: {kind: metro, volts: 12}}
  way: {ends: [W, E], length: 900, attrs.kind: fibre}
network: {nodes: {a: {location: W}}}
vars: {type: metro}
failures:
  any: {physical: "**", any: 1}
  metros: {physical: "**", any: 1, match: {attrs.kind: metro}}
  same: {physical: "**", any: 1, match: {attrs.kind: metro}}
  numeric: {physical: "**", match: {attrs.volts: 12}, any: 1}
  varying: {physical: "**", match: {attrs.kind: $type}, any: 1}
`;

test("only the click after a choice of the attribute replaces its value, and only there", async () => {
  const { open, value, check } = await page(places);
  assert.deepEqual(open("metros").chips(), [["metro", "2", true], ["fibre", "1", false]]);
  open("any").pick("Which of them", "By kind");
  assert.deepEqual(value("any").match, { "attrs.kind": "metro" });
  await check();
  open("metros").click("fibre");
  assert.deepEqual(value("metros").match, { "attrs.kind": ["metro", "fibre"] }, "a choice in another failure changes nothing here");
  open("any").pick("Which of them", "Any");
  open("any").pick("Which of them", "By kind");
  open("any").click("fibre");
  assert.deepEqual(value("any").match, { "attrs.kind": "fibre" });
  open("any").click("metro");
  assert.deepEqual(value("any").match, { "attrs.kind": ["metro", "fibre"] });
});

test("the source of the map is no choice of what fails", async () => {
  const { open } = await page(places.replace("volts: 12", "volts: 12, data_source: Example Survey"));
  assert.deepEqual(open("any").offers("Which of them"), ["Any", "By kind", "Names", "Condition"]);
});

test("another change of the file ends the first click", async () => {
  const { open, value, desk } = await page(places);
  open("any").pick("Which of them", "By kind");
  desk.edit(draft => draft.put(["failures", "any", "any"], 2));
  open("any").click("fibre");
  assert.deepEqual(value("any").match, { "attrs.kind": ["metro", "fibre"] });
});

test("a condition stays as text only in the failure where it was chosen", async () => {
  const { open } = await page(places);
  open("metros").pick("Which of them", "Condition");
  assert.equal(open("metros").chosen("Which of them"), "Condition");
  assert.equal(open("same").chosen("Which of them"), "By kind", "another failure with the same condition");
});

test("a variable, a number and an attribute with many values stay a condition without a number of their own", async () => {
  const many = Array.from({ length: 41 }, (_, i) => `  n${i}: {attrs.kind: k${i}}\n`).join("");
  const { open } = await page(`${places.replace("physical:\n", `physical:\n${many}`)}  many: {physical: "**", match: {attrs.kind: k7}, any: 1}\n`);
  for (const [name, count] of [["numeric", "1 cable or place"], ["varying", "2 cables and places"], ["many", "1 cable or place"]]) {
    const card = open(name);
    assert.equal(card.chosen("Which of them"), "Condition", name);
    assert.deepEqual([card.chips(), card.counts()], [[], [count]], name);
  }
  const { open: few } = await page(places);
  assert.deepEqual([few("varying").chips(), few("varying").counts()], [[], ["2 cables and places"]]);
});

const area = `network:
  nodes:
    n0: {attrs.rack: red, attrs.zone: west}
    n1: {attrs.rack: blue, attrs.zone: east}
    n2: {attrs.rack: red, attrs.zone: west, attrs.new: true}
    n3: {attrs.rack: red, attrs.zone: west, attrs.new: "true"}
failures:
  one: {nodes: [n0, n1], match: {attrs.rack: red}, any: 1}
  named: {nodes: [n0, n1], any: 1}
  flag: {nodes: "**", match: {attrs.new: true}, any: 1}
  top: {nodes: "*", match: {attrs.rack: red}, any: 1}
`;

test("names and a condition stand together, and a change of one keeps the other", async () => {
  const { open, value, check } = await page(area), card = open("one");
  assert.equal(card.fields("Names")[0].attributes.value, "n0, n1");
  assert.deepEqual([card.chosen("Which of them"), card.chips(), card.counts()], ["By rack", [["red", null, true], ["blue", null, false]], ["1 node"]]);
  card.pick("Which of them", "By zone");
  assert.deepEqual(value("one"), { nodes: ["n0", "n1"], match: { "attrs.rack": "red" }, any: 1 }, "nothing changes before a value is chosen");
  assert.deepEqual([open("one").chosen("Which of them"), open("one").chips(), open("one").counts()], ["By zone", [["west", null, false], ["east", null, false]], ["1 node"]]);
  assert.deepEqual(open("one").notes(), ["Choose a value to replace {attrs.rack: red}."]);
  open("one").pick("Which of them", "By rack");
  assert.deepEqual([open("one").chips(), open("one").notes()], [[["red", null, true], ["blue", null, false]], []], "the condition of the file is still there");
  open("one").pick("Which of them", "By zone");
  open("one").click("west");
  assert.deepEqual(value("one"), { nodes: ["n0", "n1"], match: { "attrs.zone": "west" }, any: 1 });
  assert.deepEqual(open("one").notes(), []);
  await check();
  assert.deepEqual(open("one").counts(), ["1 node"]);
  open("one").type("Names", "n0, n2");
  assert.deepEqual(value("one"), { nodes: ["n0", "n2"], match: { "attrs.zone": "west" }, any: 1 });
  open("one").pick("Which of them", "Condition");
  assert.deepEqual(value("one").nodes, ["n0", "n2"]);
  assert.equal(open("one").fields("Names").length, 1);
  open("one").pick("Which of them", "Names");
  assert.deepEqual(value("one"), { nodes: ["n0", "n2"], any: 1 });
  open("named").pick("Which of them", "By rack");
  assert.deepEqual([value("named"), open("named").notes()], [{ nodes: ["n0", "n1"], any: 1 }, ["Choose a value to add a condition."]]);
  assert.equal(open("flag").chosen("Which of them"), "By new", "another record");
  assert.equal(open("named").chosen("Which of them"), "Names", "a list that was only opened ends with the panel");
  open("named").pick("Which of them", "By rack");
  open("named").pick("Which of them", "Names");
  assert.deepEqual([value("named"), open("named").chosen("Which of them"), open("named").notes()], [{ nodes: ["n0", "n1"], any: 1 }, "Names", []]);
  open("named").pick("Which of them", "By rack");
  open("named").click("blue");
  assert.deepEqual(value("named"), { nodes: ["n0", "n1"], any: 1, match: { "attrs.rack": "blue" } });
  open("named").click("red");
  assert.deepEqual(value("named").match, { "attrs.rack": ["red", "blue"] }, "the value was chosen by a click, so the next one adds");
  open("named").pick("Which of them", "Any");
  assert.deepEqual(value("named"), { nodes: "**", any: 1 });
});

test("a value has its number only for all elements of the checked text", async () => {
  const { open, desk } = await page(area);
  assert.deepEqual(open("top").chips(), [["red", null, true], ["blue", null, false]]);
  assert.deepEqual(open("flag").chips(), [["true", "1", true], ["'true'", "1", false]], "a flag and a text are two values");
  desk.checked = false;
  assert.deepEqual([open("flag").chips(), open("flag").counts()], [[["true", null, true], ["'true'", null, false]], []]);
});

const single = "{role: core, lost: [], who: a}", clos = '{role: leaf, lost: [{nodes: "**", match: {attrs.role: leaf}, any: 1}], who: "**"}';
const compared = `study: {vars: {design: {single: ${single}, clos: ${clos}}}}\n`, tiny = vars => `vars: ${vars}
network:
  nodes: {a: {attrs.role: $role}, b: {attrs.role: core}}
  links: {ab: {ends: [a, b], capacity: 10}}
demands: {all: {source: $who, destination: b, rate: 1, mode: pairwise}}
failures:
  mix: {modes: [{weight: 1, failures: [{links: "**", any: 1}]}, {weight: 1, failures: $lost}]}
`;

test("a variant that is not on the page shows no numbers and no values of the one that is", async () => {
  const text = `${compared}${tiny(single)}`, before = await page(text, tiny(single));
  assert.deepEqual([before.open("mix", 0).chips(), before.open("mix", 0).counts()], [[], ["1 link"]]);
  const card = before.open("mix", 1);
  assert.deepEqual([card.chips(), card.counts()], [[], []]);
  assert.deepEqual([card.chosen("Which of them"), card.offers("Which of them")], ["Condition", ["Any", "Names", "Condition"]]);
  const after = await page(text, tiny(clos)), { rows } = after.desk.view;
  after.desk.view.row = rows.findIndex(one => one.coordinates.design === "clos");
  assert.deepEqual([after.open("mix", 1).chips(), after.open("mix", 1).counts()], [[["leaf", "1", true], ["core", "1", false]], ["1 node"]]);
});

test("a mix is a table of shares in which one row is open", async () => {
  const text = `${compared}${tiny(single)}`, { open } = await page(text, tiny(single)), closed = open("mix");
  assert.deepEqual(closed.rows(), [["1 × links", false], ["Nothing fails / 1 × nodes: leaf", false]], "a kind that differs says what each variant takes");
  assert.deepEqual([closed.fields("Share: 1 × links").length, closed.fields("Which of them").length], [1, 0]);
  assert.deepEqual(open("mix", 0).rows().map(([, on]) => on), [true, false]);
  assert.deepEqual(open("mix", 1).rows().map(([, on]) => on), [false, true], "the row that was open closes");
  assert.deepEqual(open("mix").rows().map(([, on]) => on), [false, true], "and an edit elsewhere leaves it open");
});

test("the number of a selection that differs between runs stands with the variant on the page", async () => {
  const { panel } = await page(`${compared}${tiny(single)}`, tiny(single)), said = panel("demands/all").textContent;
  assert.match(said, /single1 node/);
  assert.equal(said.match(/1 node/g).length, 2, "one for the source and one for the destination");
});
