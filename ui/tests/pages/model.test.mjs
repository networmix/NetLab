// What the parts of the model page work out without a browser.
import assert from "node:assert/strict";
import test from "node:test";
import { warningLines } from "../../../netlab_ui/static/pages/model/changes.js";
import { createCheck } from "../../../netlab_ui/static/pages/model/check.js";
import { chosenFiles, filesNamed, readWith } from "../../../netlab_ui/static/pages/model/inputs.js";
import { amount, refusal, scaledAmount } from "../../../netlab_ui/static/pages/model/parts.js";
import { text } from "../../../netlab_ui/static/pages/model/text.js";
import { pathOf } from "../../../netlab_ui/static/pages/model/record.js";
import { settings, standard } from "../../../netlab_ui/static/pages/model/run.js";
import { listed, loose } from "../../../netlab_ui/static/pages/model/values.js";
import { readObject, writeObject } from "../../../netlab_ui/static/pages/model/work.js";

test("equal warning text at different written lines keeps its own links", () => {
  const source = "model.yaml";
  const warning = (variant, line) => ({ message: "Shared message", variant,
    place: { source, line, column: 8, key_path: ["network", "nodes", "A", "hardware"] } });
  const lines = warningLines([warning("Alpha", 7), warning("Beta", 9), warning("Gamma", 7)], source);
  assert.deepEqual(lines.map(({ variants, jump }) => [variants, jump.line, jump.column]),
    [[["Alpha", "Gamma"], 7, 8], [["Beta"], 9, 8]]);
  assert.ok(lines.every(one => one.location === "network.nodes.A.hardware"));
});

test("an ordinary run keeps delivery and recovery for selected time questions", () => {
  const answer = { questions: [{ name: "/time", type: "loss_over_time" }, { name: "/still", type: "placement" }] };
  assert.deepEqual(settings(answer, standard).settings, {});
  assert.deepEqual(settings(answer, { ...standard, questions: ["/still"] }).settings, {});
  assert.deepEqual(settings(answer, { ...standard, delivery: false, recovery: false }).settings,
    { time_outputs: { delivery: false, tables_at: [], fullest: true } });
  assert.deepEqual(settings({ ...answer, study: true }, standard), {});
});

test("what is selected goes into the address and back", () => {
  for (const object of [
    { kind: "node", address: "Boston/core[1]" }, { kind: "physical", address: "Boston" }, { kind: "wire", address: ["w|a", "s/b:c", "z:q"] },
    { kind: "nodes", address: ["leaf[1]"] }, { kind: "wires", address: [["a", "A", "B"]] }, { kind: "record", address: "questions/lost" },
  ]) assert.deepEqual(readObject(writeObject(object)), object);
  assert.equal(readObject("wire:a|A|B"), null);
  assert.equal(readObject('wire:["a","A",2]'), null);
  assert.equal(readObject("nothing"), null);
  assert.equal(readObject(undefined), null);
});

test("the address of a record leads to its place in the text", () => {
  assert.deepEqual(pathOf("demands/all-pairs"), ["demands", "all-pairs"]);
  assert.deepEqual(pathOf("rules/2"), ["rules", 2]);
  assert.deepEqual(pathOf("units"), ["units"]);
});

test("a number is read as people write it", () => {
  assert.deepEqual(["12800", "12,800", "1,234,567.5", "1,5", "0,125", " 7 "].map(amount), [12800, 12800, 1234567.5, 1.5, 0.125, 7]);
  assert.equal(amount("  "), undefined);
  assert.ok(Number.isNaN(amount("many")));
  assert.equal(scaledAmount("0.123456789012345", -2), 0.00123456789012345);
  assert.equal(scaledAmount("1,234.5", 6), 1234500000);
});

test("a whole number that the page would round is refused with the way to the YAML", () => {
  const bad = ["9007199254740993", "9,007,199,254,740,993", "-9007199254740993", "36893488147419103233", "0x20000000000001", "0X20000000000001", "0o400000000000000001",
    "9007199254740993.0", "9007199254740993e0", "9.007199254740993e15", "1152921504606846976"];
  for (const said of bad) {
    assert.ok(Number.isNaN(amount(said)), said);
    assert.equal(scaledAmount(said, 6), undefined, said);
    assert.equal(refusal(said, "other"), text.needYaml);
  }
  assert.equal(scaledAmount("9007199254.740993", 6), undefined);
  // YAML has no 0b, and there the text would be a name. A number field would take it as a number.
  assert.ok(Number.isNaN(amount(`0b1${"0".repeat(52)}1`)));
  for (const said of ["9007199254740993", "0x20000000000001", "0o400000000000000001", "9007199254740993.0"]) assert.equal(loose(said), undefined, said);
  for (const said of [`1, ${bad[0]}`, `[1, ${bad[0]}]`, `{a: ${bad[0]}}`, `a:\n  - ${bad[0]}`]) assert.equal(refusal(said, "other"), text.needYaml, said);
  assert.equal(listed(`1, ${bad[0]}`), null);
  // What the file would get digit for digit is taken, and a name or an ordinary mistake is none of this.
  assert.deepEqual(["0x1F", "0o17", "0b11", "1e3", "-0"].map(amount), [31, 15, 3, 1000, -0]);
  assert.deepEqual(["9007199254740991", "9007199254740992", "10000000000000000000000"].map(amount), [2 ** 53 - 1, 2 ** 53, 1e22]);
  assert.ok(Number.isNaN(amount("1e309")));
  for (const said of ["9007199254740992", "1e309", "'9007199254740993'", "many", "0.1234567890123456789", "1, 2", "$limit"]) assert.equal(refusal(said, "other"), "other", said);
  assert.equal(loose("'9007199254740993'"), "9007199254740993");
});

test("what a person types becomes a number, a list or a name", () => {
  assert.deepEqual(["10", "[a, b]", "**", "$rate", "leaf*", "all"].map(loose), [10, ["a", "b"], "**", "$rate", "leaf*", "all"]);
});

test("a text names the files of its folder, and not itself", () => {
  const files = [{ id: "1", name: "map.json", kind: "input" }, { id: "2", name: "me.yaml", kind: "model" }, { id: "3", name: "other.csv", kind: "input" }, { id: "4", name: "run", kind: "folder" }];
  assert.deepEqual(filesNamed("recipe: [{geography: {file: map.json}}] # me.yaml run", files, "2").map(one => one.id), ["1"]);
});

test("only the answer about the newest text reaches the page", async () => {
  const waiting = [], answers = [];
  let text = "a: 1";
  const check = createCheck((route, body) => new Promise(done => waiting.push({ body, done })), () => ({ text, id: null, revision: null, row: 0, files: [], chosen: chosenFiles({}) }), { onWait() {}, onAnswer: said => answers.push(said.answer) });
  const tick = () => new Promise(done => setTimeout(done, 5));
  check.start();
  await tick();
  text = "a: 2";
  check.start();
  await tick();
  assert.deepEqual(waiting.map(one => one.body.text), ["a: 1"], "one question at a time");
  waiting[0].done("old");
  await tick();
  assert.deepEqual([waiting.map(one => one.body.text), answers], [["a: 1", "a: 2"], []]);
  waiting[1].done("new");
  await tick();
  assert.deepEqual([answers, check.waiting], [["new"], false]);
  check.start();
  await tick();
  assert.equal(waiting.length, 2, "an answered text is not asked again");
});

test("the other runs of a study are built in the background, again after a stop, until the text changes", async () => {
  const asked = [], told = [];
  let text = "a: 1";
  const refuse = (message, more) => Object.assign(new Error(message), more);
  const answers = { 1: [refuse("stopped", { code: "cancelled" }), {}], 2: [refuse("bad", { issues: [{ message: "bad", places: [] }] })], 3: [new Promise(() => {})] };
  const request = async (path, { row }) => {
    if (path === "/preview/drawing") return { rows: [0, 1, 2, 3] };
    asked.push([text, row]);
    const said = text === "a: 1" ? answers[row].shift() : {};
    if (said instanceof Error) throw said;
    return said;
  };
  const check = createCheck(request, () => ({ text, id: null, revision: null, row: 0, files: [], chosen: chosenFiles({}) }), { onWait() {}, onAnswer() {}, onRow: (row, issue) => told.push([text, row, issue?.message ?? null]) });
  const tick = () => new Promise(done => setTimeout(done, 20));
  check.start();
  await tick();
  assert.deepEqual(asked, [["a: 1", 1], ["a: 1", 1], ["a: 1", 2], ["a: 1", 3]]);
  assert.deepEqual([told, check.waiting], [[["a: 1", 1, null], ["a: 1", 2, "bad"]], false]);
  text = "a: 2";
  check.start();
  await tick();
  assert.deepEqual(told.slice(2), [["a: 2", 1, null], ["a: 2", 2, null], ["a: 2", 3, null]]);
});

test("a model is read with the files that it names and those that a person chose", async () => {
  const files = ["me.yaml", "lib.yaml", "a,b.yaml"].map((name, i) => ({ id: String(i), name, kind: "model" })).concat({ id: "9", name: "map.json", kind: "input" });
  const chosen = chosenFiles({ libraries: "lib.yaml,a%2Cb.yaml" }), asked = [], request = async (path, { id }) => { asked.push(id); return { revision: `r${id}` }; };
  const read = await readWith(request, { text: "file: map.json # lib.yaml", files, id: "0", chosen });
  assert.deepEqual(read, { inputs: [{ id: "1", revision: "r1" }, { id: "9", revision: "r9" }], libraries: [{ id: "1", revision: "r1" }, { id: "2", revision: "r2" }], results: [] });
  assert.deepEqual(asked, ["1", "9", "2"], "each file is read once");
  await assert.rejects(readWith(request, { text: "", files, id: "0", chosen: chosenFiles({ results: "gone.yaml" }) }), /gone.yaml is not in the folder/);
});

test("a changed input file is noticed, and the same one is not read as a change", async () => {
  let version = "1", drawn = 0;
  const files = [{ id: "7", name: "map.json", kind: "input" }], request = async path => path === "/input" ? { revision: version } : (drawn += 1, {});
  const check = createCheck(request, () => ({ text: "file: map.json", id: "0", revision: "r", row: 0, files, chosen: chosenFiles({}) }), { onWait() {}, onAnswer() {}, onStale() {} }), tick = () => new Promise(done => setTimeout(done, 20));
  check.start();
  await tick();
  await check.look();
  await tick();
  assert.equal(drawn, 1);
  version = "2";
  await check.look();
  await tick();
  assert.equal(drawn, 2);
});
