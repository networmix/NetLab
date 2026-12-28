// The times of recovery, from a model that has none.
import assert from "node:assert/strict";
import test from "node:test";
import { changes } from "../../../netlab_ui/static/editing/changes.js";
import { changedLines, Draft } from "../../../netlab_ui/static/editing/draft.js";
import { modelView } from "../../../netlab_ui/static/editing/view.js";
import "./dialog.mjs";
import { askTimes, timesForm, timesOf } from "../../../netlab_ui/static/pages/model/times.js";
import { drawing } from "./netlab.mjs";

const model = routing => `network: {nodes: {a: {asn: 1}, b: {asn: 1}}, links: {ab: {ends: [a, b], capacity: 10}, ba: {ends: [b, a], capacity: 10, delay: 3}}}
domains: {net: {nodes: '**', forwarding: {routing: ${routing}, admission: none}}}
demands: {d: {source: a, destination: b, rate: 1}}
failures: {one: {links: '**', any: 1}}
questions: {lost: {type: placement, demands: d, failures: one}}
`;
const read = async text => { const draft = new Draft(text); return timesOf(draft, modelView(await drawing(text), draft)); };

test("the form asks for what the routing uses, in the unit of the model", async () => {
  const plain = await read(model("shortest_paths").replace(", delay: 3", "")), overBgp = await read(model("bgp"));
  assert.deepEqual([plain.unit, plain.start], ["s", { notice: "1", compute: "10", install: "1", follow: "60" }]);
  assert.equal(overBgp.unit, "s", "the file has a delay already, which is in seconds");
  assert.deepEqual([overBgp.start.decide, overBgp.start.delay, overBgp.facts.undelayed], ["0.1", "0.01", [["network", "links", "ab"]]]);
});

test("NetLab accepts the model with its times, and the form shows them again", async () => {
  const text = model("shortest_paths").replace(", delay: 3", ""), { start, facts, setAdmission } = await read(text), draft = new Draft(text);
  changes.times(draft, { ...facts, ...Object.fromEntries(Object.entries(start).map(([name, value]) => [name, Number(value)])), compute: 7, repair: true, failures: ["one"], setAdmission });
  const again = await read(draft.text), next = new Draft(draft.text);
  assert.deepEqual([again.unit, again.start.compute, again.repair], ["s", "7", true]);
  changes.times(next, { ...again.facts, notice: 1, compute: 8, install: 1, follow: 90, repair: true, failures: undefined, setAdmission });
  const questions = Object.values(next.section("questions"));
  assert.deepEqual([questions.length, questions[1].horizon, next.value(["domains", "net", "spf_delay"])], [2, 90, 8]);
  assert.ok(!(await drawing(next.text)).refused);
});

const changed = async (text, values) => { const { start, facts, repair, setAdmission } = await read(text), draft = new Draft(text); changes.times(draft, { ...facts, ...Object.fromEntries(Object.entries(start).map(([name, value]) => [name, Number(value)])), repair, setAdmission, ...values }); return draft; };
const spf = value => model("shortest_paths").replace(", delay: 3", "").replace("nodes: '**', forwarding", `nodes: '**', spf_delay: ${value}, forwarding`);
const study = `${spf("$wait")}vars: {wait: 3}\n`;

test("a value says where it comes from, and questions stay as they are without a simulated time", async () => {
  const { start, about } = await read(spf(7)), draft = await changed(spf(7), { compute: 8, follow: undefined });
  assert.deepEqual([start.compute, ["notice", "compute", "install", "follow"].map(name => about(name).known)], ["7", [false, true, false, false]]);
  assert.deepEqual([draft.value(["domains", "net", "spf_delay"]), Object.keys(draft.section("questions"))], [8, ["lost"]]);
});

test("a value that nobody changed is not written, and a gap beside it is filled", async () => {
  const { start, about } = await read(study);
  assert.deepEqual([start.compute, about("compute").expression], ["3", "$wait"]);
  const kept = await changed(study);
  assert.equal(kept.value(["domains", "net", "spf_delay"]), "$wait");
  assert.equal((await drawing(kept.text)).times.detection_time.stated[0].value, 1);
  assert.equal((await changed(study, { compute: 8 })).value(["domains", "net", "spf_delay"]), 8);
  const partly = `${spf(7)}rules: [{nodes: a, set: {detection_time: 4}}]\n`, filled = await changed(partly, { notice: 4 });
  assert.match(filled.text, /nodes: a, set: \{detection_time: 4\}/);
  assert.match(filled.text, /nodes: \[b\], set: \{detection_time: 4\}/);
});

test("the simulated time of the model's questions changes only by the person, and only where it was the same", async () => {
  const ask = (name, horizon) => `  ${name}: {type: loss_over_time, demands: d, failures: one, horizon: ${horizon}}\n`;
  const text = spf(7).replace(/questions: .*\n/, `questions:\n${ask("a", 20)}${ask("b", 30)}`), of = draft => ["a", "b"].map(name => draft.value(["questions", name, "horizon"]));
  assert.deepEqual((await read(text)).about("follow"), { known: true, others: 1, expression: null, file: null, fixed: false });
  assert.deepEqual([of(await changed(text)), of(await changed(text, { follow: 50 }))], [[20, 30], [50, 30]]);
});

test("a domain in a group and a domain that the file does not have get their times", async () => {
  const grouped = await changed(model("shortest_paths").replace(", delay: 3", "").replace(/domains: \{net: (.*)\}\n/, "domains: {eu: {domains: {net: $1}}}\n"));
  assert.equal(grouped.value(["domains", "eu", "domains", "net", "spf_delay"]), 10);
  assert.deepEqual((await drawing(grouped.text)).refused, undefined);
  // As after a step of a recipe that adds a file: the model has the domain, and this text does not.
  const draft = new Draft("network: {nodes: {a: {}}}\nrecipe:\n  - add: {file: part.yaml}\n"), empty = { stated: [], without: ["all"] };
  changes.times(draft, { notice: 1, compute: 10, install: 1, repair: false, domains: ["all"], routings: { all: "shortest_paths" }, setAdmission: true, times: { spf_delay: empty } });
  assert.equal(draft.value(["domains"]), null);
  assert.deepEqual(draft.value(["recipe"])[1], { add: { rules: [
    { nodes: "**", set: { detection_time: 1, fib_update_time: 1, local_repair: false } },
    { domains: "all", set: { spf_delay: 10, forwarding: { routing: "shortest_paths", admission: "none" } } },
  ] } });
});

test("the form says what a change means, and names the field that has no time", async () => {
  const form = async (text, rows = []) => { const draft = new Draft(text); return timesForm(draft, { ...modelView(await drawing(text), draft), rows }); };
  const enter = (times, name, value) => { const box = times.lines[name].querySelector("input"); box.value = value; box.send("input"); };
  const note = (times, name) => times.lines[name].querySelector("small").textContent;
  const known = await form(spf(7)), varied = await form(study, [{}, {}]);
  assert.deepEqual([note(known, "notice"), note(known, "compute"), note(varied, "compute")], ["Example", "From the model", "From the model: $wait"]);
  for (const one of [known, varied]) { enter(one, "compute", "8"); enter(one, "notice", "2"); }
  assert.deepEqual([note(known, "notice"), note(known, "compute"), note(varied, "compute")], ["Entered here", "Entered here, 7 in the model", "Replaces $wait in 2 runs"]);
  enter(varied, "compute", "3.0");
  assert.equal(note(varied, "compute"), "From the model: $wait");
  for (const [name, value, problem] of [["compute", "1e309", "SPF delay: enter a number of zero or more."], ["compute", "-1", "SPF delay: enter a number of zero or more."], ["follow", "0", "Simulated time: enter a number above zero."]]) {
    const one = await form(spf(7));
    enter(one, name, value);
    assert.deepEqual([one.values, one.problem], [null, problem]);
  }
});

test("what was typed stays in the form about another text, in its unit, and what has no place there is named", async () => {
  const form = async (text, before) => { const draft = new Draft(text); return timesForm(draft, modelView(await drawing(text), draft), before); };
  const first = await form(model("bgp"));
  assert.deepEqual([first.typed.changed, first.dropped], [[], []]);
  for (const [name, value] of [["notice", "70"], ["decide", "300"], ["compute", "x"]]) { const box = first.lines[name].querySelector("input"); box.value = value; box.send("input"); }
  const same = await form(model("bgp"), first.typed), box = name => same.lines[name].querySelector("input").value;
  assert.deepEqual([box("notice"), box("decide"), box("compute"), same.dropped, same.typed], ["70", "300", "x", [], first.typed]);
  assert.equal(same.lines.notice.querySelector("small").textContent, "Entered here");
  const other = await form(spf(7), { ...first.typed, unit: "ms" });
  assert.equal(other.typed.unit, "s");
  assert.deepEqual(["notice", "compute"].map(name => other.lines[name].querySelector("input").value), ["0.07", "x"]);
  assert.deepEqual(other.dropped, ["BGP decision process: 300 ms"]);
});

test("the times card previews the exact edits and keeps the model until Use", async () => {
  const text = model("bgp"), draft = new Draft(text), view = modelView(await drawing(text), draft);
  let written = null, form;
  const forms = { card(title, body, options) {
    assert.equal(title, "Times for the simulation");
    assert.deepEqual(options, { times: true });
    form = body;
  }, changeCard: edit => {
    const next = new Draft(text);
    edit(next);
    written = next.file;
    return null;
  } };
  askTimes({ source: { text, draft }, view, forms }, ["one"]);
  assert.match(form.querySelector("pre").textContent, /decision_delay: 0\.1/);
  const link = form.querySelector("pre").children.find(one => one.textContent.includes("ab: {ends:"));
  assert.deepEqual(link.querySelectorAll("mark").map(one => one.textContent), [", delay: 0.01"]);
  const horizon = form.querySelectorAll("input").find(node => node.value === "5");
  horizon.value = "0";
  await horizon.send("input");
  assert.equal(form.querySelector("pre"), null);
  horizon.value = "8";
  await horizon.send("input");
  const lines = form.querySelector("pre").children.map(one => one.textContent);
  assert.ok(lines.some(one => /horizon: 8/.test(one)));
  assert.equal(written, null);
  await form.send("submit");
  assert.deepEqual(lines, changedLines(text, written).filter(one => one.added).map(one => `+ ${one.number}${one.text}`));
});

test("Times marks the new value when it is a prefix of the old one", async () => {
  const text = spf(10), draft = new Draft(text), view = modelView(await drawing(text), draft);
  let form;
  askTimes({ source: { text, draft }, view, forms: { card(title, body) { form = body; } } }, ["one"]);
  const compute = form.querySelectorAll("input").find(node => node.value === "10");
  for (const [value, marked] of [["12", "2"], ["1", "1"]]) {
    compute.value = value;
    await compute.send("input");
    const line = form.querySelector("pre").children.find(one => one.textContent.includes(`spf_delay: ${value},`));
    assert.ok(line, "the preview shows the replaced SPF delay");
    assert.deepEqual(line.querySelectorAll("mark").map(one => one.textContent), [marked]);
  }
});

test("a value from another file cannot be changed here", async () => {
  const draft = new Draft(spf(7)), view = modelView(await drawing(spf(7)), draft);
  view.times.spf_delay.stated[0] = { ...view.times.spf_delay.stated[0], paths: [], files: ["part.yaml"] };
  const { lines } = timesForm(draft, view), box = lines.compute.querySelector("input");
  assert.deepEqual([box.disabled, lines.compute.querySelector("small").textContent], [true, "From part.yaml"]);
  // After a recipe NetLab does not name the file of a value.
  const text = `${spf(7)}recipe: [{add: {file: part.yaml}}, {geography: {file: metros.yaml}}]\n`.replace(", spf_delay: 7", "");
  assert.deepEqual(timesOf(new Draft(text), modelView(await drawing(spf(7)), new Draft(text))).about("compute"), { known: true, others: 0, expression: null, file: "the recipe (part.yaml)", fixed: true });
});

test("the list of changes names what a simulation changes besides its times", async () => {
  const text = spf(7).replace("spf_delay: 7", "meshes: {gold: {demands: d}, silver: {demands: d, admission: none}}, spf_delay: 7"), draft = new Draft(text), view = modelView(await drawing(spf(7)), draft);
  const rows = (switchover, admission = "none") => {
    let form;
    view.times.switchover = switchover;
    view.domains = view.domains.map(one => ({ ...one, admission }));
    askTimes({ source: { text, draft }, view, forms: { card(title, body) { form = body; } } }, ["one"]);
    const preview = form.children.find(one => one.attributes?.class === "times-preview");
    assert.equal(preview.children[0].textContent, "Changes to the model");
    const box = form.querySelector("input");
    return { said: () => preview.children.filter(one => one.dataset.change || one.attributes["data-change"]).map(one => one.children.map(part => part.textContent)), enter(value) { box.value = value; return box.send("input"); } };
  };
  const heads = value => ({ value, count: 2, paths: [], files: [] });
  const gold = ["Admissionnet / gold", "not set → none"];
  assert.deepEqual(rows({ stated: [heads(true)], without: [] }).said(), [["Tunnel head switchover", "on → off"], gold]);
  assert.deepEqual(rows({ stated: [heads(true)], without: ["b"] }).said()[0], ["Tunnel head switchover", "on, not set → off"]);
  assert.deepEqual(rows({ stated: [heads(false)], without: [] }).said(), [gold], "what is off already does not change");
  const both = rows({ stated: [heads(false)], without: [] }, "controlled");
  assert.deepEqual(both.said(), [["Admissionnet", "controlled → none"], gold]);
  await both.enter("x");
  assert.deepEqual(both.said(), [], "nothing changes while a time is missing");
  await both.enter("2");
  assert.equal(both.said().length, 2);
});
