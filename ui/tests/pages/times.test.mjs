// The times of recovery, from a model that has none.
import assert from "node:assert/strict";
import test from "node:test";
import { changes } from "../../../netlab_ui/static/editing/changes.js";
import { changedLines, Draft } from "../../../netlab_ui/static/editing/draft.js";
import { modelView } from "../../../netlab_ui/static/editing/view.js";
import "./dialog.mjs";
import { askTimes, timesForm, timesOf } from "../../../netlab_ui/static/pages/model/times.js";
import { besides, changeRows } from "../../../netlab_ui/static/pages/model/besides.js";
import { check, drawing, generated } from "./netlab.mjs";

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

/** The form of times for a text, with its rows of changes, and what it writes. */
async function opened(text, change = () => {}) {
  const draft = new Draft(text), view = await (draft.stepped ? generated : check)(text);
  assert.equal(view.refused, undefined, `${view.refused}\n${text}`);
  let form, next;
  change(view);
  askTimes({ source: { text, draft }, view, forms: { card(title, body) { form = body; }, changeCard(write) { next = new Draft(text); write(next); return null; } } }, ["one"]);
  const list = () => form.children.find(one => one.attributes?.class === "times-preview").children;
  return {
    title: () => list()[0].textContent,
    rows: () => Object.fromEntries(list().filter(one => one.attributes["data-change"]).map(one => [one.attributes["data-change"], one.children.map(part => part.textContent)])),
    /** The rows of one setting, each as [its places, what changes]. */
    of: name => list().filter(one => one.attributes["data-change"] === name).map(one => [one.querySelector("small").textContent, one.children[1].textContent]),
    field: name => form.querySelectorAll("label").find(one => one.querySelector("code").textContent === name).querySelector("small").textContent,
    asked: form.querySelectorAll("code").map(one => one.textContent),
    enter(value) { const box = form.querySelector("input"); box.value = value; return box.send("input"); },
    async write() { await form.send("submit"); return next.text; },
  };
}
const heads = "Tunnel head switchover", tunnels = spf(7).replace("spf_delay: 7", "meshes: {gold: {demands: d, count: 2, routing: centralized_te}, silver: {demands: d, count: 2, routing: centralized_te, admission: none}}, spf_delay: 7");
const stating = (stated, without = [], admission = "none") => view => {
  view.times.switchover = { stated: stated.map(value => ({ value, count: 2, paths: [["rules", 0, "set", "switchover"]], files: [] })), without };
  view.domains = view.domains.map(one => ({ ...one, admission }));
};

test("the list of changes names what a simulation changes besides its times", async () => {
  const on = `${tunnels}rules: [{nodes: a, set: {switchover: true}}]\n`;
  const all = await opened(on, stating([true]));
  assert.equal(all.title(), "Changes to the draft");
  assert.deepEqual([all.rows().switchover, all.rows().admission], [[`${heads}a`, "on → off"], ["Admissionnet / gold", "not set → none"]]);
  assert.deepEqual((await opened(on, stating([true], ["b"]))).of("switchover"), [["a", "on → off"], ["b", "not set → off"]]);
  assert.equal((await opened(on.replace("true", "false"), stating([false]))).rows().switchover, undefined, "what is off already does not change");
  const both = await opened(tunnels.replace(", admission: none}}}\n", "}}}\n"), stating([], [], "controlled"));
  assert.deepEqual(both.of("admission"), [["net / gold", "not set → none"], ["net", "controlled → none"]]);
  await both.enter("x");
  assert.deepEqual(both.rows(), {}, "nothing changes while a time is missing");
  await both.enter("2");
  assert.ok(both.rows().admission);
});

test("a switchover that no node states, and an empty section of meshes, get their row", async () => {
  for (const text of [tunnels, spf(7).replace("spf_delay: 7", "meshes: {}, spf_delay: 7")]) {
    const one = await opened(text);
    assert.deepEqual(one.rows().switchover, [`${heads}**`, "not set → off"]);
    assert.match(await one.write(), /switchover: false/);
  }
});

test("the first domain that the form makes is in the list with its admission", async () => {
  const one = await opened(model("shortest_paths").replace(/domains: .*\n/, "").replace(/questions: .*\n/, ""));
  assert.deepEqual([one.rows().routing, one.rows().admission], [["Routingnet", "not set → shortest_paths"], ["Admissionnet", "not set → none"]]);
  assert.match(await one.write(), /admission: none/);
});

test("a file that cannot be read is compared as one that states nothing", () => {
  for (const disk of ["", "- 1\n", "a: *gone\n"]) {
    const rows = besides({ disk, next: "units: {time: s}\nquestions: {one: {type: placement}}\n" });
    assert.deepEqual(rows.map(({ name, after }) => [name, after]), [['["units","time"]', ["s"]], ["questions", ["added"]]], disk);
  }
});

test("every row besides the entries of a section gives its reason", () => {
  const base = "domains: {old: {nodes: a}}\nstudy: {vars: {}}\n", rows = besides({
    disk: base, draft: base.replace("nodes: a", "nodes: a, spf_delay: 2"), asked: name => name === "spf_delay",
    next: `${base.replace("nodes: a", "nodes: a, spf_delay: 2, forwarding: {admission: none}").replace("vars: {}", "vars: {}, time_outputs: {lost: [rate]}")}units: {time: s, resolution: 0.5}\nrules: [{nodes: a, set: {switchover: false}}]\n`,
  });
  assert.deepEqual(Object.fromEntries(rows.map(({ name, reason }) => [name, reason])), {
    switchover: "Tunnel heads do not switch over by themselves in a simulation.",
    admission: "Traffic that does not fit is dropped at the full link, so answers without time can change too.",
    spf_delay: "The draft has this change, and it is not saved yet.",
    time_outputs: "The pages of a failure show these readings.",
    '["units","time"]': "The times in the file have this unit.",
    '["units","resolution"]': "A simulation counts rates in steps of this size, and rounds capacity down and offered traffic up.",
  });
  const [first] = besides({ disk: "", next: "domains: {net: {nodes: a}}\n" });
  assert.equal(first.reason, "Traffic needs a domain that routes it, so the model gets its first one.");
});

test("a place whose value before is not known does not share the row of one that is", () => {
  const rule = (nodes, on) => `{nodes: ${nodes}, set: {switchover: ${on}}}`;
  const rows = besides({ disk: `rules: [${rule("a", true)}]\n`, next: `rules: [${rule("a", false)}, ${rule("[b, c]", false)}]\n` });
  assert.deepEqual(rows.map(({ before, after, where }) => [before, after, where]), [[["true"], ["false"], ["a"]], [[], ["false"], ["b", "c"]]]);
});

const twoOf = (a, b) => `questions:\n  time-a: {type: loss_over_time, demands: d, failures: one, horizon: ${a}}\n  time-b: {type: loss_over_time, demands: d, failures: one, horizon: ${b}}\n`;
const asking = (...horizons) => spf(7).replace(/questions: .*\n/, twoOf(...horizons));

test("the simulated time names the questions that get it", async () => {
  const both = await opened(asking(60, 60)), one = await opened(asking(60, 20));
  assert.equal(both.field("horizon"), "From the model · time-a, time-b");
  assert.equal(one.field("horizon"), "From the model · time-a · 1 question with another value");
  const many = await opened(asking(60, 60).replace(/$/, [..."cdef"].map(name => `  time-${name}: {type: loss_over_time, demands: d, failures: one, horizon: 60}\n`).join("")));
  assert.equal(many.field("horizon"), "From the model · time-a, time-b, time-c, + 3 more");
});

test("a field answers for its own places, and the same setting at another one has a row", async () => {
  const text = asking(60, 60), draft = new Draft(text), view = await check(text), next = text.replaceAll("horizon: 60", "horizon: 90").replace("spf_delay: 7", "spf_delay: 8");
  const rows = (form, after = next) => besides({ disk: text, next: after, ...form.changes }).map(({ name, where }) => [name, where]);
  assert.deepEqual(rows(timesForm(draft, view, null, { whole: true })), []);
  // Simulate asks about one question, so what happens to the others is not in its field.
  assert.deepEqual(rows(timesForm(draft, view)), [["horizon", ["time-a", "time-b"]]]);
  const varied = asking(60, 20), whole = timesForm(new Draft(varied), await check(varied), null, { whole: true });
  assert.deepEqual(besides({ disk: varied, next: varied.replace("horizon: 20", "horizon: 90"), ...whole.changes }).map(({ where }) => where), [["time-b"]]);
  const nodes = `${spf(7)}rules: [{nodes: a, set: {detection_time: 1}}, {nodes: b, set: {detection_time: 2}}]\n`, form = timesForm(new Draft(nodes), await check(nodes));
  assert.deepEqual(besides({ disk: nodes, next: nodes.replace("detection_time: 1", "detection_time: 4"), ...form.changes }), [], "the value in the field");
  assert.deepEqual(besides({ disk: nodes, next: nodes.replace("detection_time: 2", "detection_time: 4"), ...form.changes }).map(({ name, where }) => [name, where]), [["detection_time", ["b"]]], "the value of another node");
});

test("a value of one node is not told of the others", async () => {
  // The value of `a` comes from another file.
  const one = await opened(tunnels, view => { view.times.switchover = { stated: [{ value: true, count: 1, paths: [], files: ["part.yaml"] }], without: ["b"] }; });
  assert.deepEqual(one.of("switchover"), [["b", "not set → off"]]);
});

test("a value before that is not known says why", () => {
  const rule = (nodes, on) => `{nodes: ${nodes}, set: {switchover: ${on}}}`;
  const rows = besides({ disk: `rules: [${rule("a", true)}]\n`, next: `rules: [${rule("a", false)}, ${rule("b", false)}]\n` });
  const why = " Another rule or file can state the value before, so it is not shown.";
  assert.deepEqual(rows.map(({ reason }) => reason.endsWith(why)), [false, true]);
});

test("more than three changes of a setting stand in a row that opens, each with its own values", async () => {
  const text = values => `questions:\n${values.map((value, i) => `  time-${"abcd"[i]}: {type: loss_over_time, horizon: ${value}}\n`).join("")}`;
  const texts = { disk: text([50, 40, 30, 20]), next: text([54, 23, 32, 41]), open: new Set() }, [row, ...more] = changeRows(texts);
  const inside = row => row.children[1].children.map(one => one.children.map(part => part.textContent));
  assert.deepEqual([more.length, row.tagName, row.children[0].textContent, inside(row)], [0, "details", "Simulated time4 changes", []]);
  row.open = true;
  row.send("toggle");
  const all = [["time-a", "50 → 54"], ["time-b", "40 → 23"], ["time-c", "30 → 32"], ["time-d", "20 → 41"]];
  assert.deepEqual(inside(row), all);
  assert.deepEqual(inside(changeRows(texts)[0]), all, "the row stays open when the list is drawn again");
  // Three stand in the list as they are.
  assert.deepEqual(changeRows({ disk: text([50, 40, 30]), next: text([54, 23, 32]) }).map(one => one.children.map(part => part.textContent)), [["Simulated timetime-a", "50 → 54"], ["Simulated timetime-b", "40 → 23"], ["Simulated timetime-c", "30 → 32"]]);
});

test("places without a known value stand in the same row that opens, and each says why", () => {
  const rule = (nodes, on) => `{nodes: ${nodes}, set: {switchover: ${on}}}`, open = new Set(['["switchover",null]']);
  const [row] = changeRows({ open, disk: `rules: [${rule("a", true)}]\n`, next: `rules: [${rule("a", false)}, ${rule("[b, c, d]", false)}]\n` });
  assert.deepEqual(row.children[1].children.map(one => one.children.map(part => part.textContent)), [["a", "on → off"], ["b", "→ off"], ["c", "→ off"], ["d", "→ off"]]);
});

test("Times writes no unit that another file of the model states, and tells why the routing stands in its rule", async () => {
  const text = "recipe:\n  - add: {file: part.yaml}\n", view = await check(spf(7).replace(", admission: none", "")), next = new Draft(text);
  Object.assign(view.stated, { time: "s", resolution: "0.5" });
  view.domains = view.domains.map(one => ({ ...one, admission: null }));
  const form = timesForm(new Draft(text), view, null, { whole: true });
  form.write(next, form.values, []);
  assert.doesNotMatch(next.text, /units/);
  assert.match(next.text, /forwarding: \{routing: shortest_paths, admission: none\}/);
  const rows = besides({ disk: text, next: next.text, ...form.changes }), row = rows.find(({ name }) => name === "admission");
  assert.deepEqual([row.before, row.where, rows.some(({ name }) => name === "routing")], [["not set"], ["net"], false]);
  assert.match(row.reason, /NetLab asks for the routing beside it, which stays as it is\.$/);
});

/** Every key of a text with its value, as often as it is there, without regard to its place. */
function keys(text) {
  const found = [], walk = value => { for (const [name, one] of Object.entries(value ?? {})) if (one && typeof one === "object") walk(one); else if (!/^\d+$/.test(name)) found.push(`${name}=${one}`); };
  walk(new Draft(text).value([]));
  return found;
}

test("every setting that the form writes has a field or a row", async () => {
  const bgp = model("bgp").replace(", delay: 3", ""), bare = model("shortest_paths");
  const texts = {
    tunnels, bgp, bare, "no domain": bare.replace(/domains: .*\n/, "").replace(/questions: .*\n/, ""), "no failures": bare.replace(/failures: .*\n/, "").replace(", failures: one", ""),
    controlled: bare.replace(", admission: none", ""), group: bare.replace(/domains: \{net: (.*)\}\n/, "domains: {eu: {domains: {net: $1}}}\n"), "in a recipe": `recipe:\n  - add:\n${tunnels.replace(/^/gm, "      ").trimEnd()}\n`,
  };
  for (const [name, text] of Object.entries(texts)) {
    const one = await opened(text), rows = one.rows(), left = keys(text), after = await one.write();
    const fresh = keys(after).filter(said => { const at = left.indexOf(said); if (at >= 0) left.splice(at, 1); return at < 0; }).map(said => said.split("=")[0]);
    assert.ok(fresh.length > 4, name);
    // The question is one row with its fields in the tooltip, and the nodes of a rule are the place in a row.
    const question = rows.questions ? ["type", "demands", "failures"] : [], named = [...one.asked, ...question, ...Object.keys(rows).map(said => said.startsWith("[") ? JSON.parse(said).at(-1) : said)];
    const places = Object.values(rows).map(([label]) => label).join();
    assert.deepEqual(fresh.filter(said => !named.includes(said) && !(said === "nodes" && places.includes("**")) && said !== "nodes"), [], `${name}\n${after}`);
  }
});

const planes = ({ domain = "", failures = "one: {links: '**', any: 1}", more = "" } = {}) => `network:
  nodes: {plane: {count: 2, nodes: {a: {}, b: {}}}}
  links: {ab: {count: 2}, 'ab[$p]': {ends: ['plane[$p]/a', 'plane[$p]/b'], capacity: 10}}
domains:
  net: {count: 2}
  'net[$p]': {nodes: 'plane[$p]', forwarding: {routing: shortest_paths, admission: controlled}${domain}}
demands: {d: {count: 2}, 'd[$p]': {source: 'plane[$p]/a', destination: 'plane[$p]/b', rate: 1}}
failures: {${failures}}
questions: {g: {questions: {soon: {type: loss_over_time, demands: '**', horizon: 5}}}}
${more}`;
const mesh = ", meshes: {gold: {demands: 'd[$p]', routing: centralized_te, count: 1, admission: controlled}}";

test("domains of one family get their times in the record that the file has for them", async () => {
  const { start, facts } = await read(planes({ domain: mesh }));
  assert.deepEqual([start.follow, facts.controlled], ["5", ["net[1]", "net[2]"]]);
  const draft = await changed(planes({ domain: mesh }), { compute: 8, follow: 7, failures: undefined }), at = ["domains", "net[$p]"];
  assert.deepEqual(["spf_delay", "controller_period", "forwarding", "meshes"].map(field => draft.value([...at, field])),
    [8, 30, { routing: "shortest_paths", admission: "none" }, { gold: { demands: "d[$p]", routing: "centralized_te", count: 1, admission: "none" } }]);
  assert.deepEqual([Object.keys(draft.section("domains")), draft.value(["questions", "g", "questions", "soon", "horizon"])], [["net", "net[$p]"], 7]);
  assert.deepEqual((await drawing(draft.text)).domains.map(one => [one.address, one.spf_delay, one.admission]), [["net[1]", 8, "none"], ["net[2]", 8, "none"]]);
});

test("a member with a time of its own keeps it, and the other gets a record", async () => {
  const more = "rules: [{domains: 'net[1]', set: {spf_delay: 4}}]\n", draft = await changed(planes({ more }), { compute: 4 });
  assert.deepEqual(draft.value(["domains", "net[2]"]), { spf_delay: 4 });
  assert.equal(draft.value(["domains", "net[$p]", "spf_delay"]), null);
  assert.deepEqual((await drawing(draft.text)).domains.map(one => one.spf_delay), [4, 4]);
});

test("a routing that needs AS numbers gives them to the nodes of every member", async () => {
  const text = planes(), draft = new Draft(text);
  changes.routing(draft, { view: modelView(await drawing(text), draft), name: "net[$p]", routing: "bgp" });
  assert.equal((await drawing(draft.text)).nodes.filter(one => one.is_leaf && one.asn === null).length, 0);
});
