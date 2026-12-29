// Asks for the times that a question about lost traffic over time needs, and writes them into the model.
import { tupleKey } from "../../identity.js";
import { button, changePreview, element, form, input } from "../../frame/controls.js";
import { changes, common, domainAt, needDomain, sharesTime } from "../../editing/changes.js";
import { addedLines, Draft } from "../../editing/draft.js";
import { recordsOf } from "../../editing/records.js";
import { tip } from "../../frame/tips.js";
import { changeRows, firstOf } from "./besides.js";
import { amount, refusal, unused } from "./parts.js";
import { text } from "./text.js";

const key = path => JSON.stringify(path);
const words = text.times, perSecond = { ns: 1e9, us: 1e6, ms: 1e3, s: 1, min: 1 / 60, h: 1 / 3600 };
// Examples to begin with, in seconds. Routers with BGP usually notice a failure sooner.
const plain = { notice: 1, compute: 10, period: 30, apply: 1, install: 1, delay: 0.01, follow: 60 }, bgp = { notice: 0.05, compute: 0.1, decide: 0.1, period: 1, apply: 0.1, install: 0.2, delay: 0.01, follow: 5 };
const { follow: _, ...stated } = words.fields;  // The simulated time belongs to a question, and the others to nodes and domains.

/**
 * What the form shows and what it knows about the model: { unit, start, about, facts, … }. `about(name)` tells of a value
 * whether the model has it, as { known, others, expression, file, fixed }: how many have another one, what the file writes instead of
 * the number, and the other file, or the recipe, that it can come from. A fixed value has no place in this file where it can change.
 */
export function timesOf(draft, view) {
  // A group of domains, and one without a routing of its own, takes no time to route.
  const routed = view.domains.filter(one => one.routing !== null), overBgp = routed.some(one => one.routing === "bgp"), busy = ["maintenance", "campaigns"].some(section => Object.keys(draft.section(section)).length);
  const unit = unused(view, "time") && !busy ? overBgp ? "ms" : "s" : view.units.time;
  // A value that some nodes or domains state for themselves stays. The form changes the most common one.
  const now = name => view.times[name] ? common(view.times[name]) : { others: [], paths: [], files: [] };
  const records = Object.fromEntries(view.domains.map(one => [one.name, one.records]));
  const meshes = ({ name }) => Object.values(draft.value([...domainAt(name, records, "meshes"), "meshes"]) ?? {}), controlled = routed.filter(one => meshes(one).length).map(one => one.name);
  // Links that say nothing about their delay, by their record in the file.
  const undelayed = [...new Map(view.links.filter(link => link.delay === null && link.path).map(link => [tupleKey(link.path), link.path])).values()];
  const questions = recordsOf(draft, "questions"), timed = questions.map(one => one.value).filter(one => one?.type === "loss_over_time"), horizon = timed.find(one => Number(one.horizon))?.horizon;
  const uses = name => name === "delay" ? overBgp && undelayed.length : name === "decide" ? overBgp : ["period", "apply"].includes(name) ? controlled.length : true;
  const start = Object.fromEntries(Object.entries(overBgp ? bgp : plain).filter(([name]) => uses(name))
    .map(([name, seconds]) => [name, String((name === "follow" ? horizon : stated[name] && now(stated[name]).value) ?? Number((seconds * perSecond[unit]).toPrecision(6)))]));
  // A built recipe does not tell which step a value comes from, so its files are named together.
  const parts = (draft.stepped ? draft.value(["recipe"]) : []).map(step => step?.add?.file).filter(one => typeof one === "string");
  const recipe = draft.stepped ? `the recipe${parts.length ? ` (${parts.join(", ")})` : ""}` : null;
  function about(name) {
    if (name === "follow") return { known: horizon !== undefined, others: timed.filter(one => one.horizon != null && Number(one.horizon) !== Number(horizon)).length, expression: null, file: null, fixed: false };
    const { value, paths, files, others } = now(stated[name]), own = paths.filter(path => draft.pair(path)), known = value !== undefined;
    return {
      known, others: others.reduce((sum, one) => sum + one.count, 0), file: known && (files[0] ?? recipe) || null, fixed: known && (!own.length || files.length > 0),
      expression: own.map(path => draft.value(path)).find(one => typeof one === "string" && Number.isNaN(Number(one))) ?? null,
    };
  }
  return {
    unit, start, about,
    /** The questions that get the simulated time of the form: those that have the same one or none. */
    sharing: questions.filter(({ value }) => sharesTime(value, horizon)).map(({ path }) => path.filter((_, n) => n % 2).join("/")),
    /** Whether this is a place whose value a field shows and changes. */
    shows: (name, at) => now(name).paths.some(path => key(path) === at),
    repair: now(stated.repair).value === true,
    setAdmission: routed.some(one => one.admission !== "none" || meshes(one).some(mesh => mesh.admission !== "none")),
    facts: {
      unit, undelayed, controlled, records, stated: view.stated, times: view.times, horizon, domains: routed.map(one => one.name), empty: !view.domains.length,
      admitted: routed.filter(one => one.admission === "none").map(one => one.name), routings: Object.fromEntries(routed.map(one => [one.name, one.routing])),
    },
  };
}

/**
 * The fields for these times. Model shows them in a card of their own, and Case in Simulate. `before` is what a person has
 * typed in the same form for another text: a field that is still here keeps it, and `dropped` names the others. With
 * `whole` the form is about all questions of the model and names those that get its simulated time. `unsaved`
 * tells that the draft has changes that are not saved, so that its values are not called those of the model.
 */
export function timesForm(draft, view, before = null, { whole = false, unsaved = false } = {}) {
  const { unit, start, about, repair, setAdmission, facts, sharing, shows } = timesOf(draft, view), above = ["follow", "delay"];
  const known = holds(view), kind = name => name === "follow" ? "question" : ["compute", "decide", "period", "apply"].includes(name) ? "domain" : "node";
  const title = name => name === "delay" ? words.missing(facts.undelayed.length) : words[name];
  function control(name, node, was, value) {
    const { known, others, expression, file, fixed } = about(name), had = words.has(was);
    node.disabled = fixed;
    const source = () => {
      if (value(node) !== value({ value: was, checked: was })) return expression ? words.replaces(expression, view.rows.length) : known ? words.changed(had, unsaved) : words.entered;
      if (fixed) return tip(element("span", {}, file ? words.fixed(file) : words.stated(null, unsaved)), [words.fixedTip(file), !file && unsaved ? words.draftTip : ""].filter(Boolean).join(" "));
      if (known) return tip(element("span", {}, words.stated(expression, unsaved)), unsaved ? words.draftTip : "");
      return tip(element("span", {}, words.example), words.exampleTip);
    };
    const say = () => [source(), ...whole && name === "follow" && sharing.length ? [" · ", firstOf(sharing, words.sharing)] : [], ...others ? [" · ", words.own(others, kind(name))] : []], note = element("small", {}, ...say());
    node.addEventListener("input", () => { note.replaceChildren(...say()); });
    return note;
  }
  const fields = Object.fromEntries(Object.entries(start).map(([name, value]) => [name, input({ value, inputmode: "decimal" })])), local = element("input", { type: "checkbox", checked: repair ? "" : null });
  const dropped = [], open = name => (name === "repair" || name in fields) && !about(name).fixed;
  for (const { name, label, value } of before?.changed ?? []) {
    if (!open(name)) dropped.push(name === "repair" ? `${label}: ${value ? words.on : words.off}` : `${label}: ${value} ${before.unit}`);
    else if (name === "repair") local.checked = value;
    else fields[name].value = before.unit === unit || !Number.isFinite(amount(value)) ? value : String(Number((amount(value) * perSecond[unit] / perSecond[before.unit]).toPrecision(12)));
  }
  const lines = Object.fromEntries(Object.entries(fields).map(([name, node]) => {
    const note = control(name, node, start[name], one => amount(one.value));
    return [name, element("label", { class: "time-row" }, element("span", {}, title(name), note), node, element("span", {}, unit), element("code", {}, name === "follow" ? "horizon" : stated[name] ?? name))];
  }));
  const fits = (name, value) => Number.isFinite(value) && (above.includes(name) ? value > 0 : value >= 0);
  return {
    lines, dropped, controls: [...Object.values(fields), local],
    nodes: [
      ...Object.values(lines),
      element("label", { class: "time-row" }, element("span", {}, words.repair, control("repair", local, repair, one => one.checked)), local, element("span", {}), element("code", {}, stated.repair)),
    ],
    /**
     * What the list of changes has to know. `asked` tells of a place that a field shows it: where its present value stands,
     * and where its value goes to objects that have none. `known` tells what holds where this text says nothing.
     */
    changes: {
      asked(setting, { path, at, before, after }) {
        const name = setting === stated.repair ? "repair" : Object.keys(fields).find(one => (words.fields[one] ?? one) === setting);
        if (!name) return false;
        if (name === "follow") return whole && path[0] === "questions" && sharing.includes(path.slice(0, -1).filter((_, n) => n % 2).join("/"));
        if (before !== undefined) return shows(setting, at);
        return name === "repair" ? after === String(local.checked) : Number(after) === amount(fields[name].value);
      },
      known,
    },
    /** The fields of the model that have a line here. */
    fields: Object.keys(fields).map(name => stated[name] ?? name),
    /** What the person has changed, for the same form about another text. */
    get typed() {
      const changed = Object.entries(fields).filter(([name, node]) => node.value !== start[name]).map(([name, node]) => ({ name, label: title(name), value: node.value }));
      return { unit, changed: local.checked === repair ? changed : [...changed, { name: "repair", label: words.repair, value: local.checked }] };
    },
    /** What the person has entered, as it stands. */
    get held() { return [...Object.values(fields).map(node => node.value), local.checked]; },
    /** What is wrong with the first field that has no time in it, or null. */
    get problem() {
      const name = Object.keys(fields).find(one => !fits(one, amount(fields[one].value)));
      return name ? refusal(fields[name].value, words.need(title(name), above.includes(name))) : null;
    },
    /** The entered values, or null while one of them is no time. */
    get values() { return this.problem ? null : { ...Object.fromEntries(Object.entries(fields).map(([name, node]) => [name, amount(node.value)])), repair: local.checked }; },
    write(target, values, failures) {
      if (facts.empty) needDomain(target);
      changes.times(target, { ...facts, ...values, domains: facts.empty ? Object.keys(target.section("domains")) : facts.domains, failures, setAdmission });
    },
  };
}

/**
 * What the very objects of a place have in the network where the text does not state it there: the values, null for none,
 * or undefined when that is not known.
 */
const holds = view => (name, { path, who }) => {
  if (path[0] === "units") return path[1] in view.stated ? [view.stated[path[1]] ?? null] : undefined;
  if (name === "switchover") {
    const { stated: all = [], without = [] } = view.times.switchover ?? {}, nodes = [who?.nodes ?? []].flat();
    if (!all.length) return [null];
    if (who?.nodes === "**") return [...all.map(one => String(one.value)), ...without.length ? [null] : []];
    return nodes.length && nodes.every(one => without.includes(one)) ? [null] : undefined;
  }
  if (name === "admission" && path.includes("meshes")) return [null];
  // A domain states its own values, and one of another file gets them by a rule.
  const domain = view.domains.find(one => key([...domainAt(one.name, { [one.name]: one.records }, "forwarding"), "forwarding", name]) === key(path) || who?.domains === one.name && key(path.slice(2)) === key(["forwarding", name]));
  return domain && ["routing", "admission"].includes(name) ? [domain[name] ?? null] : undefined;
};

/** Opens the form. Each of `failures` gets a question, if it has none yet. */
export function askTimes(desk, failures) {
  const times = timesForm(desk.source.draft, desk.view, null, { whole: true }), asked = desk.source.text;
  const open = new Set(), preview = element("div", { class: "times-preview" }), write = (target, values) => times.write(target, values, failures);
  function showChanges() {
    const values = times.values;
    if (!values) { preview.replaceChildren(); return; }
    const next = new Draft(asked);
    write(next, values);
    preview.replaceChildren(...changePreview(words.preview, addedLines(next), changeRows({ open, disk: asked, next: next.text, ...times.changes })));
  }
  showChanges();
  for (const control of times.controls) control.addEventListener("input", showChanges);
  const body = form("model", [...times.nodes, preview], words.go, [button(text.cancel, desk.forms.leave)], () => {
    const { values, problem } = times;
    if (problem) return problem;
    if (desk.source.text !== asked) return text.moved;
    return desk.forms.changeCard(draft => write(draft, values));
  });
  desk.forms.card(words.title, body, { times: true });
}
