// Asks for the times that a question about lost traffic during convergence needs, and writes them into the model.
import { tupleKey } from "../../identity.js";
import { button, changePreview, element, form, input } from "../../frame/controls.js";
import { changes, common, domainAt, needDomain } from "../../editing/changes.js";
import { addedLines, Draft } from "../../editing/draft.js";
import { tip } from "../../frame/tips.js";
import { amount, unused } from "./parts.js";
import { text } from "./text.js";

const words = text.times, perSecond = { ns: 1e9, us: 1e6, ms: 1e3, s: 1, min: 1 / 60, h: 1 / 3600 };
// Examples to begin with, in seconds. Routers with BGP usually notice a failure sooner.
const plain = { notice: 1, compute: 10, period: 30, apply: 1, install: 1, delay: 0.01, follow: 60 }, bgp = { notice: 0.05, compute: 0.1, decide: 0.1, period: 1, apply: 0.1, install: 0.2, delay: 0.01, follow: 5 };
const places = (all, most = 3) => [...all.slice(0, most), ...all.length > most ? [text.more(all.length - most)] : []].join(", ");
const stated = { notice: "detection_time", compute: "spf_delay", decide: "decision_delay", period: "controller_period", apply: "controller_delay", install: "fib_update_time", repair: "local_repair" };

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
  const meshes = ({ name }) => Object.entries(draft.value([...domainAt(name), "meshes"]) ?? {}), controlled = routed.filter(one => meshes(one).length).map(one => one.name);
  const admissions = routed.flatMap(one => [[one.name, one.admission], ...meshes(one).map(([mesh, { admission }]) => [`${one.name} / ${mesh}`, admission])]);
  const { stated: heads = [], without: silent = [] } = view.times.switchover ?? {}, loose = [...new Set([...heads.filter(one => one.value !== false).map(one => words.has(one.value)), ...silent.length ? [text.changes.unset] : []])];
  // Links that say nothing about their delay, by their record in the file.
  const undelayed = [...new Map(view.links.filter(link => link.delay === null && link.path).map(link => [tupleKey(link.path), link.path])).values()];
  const timed = Object.values(draft.section("questions")).filter(one => one?.type === "loss_over_time"), horizon = timed.find(one => Number(one.horizon))?.horizon;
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
    unit, start, about, repair: now(stated.repair).value === true,
    setAdmission: admissions.some(([, one]) => one !== "none"),
    /** What a simulation changes besides its times: [which text, the values before, the value after, where]. */
    besides: [
      ...controlled.length && loose.length ? [["switchover", loose, words.off, []]] : [],
      ...[...Map.groupBy(admissions.filter(([, one]) => one !== "none"), ([, one]) => one ?? text.changes.unset)].map(([before, all]) => ["admission", [before], "none", all.map(([name]) => name)]),
    ],
    facts: {
      unit, undelayed, controlled, times: view.times, horizon, domains: routed.map(one => one.name), empty: !view.domains.length,
      admitted: routed.filter(one => one.admission === "none").map(one => one.name), routings: Object.fromEntries(routed.map(one => [one.name, one.routing])),
    },
  };
}

/**
 * The fields for these times. Model shows them in a card of their own, and Case in Simulate. `before` is what a person has
 * typed in the same form for another text: a field that is still here keeps it, and `dropped` names the others.
 */
export function timesForm(draft, view, before = null) {
  const { unit, start, about, repair, setAdmission, besides, facts } = timesOf(draft, view), above = ["follow", "delay"];
  const kind = name => name === "follow" ? "question" : ["compute", "decide", "period", "apply"].includes(name) ? "domain" : "node";
  const title = name => name === "delay" ? words.missing(facts.undelayed.length) : words[name];
  function control(name, node, was, value) {
    const { known, others, expression, file, fixed } = about(name), had = words.has(was);
    node.disabled = fixed;
    const source = () => {
      if (value(node) !== value({ value: was, checked: was })) return expression ? words.replaces(expression, view.rows.length) : known ? words.changed(had) : words.entered;
      if (fixed) return tip(element("span", {}, words.fixed(file)), words.fixedTip(file));
      return known ? words.stated(expression) : tip(element("span", {}, words.example), words.exampleTip);
    };
    const say = () => [source(), ...others ? [" · ", words.own(others, kind(name))] : []], note = element("small", {}, ...say());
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
    /** What else changes in the model, for the list of changes, once the times are entered. */
    get besides() {
      return this.problem ? [] : besides.map(([name, before, after, where]) => element("div", { class: "change-row", "data-change": name },
        element("span", {}, tip(element("span", {}, words[name][0]), words[name][1]), where.length ? element("small", {}, places(where)) : ""), element("span", {}, words.from(before.join(", "), after))));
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
      return name ? words.need(title(name), above.includes(name)) : null;
    },
    /** The entered values, or null while one of them is no time. */
    get values() { return this.problem ? null : { ...Object.fromEntries(Object.entries(fields).map(([name, node]) => [name, amount(node.value)])), repair: local.checked }; },
    write(target, values, failures) {
      if (facts.empty) needDomain(target);
      changes.times(target, { ...facts, ...values, domains: facts.empty ? Object.keys(target.section("domains")) : facts.domains, failures, setAdmission });
    },
  };
}

/** Opens the form. Each of `failures` gets a question, if it has none yet. */
export function askTimes(desk, failures) {
  const times = timesForm(desk.source.draft, desk.view), asked = desk.source.text;
  const preview = element("div", { class: "times-preview" }), write = (target, values) => times.write(target, values, failures);
  function showChanges() {
    const values = times.values;
    if (!values) { preview.replaceChildren(); return; }
    const next = new Draft(asked);
    write(next, values);
    preview.replaceChildren(...changePreview(words.preview, addedLines(next), times.besides));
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
