// Asks for the times that a question about loss during recovery needs, and writes them into the model.
import { tupleKey } from "../../identity.js";
import { button, dialog, element, field, form, input } from "../../frame/controls.js";
import { changes, common, needDomain } from "../../editing/changes.js";
import { amount, unused } from "./parts.js";
import { text } from "./text.js";

const words = text.times, perSecond = { ns: 1e9, us: 1e6, ms: 1e3, s: 1, min: 1 / 60, h: 1 / 3600 };
// Examples to begin with, in seconds. Routers with BGP usually notice a failure sooner.
const plain = { notice: 1, compute: 10, period: 30, apply: 1, install: 1, delay: 0.01, follow: 60 }, bgp = { notice: 0.05, compute: 0.1, decide: 0.1, period: 1, apply: 0.1, install: 0.2, delay: 0.01, follow: 5 };
const stated = { notice: "detection_time", compute: "spf_delay", decide: "decision_delay", period: "controller_period", apply: "controller_delay", install: "fib_update_time" };

/** What the form shows and what it knows about the model: { unit, start, repair, others, facts }. */
export function timesOf(draft, view) {
  const overBgp = view.domains.some(one => one.routing === "bgp"), busy = ["maintenance", "campaigns"].some(section => Object.keys(draft.section(section)).length);
  const unit = unused(view, "time") && !busy ? overBgp ? "ms" : "s" : view.units.time;
  // A value that some nodes or domains state for themselves stays. The form changes the most common one.
  const now = name => view.times[name] ? common(view.times[name]) : { others: [] };
  const meshes = ({ name }) => Object.values(draft.value(["domains", name, "meshes"]) ?? {}), controlled = view.domains.filter(one => meshes(one).length).map(one => one.name);
  // Links that say nothing about their delay, by their record in the file.
  const undelayed = [...new Map(view.links.filter(link => link.delay === null && link.path).map(link => [tupleKey(link.path), link.path])).values()];
  const followed = Object.values(draft.section("questions")).find(one => one?.type === "loss_over_time" && Number(one.horizon));
  const uses = name => name === "delay" ? overBgp && undelayed.length : name === "decide" ? overBgp : ["period", "apply"].includes(name) ? controlled.length : true;
  const start = Object.fromEntries(Object.entries(overBgp ? bgp : plain).filter(([name]) => uses(name))
    .map(([name, seconds]) => [name, String((name === "follow" ? followed?.horizon : stated[name] && now(stated[name]).value) ?? Number((seconds * perSecond[unit]).toPrecision(6)))]));
  return {
    unit, start, repair: now("local_repair").value === true, others: name => stated[name] ? now(stated[name]).others.reduce((sum, one) => sum + one.count, 0) : 0,
    setAdmission: view.domains.some(one => one.admission !== "none" || meshes(one).some(mesh => mesh.admission !== "none")),
    facts: { unit, undelayed, domains: view.domains.map(one => one.name), controlled, times: view.times },
  };
}

/** Opens the form. Each of `failures` gets a question, if it has none yet. */
export function askTimes(desk, failures) {
  const { unit, start, repair, others, setAdmission, facts } = timesOf(desk.source.draft, desk.view), asked = desk.source.text;
  const fields = Object.fromEntries(Object.entries(start).map(([name, value]) => [name, input({ value, inputmode: "decimal" })])), local = element("input", { type: "checkbox", checked: repair ? "" : null });
  const help = name => others(name) ? words.own(others(name), ["compute", "decide", "period", "apply"].includes(name) ? "domain" : "node") : null;
  const sheet = dialog(words.title, form("model", [
    element("p", { class: "note" }, words.intro),
    ...Object.entries(fields).map(([name, node]) => field(name === "delay" ? words.missing(facts.undelayed.length) : words[name], node, help(name), element("span", {}, unit))),
    element("label", { class: "choice" }, local, words.repair), setAdmission ? element("p", { class: "warn" }, words.admission) : "",
  ], words.go, [button(text.cancel, () => sheet.close())], async () => {
    const values = Object.fromEntries(Object.entries(fields).map(([name, node]) => [name, amount(node.value)]));
    if (!Object.entries(values).every(([name, one]) => ["follow", "delay"].includes(name) ? one > 0 : one >= 0)) return words.need;
    if (desk.source.text !== asked) return text.moved;
    const said = await desk.change(draft => { needDomain(draft); changes.times(draft, { ...facts, ...values, domains: facts.domains.length ? facts.domains : Object.keys(draft.section("domains")), repair: local.checked, failures, setAdmission }); });
    if (said) return said;
    sheet.close();
    return null;
  }));
}
