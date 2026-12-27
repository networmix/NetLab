// The list of all parts of the model beside its drawing, in the order in which a person makes a study.
import { button, choose, element, keepFocus } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { addDemand, addDomain, addFailure, addOther, addQuestion, addRule, addStep } from "../../editing/additions.js";
import { sitesOf, stepOf, steps, stepsOf } from "../../editing/steps.js";
import { flow } from "../../editing/yaml.js";
import { text } from "./text.js";

const words = text.outline, asks = text.record.asks;
const brief = value => { const said = value == null || typeof value === "object" ? "" : String(value); return said.length > 30 ? `${said.slice(0, 29)}…` : said; };
const kinds = { links: "link", nodes: "node", physical: "element", domains: "domain" };

/** What stands beside the name of a part. */
const notes = {
  domains: one => brief(text.record.choices[one?.forwarding?.routing] ?? one?.forwarding?.routing), demands: one => brief(one?.rate),
  failures: one => { const kind = Object.keys(kinds).find(name => one?.[name] !== undefined); return Array.isArray(one?.modes) ? text.fail.mix : kind && one.any === 1 ? text.fail.any[kinds[kind]] : ""; },
  questions: one => asks[one?.type] ?? "", components: one => brief(one?.capex), vars: brief,
};

export function createOutline(host, desk) {
  let more = false;
  const read = () => desk.source.draft;
  /** Makes a part and opens it, with the focus in the field that a person fills first. */
  function add(section, change, field) {
    let name = null;
    desk.edit(draft => { name = change(draft); });
    desk.open(`${section}/${name}`, field);
  }
  const adding = {
    domains: () => add("domains", addDomain),
    demands: anchor => choose(anchor, words.demands, [[words.all, () => add("demands", draft => addDemand(draft, desk.view, true), "rate")], [words.one, () => add("demands", draft => addDemand(draft, desk.view, false), "source")]]),
    failures: anchor => {
      const { places, cables } = desk.view, kinds = ["link", "node", ...cables.length ? ["cable"] : [], ...places.length ? ["place"] : [], "mix"];
      choose(anchor, words.failures, kinds.map(kind => [text.fail.any[kind], () => add("failures", draft => addFailure(draft, desk.view, kind))]));
    },
    questions: anchor => choose(anchor, words.questions, Object.keys(asks).map(type => [asks[type], () => add("questions", draft => addQuestion(draft, desk.view, type))])),
    rules: () => add("rules", addRule),
    recipe: anchor => choose(anchor, words.recipe, steps.map(spec => [spec.label, () => add("recipe", draft => addStep(draft, desk.view, { spec, steps, files: desk.files(), sites: sitesOf(desk.view) }), spec.fields.find(one => one.common)?.name), spec.about])),
  };
  for (const section of ["components", "vars", "blueprints", "maintenance", "campaigns", "health"]) adding[section] = () => add(section, draft => addOther(draft, desk.view, section));

  function row(label, note, address) {
    const bad = desk.problems(address.split("/")).length > 0;
    return button(label, () => desk.open(address), { class: `part${bad ? " bad" : ""}`, "data-address": address, "aria-current": desk.shown === address ? "true" : null });
  }
  function part(label, note, address) {
    const node = row(label, note, address);
    node.append(note ? element("small", {}, note) : "");
    return node;
  }
  function section(name, rows) {
    const plus = adding[name] && desk.editable ? button("+", event => adding[name](event.currentTarget), { class: "plus", "aria-label": words.add(words[name]) }) : "";
    return element("section", {}, element("div", { class: "head" }, tip(element("h3", {}, words[name]), words.tips[name]), plus), ...rows);
  }
  const named = name => Object.entries(read().section(name)).map(([key, one]) => part(key, notes[name]?.(one), `${name}/${key}`));

  const count = (label, n) => element("p", { class: "count" }, label, element("small", {}, n.toLocaleString("en-US")));
  /** The sets of demands that a step made. They have no lines of their own. */
  function madeSets() {
    const own = new Set(Object.keys(read().section("demands"))), sets = new Map();
    for (const { name } of desk.view.demands) { const [set] = name.split("/"); if (!own.has(set)) sets.set(set, (sets.get(set) ?? 0) + 1); }
    return [...sets].map(([name, n]) => count(name, n));
  }

  function paint() {
    const draft = read(), { view } = desk;
    if (draft.tree.errors.length) return;  // The list stays as it was until the text can be read again.
    const counts = [["places", view.places], ["nodes", view.nodes], ["links", view.links], ["cables", view.cables]].filter(([, all]) => all.length);
    const units = draft.value(["units"]), rules = draft.rules.map((one, i) => part(Object.entries(one).filter(([key]) => key !== "set").map(([key, each]) => `${key}: ${brief(typeof each === "object" ? flow(each) : each)}`).join(", ") || String(i + 1), Object.keys(one.set ?? {}).join(", "), `rules/${i}`));
    const others = [["units", units ? [part(Object.values(units).filter(one => typeof one === "string").join(", ") || text.record.unset, "", "units")] : [part(text.record.unset, "", "units")]], ["vars", named("vars")], ["blueprints", named("blueprints")], ["rules", rules],
      ["maintenance", named("maintenance")], ["campaigns", named("campaigns")], ["health", named("health")]];
    const top = host.scrollTop;
    const made = stepsOf(draft.value(["recipe"])).map(([one, i]) => { const spec = stepOf(one); return part(spec.label, brief(text.record.choices[one[spec.name]?.[spec.note]] ?? one[spec.name]?.[spec.note]), `recipe/${i}`); });
    keepFocus(host, () => host.replaceChildren(
      made.length || more || !view.nodes.length && !view.places.length ? section("recipe", made) : "",
      section("network", counts.map(([name, all]) => count(words.counted[name], all.length))),
      ...["domains", "demands", "failures", "questions", "components"].map(name => section(name, [...named(name), ...name === "demands" ? madeSets() : []])),
      ...others.filter(([name, rows]) => more || (name === "units" ? units : rows.length)).map(([name, rows]) => section(name, rows)),
      button(more ? words.less : words.more, () => { more = !more; paint(); }, { class: "quiet" })));
    host.scrollTop = top;
  }
  return { paint };
}
