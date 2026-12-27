// The list of all parts of the model beside its drawing, in the order in which a person makes a study.
import { button, choose, element, keepFocus } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { addDemand, addDomain, addFailure, addOther, addQuestion, addRule, addStep } from "../../editing/additions.js";
import { sitesOf, stepOf, steps, stepsOf } from "../../editing/steps.js";
import { axisOf, valueIn, variableOf } from "../../editing/vary.js";
import { flow } from "../../editing/yaml.js";
import { pathOf } from "./record.js";
import { askTimes } from "./times.js";
import { text } from "./text.js";

const words = text.outline, asks = text.record.asks;
const brief = value => { const said = value == null || typeof value === "object" ? "" : String(value); return said.length > 30 ? `${said.slice(0, 29)}…` : said; };
const kinds = { links: "link", nodes: "node", physical: "element", domains: "domain" };

/** A value that varies, as its values in the runs. */
const each = (draft, value) => {
  const variable = variableOf(value), axis = variable && axisOf(draft, variable);
  return axis ? (axis.list ?? axis.options.map(one => valueIn(draft, axis, one, variable))).filter(one => typeof one !== "object").join(" / ") : value;
};

/** What stands beside the name of a part. */
const notes = {
  domains: one => brief(text.record.choices[one?.forwarding?.routing] ?? one?.forwarding?.routing), demands: (one, draft) => brief(each(draft, one?.rate)),
  failures: one => { const kind = Object.keys(kinds).find(name => one?.[name] !== undefined); return Array.isArray(one?.modes) ? text.fail.mix : kind && one.any === 1 ? text.fail.any[kinds[kind]] : ""; },
  questions: one => asks[one?.type] ?? "", components: one => brief(one?.capex), vars: brief,
};

export function createOutline(host, desk) {
  let more = false, checkingCensus = false;
  const read = () => desk.source.draft;
  /** Makes a part and opens it, with the focus in the field that a person fills first. */
  function add(section, change, field) {
    let name = null;
    desk.edit(draft => { name = change(draft); });
    desk.open(`${section}/${name}`, field);
  }
  /** A question about time needs more than itself, so its form comes first. It is about the newest failures of the file. */
  function recovery() {
    const failures = Object.keys(read().section("failures"));
    askTimes(desk, failures.slice(-1));
  }
  async function addRecipeStep(spec) {
    if (spec.name === "geography_from_census") {
      if (checkingCensus) return;
      const signal = desk.app.place;
      checkingCensus = true;
      try {
        const { census_available: available } = await desk.app.request("/project", undefined, { signal });
        if (signal?.aborted) return;
        if (!available) { desk.app.say(words.censusUnavailable); return; }
      } catch (error) {
        if (!signal?.aborted) desk.app.say(error.issues?.[0]?.message ?? error.message);
        return;
      } finally {
        checkingCensus = false;
      }
    }
    add("recipe", draft => addStep(draft, desk.view, { spec, steps, files: desk.files(), sites: sitesOf(desk.view) }), spec.fields.find(one => one.common)?.name);
  }
  const adding = {
    domains: () => add("domains", addDomain),
    demands: anchor => choose(anchor, words.demands, [[words.all, () => add("demands", draft => addDemand(draft, desk.view, true), "rate")], [words.one, () => add("demands", draft => addDemand(draft, desk.view, false), "source")]]),
    failures: anchor => {
      const { places, cables } = desk.view, kinds = ["link", "node", ...cables.length ? ["cable"] : [], ...places.length ? ["place"] : [], "mix"];
      choose(anchor, words.failures, kinds.map(kind => [text.fail.any[kind], () => add("failures", draft => addFailure(draft, desk.view, kind))]));
    },
    questions: anchor => choose(anchor, words.questions, Object.keys(asks).map(type => [asks[type], () => type === "loss_over_time" ? recovery() : add("questions", draft => addQuestion(draft, desk.view, type), type === "max_flow" ? "source" : "demands")])),
    rules: () => add("rules", addRule),
    compare: anchor => desk.compare.add(anchor),
    recipe: anchor => choose(anchor, words.recipe, steps.map(spec => [spec.label, () => addRecipeStep(spec), spec.about])),
  };
  for (const section of ["components", "vars", "blueprints", "maintenance", "campaigns", "health"]) adding[section] = () => add(section, draft => addOther(draft, desk.view, section));

  function row(label, note, address) {
    const bad = desk.problems(pathOf(address)).length > 0;
    return button(label, () => desk.open(address), { class: `part${bad ? " bad" : ""}`, "data-address": address, "aria-current": desk.shown === address ? "true" : null });
  }
  function part(label, note, address) {
    const node = row(label, note, address);
    node.append(note ? element("small", {}, note) : "");
    return node;
  }
  function section(name, rows) {
    const plus = adding[name] && desk.editable ? button("+", event => adding[name](event.currentTarget), { class: "plus", "aria-label": words.add(words[name]) }) : "";
    return element("section", { "data-section": name }, element("div", { class: "head" }, tip(element("h3", {}, words[name]), words.tips[name]), plus), ...rows);
  }
  const named = name => Object.entries(read().section(name)).map(([key, one]) => part(key, notes[name]?.(one, read()), `${name}/${key}`));

  const count = (label, n, what, more = "") => part(label, `${n.toLocaleString("en-US")}${more}`, `list/${what}`);
  /** The sets of demands that a step made. They have no lines of their own. */
  function madeSets() {
    const own = new Set(Object.keys(read().section("demands"))), sets = new Map();
    for (const { name } of desk.view.demands) { const [set] = name.split("/"); if (!own.has(set)) sets.set(set, (sets.get(set) ?? 0) + 1); }
    return [...sets].map(([name, n]) => count(name, n, `demands/${name}`, desk.view.omitted.demands ? "+" : ""));
  }

  function paint() {
    const draft = read(), { view } = desk;
    if (draft.tree.errors.length) return;  // The list stays as it was until the text can be read again.
    const { omitted } = view, some = omitted.physical ? "+" : "";  // How many of the left out are places is not known.
    const counts = [["places", view.places.length, some], ["nodes", view.nodes.length + omitted.nodes], ["links", view.links.length + omitted.wires], ["cables", view.cables.length, some]].filter(([, n]) => n);
    const units = draft.value(["units"]), rules = draft.rules.map((one, i) => part(Object.entries(one).filter(([key]) => key !== "set").map(([key, each]) => `${key}: ${brief(typeof each === "object" ? flow(each) : each)}`).join(", ") || String(i + 1), Object.keys(one.set ?? {}).join(", "), `rules/${i}`));
    const others = [["units", units ? [part(Object.values(units).filter(one => typeof one === "string").join(", ") || text.record.unset, "", "units")] : [part(text.record.unset, "", "units")]], ["vars", named("vars")], ["blueprints", named("blueprints")], ["rules", rules],
      ["maintenance", named("maintenance")], ["campaigns", named("campaigns")], ["health", named("health")]];
    const top = host.scrollTop;
    const made = stepsOf(draft.value(["recipe"])).map(([one, i]) => { const spec = stepOf(one); return part(spec.label, brief(text.record.choices[one[spec.name]?.[spec.note]] ?? each(draft, one[spec.name]?.[spec.note])), `recipe/${i}`); });
    keepFocus(host, () => host.replaceChildren(
      made.length || more || !view.nodes.length && !view.places.length ? section("recipe", made) : "",
      section("network", counts.map(([name, n, more]) => count(words.counted[name], n, name, more))),
      ...["domains", "demands", "failures", "questions"].map(name => section(name, [...named(name), ...name === "demands" ? madeSets() : []])),
      section("compare", desk.compare.axes().map(([name, note]) => part(name, note, `compare/${name}`))),
      desk.view.questions.length || desk.compare.chosen().length ? section("metrics", [part(desk.compare.chosen().join(", ") || text.record.unset, "", "metrics")]) : "",
      section("components", named("components")),
      ...others.filter(([name, rows]) => more || (name === "units" ? units : rows.length)).map(([name, rows]) => section(name, rows)),
      button(more ? words.less : words.more, () => { more = !more; paint(); }, { class: "quiet" })));
    host.scrollTop = top;
  }
  return { paint, addStep: anchor => adding.recipe(anchor) };
}
