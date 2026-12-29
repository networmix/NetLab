// The list of all parts of the model beside its drawing, in the order in which a person makes a study.
import { button, choose, element, keepFocus } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { addDemand, addDomain, addFailure, addOther, addQuestion, addRule, addStep, newestFailures } from "../../editing/additions.js";
import { familyOf, steps as namesOf } from "../../editing/records.js";
import { sitesOf, stepOf, steps, stepsOf } from "../../editing/steps.js";
import { axisOf, variableOf } from "../../editing/vary.js";
import { nameIn } from "./failures.js";
import { pathOf } from "./record.js";
import { askTimes } from "./times.js";
import { text } from "./text.js";

const words = text.outline, asks = text.record.asks;
const brief = value => typeof value === "number" ? value.toLocaleString("en-US", { maximumFractionDigits: 12 }) : value == null || typeof value === "object" ? "" : String(value);

/** A value in the words of its control. One that varies has the values of a list, or the number of its variants. */
function told(draft, value) {
  const variable = variableOf(value), axis = variable && axisOf(draft, variable);
  if (axis) return axis.list ? axis.list.map(brief).join(", ") : text.vary.variants(axis.options.length);
  const now = variable ? draft.value(["vars", variable]) ?? value : value;
  return text.record.choices[now] ?? brief(now);
}

/** What a rule takes, in words. */
const ruleName = ({ set, match, ...all }) => {
  const listed = one => [one].flat().map(each => each !== null && typeof each === "object" ? text.fail.condition.toLowerCase() : String(each)).join(", ");
  const where = match && !Array.isArray(match) && typeof match === "object" ? Object.entries(match).map(([key, one]) => `${key.replace(/^attrs\./, "")}: ${listed(one)}`) : match === undefined ? [] : [text.fail.condition.toLowerCase()];
  return [...Object.entries(all).map(([key, one]) => `${key}: ${listed(one)}`), ...where].join(", ");
};

/** What stands beside the name of a part. */
const notes = {
  domains: (one, draft) => [one?.forwarding?.routing, one?.forwarding?.admission].filter(Boolean).map(each => each === "none" ? words.noAdmission : told(draft, each)).join(", "), demands: (one, draft) => told(draft, one?.rate),
  failures: (one, draft) => nameIn(draft, one), questions: (one, draft) => asks[one?.type] ?? told(draft, one?.type), components: (one, draft) => told(draft, one?.capex), vars: brief,
};

export function createOutline(host, desk) {
  let more = false, checkingCensus = false;
  const read = () => desk.source.draft;
  /** Makes a part and opens it, with the focus in the field that a person fills first. */
  function add(section, change, field) {
    let name = null;
    desk.edit(draft => { name = change(draft); }, { after: () => desk.open(`${section}/${name}`, field) });
  }
  /** A question about time needs more than itself, so its form comes first. It is about the newest failures of the file. */
  function recovery() {
    const { name } = newestFailures(read());
    askTimes(desk, name ? [name] : []);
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
    recipe: anchor => choose(anchor, words.recipe, steps.map(spec => [spec.label, () => addRecipeStep(spec), node => tip(node, spec.about)])),
  };
  for (const section of ["components", "vars", "blueprints", "maintenance", "campaigns", "health"]) adding[section] = () => add(section, draft => addOther(draft, desk.view, section));

  function part(label, note, address, { step = null, about = note } = {}) {
    const bad = desk.problems(pathOf(address)).length > 0;
    const node = button("", () => desk.open(address), { class: `part${bad ? " bad" : ""}`, "data-address": address, "aria-current": desk.shown === address ? "true" : null });
    node.append(step === null ? "" : element("span", { class: "number" }, step), element("span", { class: "name", title: label }, label), note ? element("small", { title: about }, note) : "");
    return node;
  }
  function section(name, rows, note = "") {
    const plus = adding[name] && desk.editable ? button("+", event => adding[name](event.currentTarget), { class: "plus", "aria-label": words.add(words[name]) }) : "";
    return element("section", { "data-section": name }, element("div", { class: "head" }, tip(element("h3", {}, words[name]), words.tips[name]), note ? element("small", {}, note) : "", plus), ...rows);
  }
  const named = name => Object.entries(read().section(name)).map(([key, one]) => part(key, notes[name]?.(one, read()), `${name}/${key}`));

  const count = (label, n, what, more = "", about) => part(label, `${n.toLocaleString("en-US")}${more}`, `list/${what}`, { about });
  /** The kinds of the elements with their numbers. A place can be a point of a road, and a cable a port of a router. */
  const byKind = all => [...Map.groupBy(all.filter(one => one.kind), one => one.kind)].map(([kind, { length }]) => `${kind} ${brief(length)}`).join(", ") || undefined;
  /** The sets of demands that a step made. They have no lines of their own. */
  function madeSets() {
    const own = new Set(Object.keys(read().section("demands")).map(familyOf)), sets = new Map();
    for (const { name } of desk.view.demands) { const [set] = namesOf(name); if (name !== set && !own.has(familyOf(set))) sets.set(set, (sets.get(set) ?? 0) + 1); }
    return [...sets].map(([name, n]) => count(name, n, `demands/${name}`, desk.view.omitted.demands ? "+" : ""));
  }

  function paint() {
    const draft = read(), { view, checked, drawingStatus } = desk;
    if (draft.tree.errors.length) {
      // Keep navigation while the YAML is unfinished, with no measurements from the previous drawing.
      host.querySelectorAll('small, [data-section="demands"] [data-address^="list/"]').forEach(node => node.remove());
      const head = host.querySelector('[data-section="network"] .head'), note = head?.querySelector("small");
      if (note) note.textContent = drawingStatus;
      else head?.append(element("small", {}, drawingStatus));
      return;
    }
    const { omitted } = view, some = omitted.physical ? "+" : "";  // How many of the left out are places is not known.
    const counts = [["places", view.places.length, some, byKind(view.places)], ["nodes", view.nodes.length + omitted.nodes], ["links", view.links.length + omitted.wires], ["cables", view.cables.length, some, byKind(view.cables)]].filter(([, n]) => n);
    const units = draft.value(["units"]), rules = draft.rules.map((one, i) => part(ruleName(one) || String(i + 1), Object.keys(one.set ?? {}).join(", "), `rules/${i}`));
    const others = [["units", units ? [part(Object.values(units).filter(one => typeof one === "string").join(", ") || text.record.unset, "", "units")] : [part(text.record.unset, "", "units")]], ["vars", named("vars")], ["blueprints", named("blueprints")], ["rules", rules],
      ["maintenance", named("maintenance")], ["campaigns", named("campaigns")], ["health", named("health")]];
    const top = host.scrollTop;
    const made = stepsOf(draft.value(["recipe"])).map(([one, i], n) => { const spec = stepOf(one); return part(spec.label, told(draft, one[spec.name]?.[spec.note]), `recipe/${i}`, { step: String(n + 1) }); });
    const chosen = desk.compare.chosen(), axes = desk.compare.axes(), { rows } = view;
    keepFocus(host, () => host.replaceChildren(
      section("recipe", made),
      section("network", counts.map(([name, n, more, about]) => checked
        ? count(words.counted[name], n, name, more, about)
        : part(words.counted[name], "", `list/${name}`)), checked ? "" : drawingStatus),
      ...["domains", "demands", "failures", "questions"].map(name => section(name, [...named(name), ...checked && name === "demands" ? madeSets() : []])),
      section("compare", axes.map(([name, note]) => part(name, note, `compare/${name}`)), checked && rows.length > 1 ? words.runs(rows.length) : ""),
      checked && view.study && view.questions.length || chosen.length || axes.length ? section("metrics", [part(chosen[0] ?? text.record.unset, chosen.length > 1 ? `+${chosen.length - 1}` : "", "metrics")]) : "",
      section("components", named("components")),
      ...others.filter(([name, rows]) => more || (name === "units" ? units : rows.length)).map(([name, rows]) => section(name, rows)),
      button(more ? words.less : words.more, () => { more = !more; paint(); }, { class: "quiet" })));
    host.scrollTop = top;
  }
  return { paint, addStep: anchor => adding.recipe(anchor) };
}
