import { sourceFieldLabel } from "../../editing/source-labels.js";
// What differs between the runs of a model: a field with a value for each variant, the panel of a comparison with its
// variants or values, and the metrics that the runs are compared by.
import { button, choose, dialog, element, field, form, input, select } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { chosenMetrics, metricChoices, studyMetrics } from "../../editing/metrics.js";
import * as study from "../../editing/vary.js";
import { line, listed, scalar, typed } from "./values.js";
import { entry } from "./entry.js";
import { text } from "./text.js";

const words = text.vary;
// These are entered in another unit than the file has, or are not one value.
const special = ["power", "per_mega", "metros", "roles", "pairs", "inside", "cards"];

const names = said => [...new Set(said.split(",").map(one => one.trim()).filter(Boolean))];

export function createCompare(desk) {
  const read = () => desk.source.draft, axisNamed = name => study.axesOf(read()).find(one => one.name === name);
  const axisFor = value => { const variable = study.variableOf(value); return variable && study.axisOf(read(), variable); };

  /** Whether a value has the variant `option` in the run on the page. */
  const shows = (value, option) => { const axis = axisFor(value), { rows, row } = desk.view; return !axis || rows[row]?.coordinates[axis.name] === option; };

  /** The field for all values of a list. */
  function values(axis) {
    const node = line(axis.list, next => next ? desk.edit(draft => { draft.put(["study", "vars", axis.name], next); study.settle(draft); }) : words.needTwo, { read: said => listed(said) ?? undefined, write: typed, bad: words.needTwo });
    node.setAttribute("aria-label", words.values);
    return node;
  }

  /** A control for each variant of a field that varies, or null for a field with one value. */
  function varied(value, make) {
    const axis = axisFor(value), variable = study.variableOf(value);
    if (!axis) return null;
    if (axis.list) return values(axis);
    return element("div", { class: "varied" }, ...axis.options.map(option => {
      const node = make(study.valueIn(read(), axis, option, variable), next => desk.edit(draft => draft.put(["study", "vars", axis.name, option, variable], next)), option);
      const box = node.matches("input, select, textarea") ? node : node.querySelector("input, select, textarea");
      box?.setAttribute("aria-label", `${box.getAttribute("aria-label") ?? ""}, ${option}`);
      return element("div", { class: "variant" }, element("small", {}, option), node);
    }));
  }

  function ask(path, value, label, lists) {
    const old = study.axesOf(read()).filter(one => one.options), choices = [...old.map(one => [`axis:${one.name}`, one.name]), ["names", words.named], ...lists ? [["values", words.list]] : []];
    const where = select(choices, choices[0][0]), titles = input(), list = input({ value: lists ? typed([value]) : "" }), titlesField = field(words.options, titles), listField = field(words.values, list);
    const show = () => { titlesField.hidden = where.value !== "names"; listField.hidden = where.value !== "values"; };
    where.addEventListener("change", show);
    show();
    const sheet = dialog(words.title(label), form("", [field(words.between, where), titlesField, listField], words.go, [button(text.cancel, () => sheet.close())], () => {
      const options = names(titles.value), many = listed(list.value);
      if (where.value === "names" && options.length < 2 || where.value === "values" && !many) return words.needTwo;
      sheet.close();
      desk.edit(draft => study.vary(draft, path, value, where.value === "names" ? { options } : where.value === "values" ? { values: many } : { axis: where.value.slice(5) }));
      return null;
    }));
    if (where.value === "names") titles.focus();
  }

  /** What the menu of a field offers. */
  function items(path, value, label, types = []) {
    if (!desk.editable || ["study", "vars", "units"].includes(path[0]) || value === undefined) return [];
    const variable = study.variableOf(value);
    if (axisFor(value)) return [[words.stop, () => desk.edit(draft => study.fix(draft, variable))]];
    return variable ? [] : [[words.vary, () => ask(path, value, label, scalar(value) && !special.includes(types[0]))]];
  }

  function askSeeds() {
    const list = input({ value: "1, 2, 3, 4, 5", inputmode: "numeric" });
    const sheet = dialog(words.seeds, form("", [field(words.values, list)], words.go, [button(text.cancel, () => sheet.close())], async () => {
      const seeds = listed(list.value);
      if (!seeds?.every(Number.isInteger)) return words.needTwo;
      const result = await desk.edit(draft => {
        if (!study.addSeeds(draft, seeds)) return { problem: words.noSeed };
        study.settle(draft);
      }, { after: () => { sheet.close(); desk.open("compare/seed"); } });
      return result?.problem ?? null;
    }));
    list.focus();
  }

  /** Every field of the file that has one value: [its path, the value, its name for a person]. */
  function open() {
    const found = [], draft = read(), take = (path, value, label) => { if (scalar(value) && value !== undefined && !study.variableOf(value)) found.push([path, value, label]); };
    const called = (path, key) => sourceFieldLabel(desk.schema, [...path, key]);
    const inside = (path, record, label) => { for (const [key, one] of Object.entries(record ?? {})) if (one && typeof one === "object" && !Array.isArray(one)) inside([...path, key], one, `${label}, ${called(path, key)}`); else take([...path, key], one, `${label}: ${called(path, key)}`); };
    (draft.value(["recipe"]) ?? []).forEach((one, i) => { for (const [name, facts] of Object.entries(one ?? {})) if (name !== "add" && facts && typeof facts === "object") inside(["recipe", i, name], facts, text.record.step(i + 1)); });
    for (const part of ["links", "nodes"]) for (const [name, one] of Object.entries(draft.value(["network", part]) ?? {})) inside(["network", part, name], one, name);
    for (const part of ["domains", "demands", "questions", "components"]) for (const [name, one] of Object.entries(draft.section(part))) inside([part, name], one, name);
    return found;
  }

  function askField() {
    const all = open(), box = input({ placeholder: text.record.find, "aria-label": text.record.find }), list = element("div", { class: "menu-list" });
    const fill = () => {
      const query = box.value.trim().toLowerCase(), hit = all.filter(([, , label]) => label.toLowerCase().includes(query));
      list.replaceChildren(...hit.slice(0, 100).map(([path, value, label]) => { const node = button(label, () => { sheet.close(); ask(path, value, label, true); }); node.append(element("small", {}, String(value))); return node; }),
        hit.length > 100 ? element("p", { class: "note" }, text.more(hit.length - 100)) : hit.length ? "" : element("p", { class: "note" }, text.find.nothing));
    };
    box.addEventListener("input", fill);
    fill();
    const sheet = dialog(words.field, element("div", { class: "model" }, box, list, element("div", { class: "buttons" }, button(text.cancel, () => sheet.close()))));
    box.focus();
  }

  function askOption(axis, like) {
    const name = input(), from = select(axis.options.map(one => [one, one]), like);
    const sheet = dialog(words.add, form("", [field(words.name, name), field(words.like, from)], text.add, [button(text.cancel, () => sheet.close())], () => {
      const said = name.value.trim();
      if (!said) return text.needName;
      if (axis.options.includes(said)) return text.taken(said);
      sheet.close();
      desk.edit(draft => study.addOption(draft, axis, said, from.value));
      return null;
    }));
    name.focus();
  }

  /** A field with the name of a comparison or of a variant. */
  function title(old, taken, change, options) {
    const node = input({ value: old, ...options });
    return entry(node, () => {
      const next = node.value.trim();
      if (next === old) return null;
      if (!next) return text.needName;
      return taken.includes(next) ? text.taken(next) : change(next);
    });
  }

  function variants(axis, base) {
    const refused = option => { const said = desk.refusedIn(axis.name, option); return said ? element("p", { class: "problem" }, said) : ""; };
    return element("div", { class: "variants" }, ...axis.options.map(option => element("div", { class: "variant-row", "data-record": option },
      button(option === base ? "★" : "☆", () => desk.edit(draft => study.compareWith(draft, axis.name, option)), { class: "star", "aria-label": `${words.baseline}: ${option}`, "aria-pressed": String(option === base), title: words.baselineTip }),
      title(option, axis.options, next => desk.edit(draft => study.renameOption(draft, axis, option, next), { after: () => desk.follow({ kind: "record", address: `compare/${axis.name}` }) }), { "aria-label": words.name }),
      button("⋯", event => choose(event.currentTarget, option, [
        [words.show, () => desk.showVariant(axis.name, option)], [text.record.duplicate, () => askOption(axis, option)],
        ...axis.options.length > 1 ? [[text.record.remove, () => desk.edit(draft => study.removeOption(draft, axis, option), { deleted: option })]] : [],
      ]), { class: "more", "aria-label": text.record.more(option), "aria-haspopup": "menu" }), refused(option))),
    button(`+ ${words.add}`, () => askOption(axis, axis.options.at(-1)), { class: "quiet" }));
  }

  /** The baseline of a list. Seeds, which only repeat a run, have none. */
  function baseline(axis, base) {
    const at = axis.list.findIndex(one => one === base), node = select([["", words.none], ...axis.list.map((one, i) => [String(i), String(one)])], at < 0 ? "" : String(at));
    node.addEventListener("change", () => desk.edit(draft => study.compareWith(draft, axis.name, node.value === "" ? undefined : axis.list[Number(node.value)])));
    return field(words.baseline, node);
  }

  /** The panel of a comparison. `row(path)` draws the field at a path of the file. */
  function panel(name, row) {
    const axis = axisNamed(name);
    if (!axis) return null;
    const draft = read(), base = draft.value(["study", "baseline", name]), taken = [...study.axesOf(draft).flatMap(one => [one.name, ...one.vars]), ...Object.keys(draft.value(["vars"]) ?? {})];
    return [
      tip(element("small", { class: "kind" }, text.outline.compare), text.outline.tips.compare),
      title(name, taken, next => desk.edit(one => study.renameAxis(one, axis, next), { after: () => desk.follow({ kind: "record", address: `compare/${next}` }) }), { class: "title", "aria-label": text.place.name }),
      ...axis.list ? [field(words.values, values(axis)), baseline(axis, base)] : [variants(axis, base)],
      ...axis.vars.flatMap(one => study.placesOf(draft, one).map(path => axis.list ? element("p", {}, row.label(path)) : row(path))),
      element("div", { class: "buttons" },
        button(text.record.yaml, () => desk.reveal(draft.lineOf(draft.pair(["study", "vars", name]).key.range[0]))),
        button(words.end, () => desk.edit(one => study.removeAxis(one, name), { deleted: name, after: () => desk.select(null) }), { class: "danger" })),
    ];
  }

  const bindingName = ([question, part]) => part ? `${question} / ${part}` : question;

  function chooseMetric(metric, label, enabled, repair = false) {
    const { problem, alternatives, apply } = desk.chooseMetric(metric, enabled, repair);
    if (problem) desk.say(problem);
    if (!alternatives) return;
    const words = text.metricChoice, options = alternatives.map((binding, i) => [String(i), bindingName(binding)]);
    const question = select(options, options[0][0]);
    const sheet = dialog(words.title(label), form("", [field(words.question, question)], repair ? words.apply : words.add, [button(text.cancel, () => sheet.close())], () => {
      const problem = apply(alternatives[Number(question.value)]);
      if (!problem) sheet.close();
      return problem;
    }));
  }

  /** Offers the readings and bindings of the checked variant on the page. */
  function metrics() {
    const draft = read(), chosen = chosenMetrics(draft), available = desk.metricOptions, words = text.metricChoice;
    const suggested = desk.editable ? desk.suggestedMetrics() : null;
    // When a binding is missing, NetLab can point to the study that needs it.
    const needsBinding = desk.problems(["study"]).some(({ places }) => places?.some(({ key_path }) => key_path?.length === 1));
    const rows = studyMetrics.filter(one => available?.[one]?.choices.length || chosen.includes(one)).map(one => {
      const active = chosen.includes(one), [label, about] = text.metrics[one] ?? [one];
      const { fit, alternatives } = available ? metricChoices(draft, available, one) : { fit: [], alternatives: [] };
      const binding = suggested?.bindings.get(one) ?? fit[0];
      const repair = active && desk.editable && alternatives.length && (!fit.length || needsBinding && fit.length > 1);
      const box = element("input", { type: "checkbox", checked: active ? "" : null, disabled: available && desk.editable ? null : "" });
      box.addEventListener("change", () => {
        const enabled = box.checked;
        box.checked = active;
        chooseMetric(one, label, enabled);
      });
      return element("div", {},
        tip(element("label", { class: "mark-one" }, box, label), about ?? ""),
        binding && !repair ? element("div", { class: "note" }, bindingName(binding)) : "",
        repair ? button(words.repair(label), () => chooseMetric(one, label, true, true), { class: "quiet" }) : "");
    });
    return element("div", {},
      chosen.length ? "" : element("p", { class: "note" }, words.defaults),
      available && rows.length ? element("p", { class: "note" }, words.visible) : "",
      rows.length ? element("div", { class: "ticks" }, ...rows) : "",
      suggested ? button(words.all, suggested.apply) : "");
  }

  return {
    varied, shows, items, panel, metrics,
    add: anchor => choose(anchor, text.outline.compare, [[words.field, askField], [words.seeds, askSeeds]]),
    axes: () => study.axesOf(read()).map(one => [one.name, one.options ? words.variants(one.options.length) : one.list.join(", ")]),
    chosen: () => chosenMetrics(read()).map(one => text.metrics[one]?.[0] ?? one),
  };
}

/** The settings of a study beside its metrics, for the panel of the metrics. */
export const studyFields = [
  ["bw_levels", "shares"], ["reliable_bw_level", "level"], ["placement", "reference"], ["failure_study", "reference"], ["max_scale", "reference"], ["max_scale_study", "reference"], ["loss_over_time", "reference"], ["time_study", "reference"],
  ["shared_through", "reference"], ["campaign", "reference"], ["campaign_field", "name"], ["maintenance_plan", "reference"], ["health_policy", "reference"], ["claims", "any"], ["family", "any"], ["significance", "number"],
].map(([name, type]) => ({ name, types: [type], allowed: [], label: text.study[name][0], about: text.study[name][1] ?? "", ...["bw_levels", "reliable_bw_level"].includes(name) ? { unit: "percent" } : {}, inner: [] }));
