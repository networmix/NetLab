// All settings of the model on one page, to compare them with a description. The names, the units and the choices are
// those of the panel, and the name of a part opens it there.
import { button, element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { kindOf } from "../../editing/schema.js";
import { fieldsFor, stepOf, steps, stepsOf } from "../../editing/steps.js";
import { axesOf, axisOf, placesOf, valueIn, variableOf } from "../../editing/vary.js";
import { flow } from "../../editing/yaml.js";
import { studyFields } from "./compare.js";
import { readable, without } from "./values.js";
import { nameIn } from "./failures.js";
import { text } from "./text.js";

const words = text.record, isMap = value => value !== null && typeof value === "object" && !Array.isArray(value);
const longRule = 40;  // A longer default is a rule for several cases. It stands in the tooltip of the field.
const exact = value => Number(value.toPrecision(12)), number = value => exact(value).toLocaleString("en-US", { maximumFractionDigits: 12 });

/** The parts of a model: [{ title, address, rows }], and the equipment as { title, table }. A row is [name, value], or [name, value, about] for a value that is not in the file: `about` is true for a default, and the rule that holds without a value. A value is a text, or [option, value] for each variant. */
export function settingsOf(draft, view, schema, checked) {
  const places = new Map(view.places.map(one => [one.id, one.label ?? one.id])), root = draft.value([]) ?? {};
  const place = id => places.get(id) ?? places.get(id.split("/")[0]) ?? id;
  const unitOf = spec => spec.types[0] === "per_mega" ? words.perMega(view.units.rate) : view.units[spec.unit] ?? words.units[spec.unit] ?? "";

  function said(spec, value) {
    const variable = variableOf(value), axis = variable && axisOf(draft, variable), [type] = spec.types, unit = unitOf(spec), behind = one => unit ? `${one} ${unit}` : one;
    if (axis?.list) return axis.list.map(one => said(spec, one)).join(", ");
    if (axis) return axis.options.map(one => [one, said(spec, valueIn(draft, axis, one, variable))]);
    if (variable) { const fixed = draft.value(["vars", variable]); return fixed === undefined ? value : said(spec, fixed); }
    if (value === undefined || value === null) return words.unset;
    if (type === "fail") return nameIn(draft, value);
    if (typeof value === "boolean") return value ? words.yes : words.no;
    if (type === "power" && isMap(value)) {
      const same = [...Map.groupBy(Object.entries(value), ([, one]) => one)].map(([one, all]) => [all.map(([name]) => place(name)).join("; "), `${number(one / 1e6)} MW`]);
      return same.length === 1 ? same[0][1] : same;
    }
    if (typeof value === "number") return type === "level" ? `${number(value * 100)}%` : behind(number(type === "per_mega" ? value * 1e6 : value));
    if (type === "shares" && Array.isArray(value)) return value.map(one => `${number(one * 100)}%`).join(", ");
    if (Array.isArray(value) && value.every(one => typeof one !== "object")) return value.length ? value.map(one => typeof one === "number" ? number(one) : type === "metros" ? place(one) : words.choices[one] ?? String(one)).join(type === "metros" ? "; " : ", ") : text.settings.none;
    if (isMap(value) && Object.keys(value).length && Object.values(value).every(one => one === null || typeof one !== "object")) return Object.entries(value).map(([name, one]) => [name.replace("->", " → "), said({ types: ["name"] }, one)]);
    return typeof value === "object" ? flow(value) : ["reference", "selection", "name", "text"].includes(type) ? value : words.asks[value] ?? (type === "enum" ? readable(value) : words.choices[value] ?? String(value));
  }

  /** The name of an attribute in a list. One that has the name of a field of the record is said to be an attribute. */
  const labelOf = (name, specs, label = name) => specs.some(one => one.name === name || one.label.toLowerCase() === label.toLowerCase()) ? text.settings.attribute(label) : label;

  /** What a variable stands for in every run, or undefined where that differs. */
  const settled = value => { const variable = variableOf(value); return variable ? draft.value(["vars", variable]) : value; };

  /** The default of a field in the record `beside`, as [value, about] of a row, or null where there is none to list. */
  function defaultOf(spec, beside) {
    if (spec.standard != null) return [said(spec, spec.standard), true];
    // "equal under shortest_paths or pinned": a routing that the rule does not name does not read the field. One that it
    // names with a condition, as in "other shortest_paths", leaves the default open here.
    const cases = spec.without?.split(", ").map(one => one.split(" under "));
    if (cases?.every(one => one.length === 2)) {
      const [found] = cases.find(([, names]) => names.split(" or ").includes(settled(beside.routing))) ?? [];
      return found ? [found, true] : null;
    }
    const rule = without(spec);
    return rule?.length < longRule ? [words.unset, rule] : null;
  }

  /** What a record states, and the usual fields that it leaves at their defaults. */
  function rows(specs, value) {
    const has = isMap(value) ? value : {}, known = new Set(specs.map(one => one.name)), found = [];
    for (const spec of specs) {
      const now = has[spec.name], inner = spec.inner ?? schema.inside(spec);
      if (spec.types.includes("record") && inner.length && isMap(now)) found.push(...rows(inner, now));
      else if (now !== undefined) found.push([spec.label, said(spec, now)]);
      else if (spec.common) { const standard = defaultOf(spec, has); if (standard !== null) found.push([spec.label, ...standard]); }
    }
    for (const [name, one] of Object.entries(has)) {
      if (known.has(name)) continue;
      for (const [key, each] of name === "attrs" && isMap(one) ? Object.entries(one) : [[name.replace(/^attrs\./, ""), one]]) found.push([labelOf(key, specs), said({ types: ["any"] }, each)]);
    }
    return found;
  }

  const parts = stepsOf(root.recipe).map(([entry, at]) => {
    const spec = stepOf(entry), value = entry[spec.name];
    return { title: spec.label, address: `recipe/${at}`, rows: rows(fieldsFor(spec, isMap(value) ? value : {}), value) };
  });
  // A step that is missing cannot be seen among those that are there.
  const idle = parts.length ? steps.filter(one => one.name !== "add" && !one.name.startsWith("geography") && !root.recipe.some(each => one.name in (each ?? {}))) : [];
  if (idle.length) parts.push({ title: text.settings.idle, address: null, rows: idle.map(one => [one.label, "–"]) });
  const varies = value => { const variable = variableOf(value); return Boolean(variable && axisOf(draft, variable)); };
  /** What a selection takes, with the number of elements that NetLab found. That of one run says nothing about a value that differs between runs. */
  function selected(section, name, all) {
    const counts = checked ? view.selections[section]?.[name] ?? {} : {}, { fieldsOf } = schema, specs = new Map(fieldsOf(kindOf(section), draft.section(section)[name]).map(one => [one.name, one.label]));
    const known = new Map(Object.entries(counts).filter(([field, n]) => typeof n === "number" && !varies(draft.section(section)[name]?.[field])).map(([field, n]) => [specs.get(field), text.elements[["source", "destination"].includes(field) ? "nodes" : field](n)]));
    return all.map(([label, value, ...more]) => value === "**" ? [label, known.get(label) ?? text.settings.every, ...more] : known.has(label) && typeof value === "string" ? [label, `${value}, ${known.get(label)}`, ...more] : [label, value, ...more]);
  }
  const chosen = ["nodes", "links", "physical", "domains", "match", "any", "weight_by", "probability"], fail = { types: ["fail"] };
  for (const section of ["domains", "demands", "failures", "questions", "maintenance", "campaigns", "health", "vars"]) {
    for (const [name, one] of Object.entries(draft.section(section))) {
      const shares = checked && section === "failures" ? view.modeShares.get(name) : null;
      const inside = section === "vars" ? [[words.value, said({ types: ["any"] }, one)]]
        : shares && shares.length === one?.modes?.length ? one.modes.map(({ failures }, i) => [new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 12 }).format(shares[i].approx), said(fail, failures)])
        : section === "failures" && Array.isArray(one?.modes) ? one.modes.map(({ weight, failures }) => [String(said({ types: ["any"] }, weight)), said(fail, failures)])
        : section === "failures" && isMap(one) ? [[text.fail.what, said(fail, one)], ...rows(schema.fieldsOf("failure", one).filter(each => !chosen.includes(each.name)), Object.fromEntries(Object.entries(one).filter(([key]) => !chosen.includes(key))))]
        : selected(section, name, rows(schema.fieldsOf(kindOf(section), one), one));
      parts.push({ title: `${text.outline[section]}: ${name}`, address: `${section}/${name}`, rows: inside });
    }
  }
  draft.rules.forEach((one, i) => parts.push({ title: words.rule(i + 1), address: `rules/${i}`, rows: Object.entries(one).map(([name, each]) => [text.words(name), said({ types: ["any"] }, each)]) }));
  const axes = axesOf(draft);
  for (const axis of axes) parts.push({ title: `${text.outline.compare}: ${axis.name}`, address: `compare/${axis.name}`, rows: axis.list ? [[text.settings.values, axis.list.map(one => said({ types: ["any"] }, one)).join(", ")]] : axis.options.map(one => [one, Object.entries(axis.values[one] ?? {}).map(([name, each]) => [text.words(name), said(placesOf(draft, name).some(path => path.at(-1) === "failures" && path.includes("modes")) ? fail : { types: ["any"] }, each)])]) });
  if (root.study) {
    const { vars, baseline, metrics, ...more } = root.study;
    parts.push({ title: text.outline.metrics, address: "metrics", rows: [...checked && view.study ? [[text.settings.runs, number(view.rows.length)]] : [], ...metrics ? [[text.outline.metrics, [metrics].flat().map(one => text.metrics[one]?.[0] ?? one).join(", ")]] : [], ...baseline ? [[text.settings.baseline, Object.values(baseline).join(", ")]] : [], ...rows(studyFields, more)] });
  }
  const equipment = Object.entries(draft.section("components"));
  if (root.units) parts.push({ title: text.outline.units, address: "units", rows: rows(schema.fieldsOf("units", root.units).map(one => ({ ...one, types: ["name"] })), root.units) });
  if (equipment.length) {
    const specs = schema.fieldsOf("component"), facts = equipment.map(([name, one]) => [name, Object.fromEntries(Object.entries(one ?? {}).flatMap(([key, each]) => key === "attrs" && isMap(each) ? Object.entries(each).map(([bare, value]) => [`attrs.${bare}`, value]) : [[key, each]]))]);
    const keys = [...new Set([...specs.filter(one => one.common).map(one => one.name), ...facts.flatMap(([, one]) => Object.keys(one))])], columns = keys.map(key => specs.find(one => one.name === key) ?? { name: key, label: labelOf(key.replace(/^attrs\./, ""), specs, text.words(key)), types: ["any"] });
    parts.push({ title: text.outline.components, address: null, table: {
      columns: columns.map(spec => [spec.label, unitOf(spec)]),
      rows: facts.map(([name, one]) => [name, `components/${name}`, columns.map(spec => one[spec.name] === undefined ? "–" : said({ ...spec, unit: null }, one[spec.name]))]),
    } });
  }
  return parts;
}

/** Draws them in a host. `open(address)` shows a part in the panel. */
export function paintSettings(host, parts, open) {
  const value = one => Array.isArray(one) ? element("span", { class: "options" }, ...one.map(([name, each]) => element("span", {}, element("small", {}, name), " ", value(each)))) : one, top = host.scrollTop;
  const link = (title, address) => button(title, () => open(address), { class: "quiet", "data-address": address });
  const list = rows => element("dl", {}, ...rows.flatMap(([name, one, standard]) => [element("dt", {}, name), element("dd", { class: standard ? "standard" : null }, typeof standard === "string" ? tip(element("span", {}, one), "", { lines: [[words.default, standard]] }) : value(one), ...standard === true && one !== text.settings.standard ? [" ", element("small", {}, text.settings.standard)] : [])]));
  const table = ({ columns, rows }) => element("table", {}, element("thead", {}, element("tr", {}, element("td", {}), ...columns.map(([label, unit]) => element("th", { scope: "col" }, label, unit ? element("small", {}, ` ${unit}`) : "")))),
    element("tbody", {}, ...rows.map(([name, address, all]) => element("tr", {}, element("th", { scope: "row" }, link(name, address)), ...all.map(one => element("td", {}, value(one)))))));
  host.replaceChildren(element("div", {}, ...parts.length ? parts.map(one => element("section", { class: one.table ? "whole" : null }, element("h3", {}, one.address ? link(one.title, one.address) : one.title), one.table ? table(one.table) : list(one.rows))) : [element("p", { class: "note" }, text.settings.empty)]));
  host.scrollTop = top;
}
