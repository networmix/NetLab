// All settings of the model on one page, to compare them with a description. The names, the units and the choices are
// those of the panel, and the name of a part opens it there.
import { button, element } from "../../frame/controls.js";
import { kindOf } from "../../editing/schema.js";
import { fieldsFor, stepOf, stepsOf } from "../../editing/steps.js";
import { axesOf, axisOf, valueIn, variableOf } from "../../editing/vary.js";
import { flow } from "../../editing/yaml.js";
import { studyFields } from "./compare.js";
import { text } from "./text.js";

const words = text.record, isMap = value => value !== null && typeof value === "object" && !Array.isArray(value);
const exact = value => Number(value.toPrecision(12)), number = value => exact(value).toLocaleString("en-US", { maximumFractionDigits: 12 });
const readable = one => words.choices[one] ?? words.asks[one] ?? String(one);

/** The parts of a model: [{ title, address, rows }]. A row is [name, value] or [name, value, true] for a value that is not in the file. A value is a text, or [option, value] for each variant. */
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
    if (typeof value === "boolean") return value ? words.yes : words.no;
    if (type === "power" && isMap(value)) {
      const same = [...Map.groupBy(Object.entries(value), ([, one]) => one)].map(([one, all]) => [all.map(([name]) => place(name)).join("; "), `${number(one / 1e6)} MW`]);
      return same.length === 1 ? same[0][1] : same;
    }
    if (typeof value === "number") return type === "level" ? `${number(value * 100)}%` : behind(number(type === "per_mega" ? value * 1e6 : value));
    if (type === "shares" && Array.isArray(value)) return value.map(one => `${number(one * 100)}%`).join(", ");
    if (Array.isArray(value) && value.every(one => typeof one !== "object")) return value.length ? value.map(one => typeof one === "number" ? number(one) : type === "metros" ? place(one) : readable(one)).join(type === "metros" ? "; " : ", ") : text.settings.none;
    if (isMap(value) && Object.keys(value).length && Object.values(value).every(one => one === null || typeof one !== "object")) return Object.entries(value).map(([name, one]) => [name.replace("->", " → "), said({ types: ["name"] }, one)]);
    return typeof value === "object" ? flow(value) : ["reference", "selection", "name", "text"].includes(type) ? value : readable(value);
  }

  /** What a record states, and the usual fields that it leaves at their defaults. */
  function rows(specs, value) {
    const has = isMap(value) ? value : {}, known = new Set(specs.map(one => one.name)), found = [];
    for (const spec of specs) {
      const now = has[spec.name], inner = spec.inner ?? schema.inside(spec);
      if (spec.types.includes("record") && inner.length && isMap(now)) found.push(...rows(inner, now));
      else if (now !== undefined) found.push([spec.label, said(spec, now)]);
      else if (spec.common && spec.standard != null) found.push([spec.label, said(spec, spec.standard), true]);
    }
    for (const [name, one] of Object.entries(has)) {
      if (known.has(name)) continue;
      for (const [key, each] of name === "attrs" && isMap(one) ? Object.entries(one) : [[name.replace(/^attrs\./, ""), one]]) found.push([key, said({ types: ["any"] }, each)]);
    }
    return found;
  }

  const parts = stepsOf(root.recipe).map(([entry, at]) => {
    const spec = stepOf(entry), value = entry[spec.name];
    return { title: `${words.step(at + 1)}: ${spec.label}`, address: `recipe/${at}`, rows: rows(fieldsFor(spec, isMap(value) ? value : {}), value) };
  });
  for (const section of ["domains", "demands", "failures", "questions", "maintenance", "campaigns", "health", "components", "vars"]) {
    for (const [name, one] of Object.entries(draft.section(section))) {
      const shares = checked && section === "failures" ? view.modeShares.get(name) : null;
      const inside = section === "vars" ? [[words.value, said({ types: ["any"] }, one)]]
        : shares && shares.length === one?.modes?.length ? one.modes.map(({ failures }, i) => [new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 12 }).format(shares[i].approx), said({ types: ["any"] }, failures)])
        : rows(schema.fieldsOf(kindOf(section), one), one);
      parts.push({ title: `${text.outline[section]}: ${name}`, address: `${section}/${name}`, rows: inside });
    }
  }
  draft.rules.forEach((one, i) => parts.push({ title: words.rule(i + 1), address: `rules/${i}`, rows: Object.entries(one).map(([name, each]) => [text.words(name), said({ types: ["any"] }, each)]) }));
  const axes = axesOf(draft);
  for (const axis of axes) parts.push({ title: `${text.outline.compare}: ${axis.name}`, address: `compare/${axis.name}`, rows: axis.list ? [[text.settings.values, axis.list.map(one => said({ types: ["any"] }, one)).join(", ")]] : axis.options.map(one => [one, flow(axis.values[one])]) });
  if (root.study) {
    const { vars, baseline, ...more } = root.study;
    parts.push({ title: text.outline.metrics, address: "metrics", rows: [...checked && view.study ? [[text.settings.runs, number(view.rows.length)]] : [], ...baseline ? [[text.settings.baseline, Object.values(baseline).join(", ")]] : [], ...rows(studyFields, more)] });
  }
  if (root.units) parts.push({ title: text.outline.units, address: "units", rows: rows(schema.fieldsOf("units", root.units), root.units) });
  return parts;
}

/** Draws them in a host. `open(address)` shows a part in the panel. */
export function paintSettings(host, parts, open) {
  const value = one => Array.isArray(one) ? element("span", { class: "options" }, ...one.map(([name, each]) => element("span", {}, element("small", {}, name), " ", value(each)))) : one, top = host.scrollTop;
  host.replaceChildren(element("div", {}, ...parts.length ? parts.map(({ title, address, rows }) => element("section", {}, element("h3", {}, button(title, () => open(address), { class: "quiet", "data-address": address })),
    element("dl", {}, ...rows.flatMap(([name, one, standard]) => [element("dt", {}, name), element("dd", { class: standard ? "standard" : null, title: standard ? words.default : null }, value(one))])))) : [element("p", { class: "note" }, text.settings.empty)]));
  host.scrollTop = top;
}
