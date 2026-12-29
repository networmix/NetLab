// Values that differ between the runs of a file. `study.vars` has the comparisons: a list of values for one variable, or
// named variants that set several. A field that varies has `$name` in place of its value.
import { free } from "./draft.js";
import { recordsOf } from "./records.js";
import { stepOf } from "./steps.js";
import { equal, written } from "./yaml.js";

const isMap = value => value !== null && typeof value === "object" && !Array.isArray(value);
/** The name of the variable that a value stands for, or null. */
export const variableOf = value => typeof value === "string" && /^\$[\w-]+$/.test(value) ? value.slice(1) : null;

/** The comparisons of a file: { name, vars, list } for values, and { name, vars, options, values } for variants. */
export function axesOf(draft) {
  return Object.entries(draft.value(["study", "vars"]) ?? {}).map(([name, value]) => isMap(value)
    ? { name, options: Object.keys(value), values: value, vars: [...new Set(Object.values(value).flatMap(one => Object.keys(one ?? {})))] }
    : { name, list: [value].flat(), vars: [name] });
}
/** The row that is most like the one with these coordinates, which had the number `at` before the rows changed. */
export function rowLike(rows, coordinates, at) {
  const same = rows.length ? Object.entries(coordinates).filter(([name]) => name in rows[0].coordinates) : [];
  const found = same.length ? rows.findIndex(one => same.every(([name, value]) => one.coordinates[name] === value)) : -1;
  return found >= 0 ? found : at < rows.length ? at : 0;
}
export const axisOf = (draft, variable) => axesOf(draft).find(one => one.vars.includes(variable)) ?? null;

/** The value of a variable in a variant. One that the variant leaves out has the default of the file. */
export const valueIn = (draft, axis, option, variable) => variable in (axis.values[option] ?? {}) ? axis.values[option][variable] : draft.value(["vars", variable]);

/** Every place of the file that reads a variable. */
export function placesOf(draft, variable) {
  const found = [], visit = (value, path) => {
    if (variableOf(value) === variable) found.push(path);
    else if (value && typeof value === "object") for (const [key, one] of Object.entries(value)) if (path.length || key !== "study") visit(one, [...path, Array.isArray(value) ? Number(key) : key]);
  };
  visit(draft.value([]) ?? {}, []);
  return found;
}

// The name of a section cannot be the name of a variable.
const reserved = new Set(["network", "nodes", "links", "physical", "domains", "demands", "failures", "questions", "components", "blueprints", "rules", "maintenance", "campaigns", "health", "results", "match"]);
const plain = name => {
  const said = String(name).trim().toLowerCase().replace(/[^\w]+/g, "_").replace(/^_+|_+$/g, "") || "variant";
  return reserved.has(said) ? `chosen_${said}` : said;
};
const takenBy = axes => new Set(axes.flatMap(one => [one.name, ...one.vars]));

/**
 * Lets the field at a path differ between runs, with `values`, with new variants named `options`, or between the
 * variants of the comparison `axis`. Returns the name of the comparison.
 */
export function vary(draft, path, value, { axis = null, options = [], values = null }) {
  const axes = axesOf(draft), taken = takenBy(axes), old = axes.find(one => one.name === axis && one.options), field = plain(path.at(-1));
  for (const name of Object.keys(draft.value(["vars"]) ?? {})) taken.add(name);
  if (values) {
    const name = free(field, taken);
    draft.put(["study", "vars", name], values);
    draft.put(path, `$${name}`);
    return name;
  }
  const holder = old?.name ?? free(field, taken), name = free(old ? field : `${field}_value`, taken);
  if (old) for (const option of old.options) draft.put(["study", "vars", holder, option, name], value);
  else draft.put(["study", "vars", holder], Object.fromEntries(options.map(one => [one, { [name]: value }])));
  draft.put(path, `$${name}`);
  if (!old && !draft.pair(["study", "baseline"])) draft.put(["study", "baseline"], { [holder]: options[0] });
  settle(draft, { varying: true });
  return holder;
}

function dropAxis(draft, name) {
  draft.remove(["study", "vars", name]);
  if (name in (draft.value(["study", "baseline"]) ?? {})) draft.remove(["study", "baseline"]);
}

/** Gives every place that reads a variable one value: that of the baseline, or the first one. */
export function fix(draft, variable) {
  const axis = axisOf(draft, variable);
  if (!axis) return;
  const all = axis.list ?? axis.options, stated = draft.value(["study", "baseline", axis.name]), base = all.includes(stated) ? stated : all[0];
  const value = axis.list ? base : valueIn(draft, axis, base, variable);
  for (const path of placesOf(draft, variable)) draft.put(path, value);
  if (axis.vars.length === 1) dropAxis(draft, axis.name);
  else for (const option of axis.options) if (variable in (axis.values[option] ?? {})) draft.remove(["study", "vars", axis.name, option, variable]);
  settle(draft);
}

export function removeAxis(draft, name) {
  for (const variable of axesOf(draft).find(one => one.name === name).vars) fix(draft, variable);
}

function renameKey(draft, path, name) {
  const { key } = draft.exact(path), [from] = key.range;
  draft.applyAll([{ from, to: from + draft.source(key).length, insert: written(name) }]);
}

export function addOption(draft, axis, name, like) { draft.put(["study", "vars", axis.name, name], axis.values[like]); }
export function removeOption(draft, axis, name) {
  draft.remove(["study", "vars", axis.name, name]);
  if (draft.value(["study", "baseline", axis.name]) === name) draft.put(["study", "baseline", axis.name], axis.options.find(one => one !== name));
}
export function renameOption(draft, axis, old, name) {
  renameKey(draft, ["study", "vars", axis.name, old], name);
  if (draft.value(["study", "baseline", axis.name]) === old) draft.put(["study", "baseline", axis.name], name);
}
/** The other variants or values are compared with this one. Without one, nothing is compared. */
export function compareWith(draft, axis, option) {
  if (option === undefined) draft.remove(["study", "baseline"]); else draft.put(["study", "baseline"], { [axis]: option });
  settle(draft);
}
/** Gives a comparison another name. That of a list is also the variable that the file reads. */
export function renameAxis(draft, axis, name) {
  const places = axis.list ? placesOf(draft, axis.name) : [];
  renameKey(draft, ["study", "vars", axis.name], name);
  if (draft.exact(["study", "baseline", axis.name])) renameKey(draft, ["study", "baseline", axis.name], name);
  for (const path of places) draft.put(path, `$${name}`);
}

/** One list of random seeds for every part that takes a seed. */
export function addSeeds(draft, seeds) {
  draft.put(["study", "vars", "seed"], seeds);
  (draft.value(["recipe"]) ?? []).forEach((one, i) => { if (one.traffic && !one.traffic.file) draft.put(["recipe", i, "traffic", "seed"], "$seed"); });
  for (const { path, value } of recordsOf(draft, "questions")) if (value?.iterations) draft.put([...path, "seed"], "$seed");
  return placesOf(draft, "seed").length > 0;
}

/** Keeps the comparison coordinates and the shared prefix of the recipe current. */
export function settle(draft, { varying = false } = {}) {
  const study = draft.value(["study"]);
  if (!study) return;
  if (study.vars && !Object.keys(study.vars).length) draft.remove(["study", "vars"]);
  const [[compared, base] = []] = Object.entries(study.baseline ?? {}), of = axesOf(draft).find(one => one.name === compared);
  if (of?.list && !of.list.includes(base)) draft.remove(["study", "baseline"]);
  const metrics = study.metrics ?? [];
  const [axis] = Object.keys(draft.value(["study", "baseline"]) ?? {}), recipe = draft.value(["recipe"]);
  const path = ["study", "shared_through"], stated = study.shared_through;
  if (!Array.isArray(recipe) || !recipe.length || (metrics.length && !axis)) { draft.remove(path); return; }
  if (stated === "start" || (!metrics.length && !draft.pair(path))) return;
  const comparedAxis = axesOf(draft).find(one => one.name === axis);
  const vars = comparedAxis ? comparedAxis.vars.filter(variable => {
    if (stated === undefined || varying || comparedAxis.options?.some(option => !isMap(comparedAxis.values[option]))) return true;
    const values = comparedAxis.list ?? comparedAxis.options.map(option => valueIn(draft, comparedAxis, option, variable));
    return values.some(value => !equal(value, values[0]));
  }) : [];
  const names = recipe.map(one => stepOf(one).name);
  const first = Math.min(names.length, ...vars.flatMap(name => placesOf(draft, name)).map(path => path[0] === "recipe" ? path[1] : 0));
  const boundary = isMap(stated) && Object.keys(stated).length === 1 ? stated.step : stated;
  // Keep the boundary the author chose while its step is unique and still in the common prefix.
  const at = typeof boundary === "string" ? names.indexOf(boundary) : -1;
  if (at >= 0 && at < first && names.lastIndexOf(boundary) === at) return;
  let last = first - 1;
  while (last >= 0 && names.indexOf(names[last]) !== names.lastIndexOf(names[last])) last -= 1;
  draft.put(path, last < 0 ? "start" : names[last]);
}
