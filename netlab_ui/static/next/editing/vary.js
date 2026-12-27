// Values that differ between the runs of a file. `study.vars` has the comparisons: a list of values for one variable, or
// named variants that set several. A field that varies has `$name` in place of its value.
import { free } from "./draft.js";
import { stepOf } from "./steps.js";
import { written } from "./yaml.js";

const isMap = value => value !== null && typeof value === "object" && !Array.isArray(value);
/** The name of the variable that a value stands for, or null. */
export const variableOf = value => typeof value === "string" && /^\$[\w-]+$/.test(value) ? value.slice(1) : null;

/** The comparisons of a file: { name, vars, list } for values, and { name, vars, options, values } for variants. */
export function axesOf(draft) {
  return Object.entries(draft.value(["study", "vars"]) ?? {}).map(([name, value]) => isMap(value)
    ? { name, options: Object.keys(value), values: value, vars: [...new Set(Object.values(value).flatMap(one => Object.keys(one ?? {})))] }
    : { name, list: [value].flat(), vars: [name] });
}
/** How many runs all combinations make. */
export const runsOf = axes => axes.reduce((n, one) => n * Math.max(1, (one.options ?? one.list).length), 1);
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
  settle(draft);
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
  for (const [name, one] of Object.entries(draft.section("questions"))) if (one?.iterations) draft.put(["questions", name, "seed"], "$seed");
  return placesOf(draft, "seed").length > 0;
}

const asks = { delivered: "placement", bac: "placement", draw_losses: "placement", cost_power: "placement", latency_stretch: "placement", alpha_star: "max_scale", time_metrics: "loss_over_time", campaigns: "loss_over_time", maintenance: "loss_over_time", health: "loss_over_time", finish_by: "loss_over_time" };
/** The metrics that a study can have, in the order of the page. */
export const studyMetrics = ["bac", "draw_losses", "alpha_star", "cost_power", "latency_stretch", "delivered", "time_metrics", "finish_by", "campaigns", "maintenance", "health"];
/** The metrics that the questions of a file can give, with those that it names already. */
export function metricsFor(draft) {
  const types = new Set(Object.values(draft.section("questions")).map(one => one?.type)), chosen = draft.value(["study", "metrics"]) ?? [];
  return studyMetrics.filter(one => types.has(asks[one]) || chosen.includes(one));
}
export function choose(draft, metrics) {
  if (metrics.length) draft.put(["study", "metrics"], studyMetrics.filter(one => metrics.includes(one)));
  else draft.remove(["study", "metrics"]);
  settle(draft);
}

/**
 * Writes the settings that follow from the others, where NetLab cannot work them out: the questions if several fit, the
 * levels of the metrics, and the last step of a recipe that all variants have in common.
 */
export function settle(draft) {
  const study = draft.value(["study"]);
  if (!study) return;
  if (study.vars && !Object.keys(study.vars).length) draft.remove(["study", "vars"]);
  const [[compared, base] = []] = Object.entries(study.baseline ?? {}), of = axesOf(draft).find(one => one.name === compared);
  if (of?.list && !of.list.includes(base)) draft.remove(["study", "baseline"]);
  const metrics = new Set(study.metrics ?? []), has = name => draft.pair(["study", name]) !== null, set = (name, value) => { if (!has(name)) draft.put(["study", name], value); };
  const only = (name, needed) => { if (!needed && has(name)) draft.remove(["study", name]); };
  if (metrics.has("bac")) set("bw_levels", [0.9, 0.95, 0.99, 0.999]);
  only("bw_levels", metrics.has("bac") || metrics.has("draw_losses"));
  if (metrics.has("cost_power")) set("reliable_bw_level", 0.999);
  only("reliable_bw_level", metrics.has("cost_power"));

  const questions = Object.entries(draft.section("questions"));
  for (const [type, part] of [["placement", "failure_study"], ["max_scale", "max_scale_study"], ["loss_over_time", "time_study"]]) {
    const wanted = [...metrics].some(one => asks[one] === type), fit = questions.filter(([, one]) => one?.type === type);
    only(type, wanted);
    only(part, wanted);
    if (wanted && fit.length > 1) set(type, (fit.find(([, one]) => one.failures) ?? fit[0])[0]);
    const failures = (questions.find(([name]) => name === draft.value(["study", type])) ?? fit[0])?.[1]?.failures;
    if (wanted && Array.isArray(failures) && failures.length > 1) set(part, failures[0]);
  }

  const [axis] = Object.keys(draft.value(["study", "baseline"]) ?? {}), recipe = draft.value(["recipe"]);
  if (!axis || !metrics.size || !Array.isArray(recipe) || !recipe.length) { only("shared_through", false); return; }
  const vars = axesOf(draft).find(one => one.name === axis)?.vars ?? [], names = recipe.map(one => stepOf(one).name);
  const first = Math.min(names.length, ...vars.flatMap(name => placesOf(draft, name)).map(path => path[0] === "recipe" ? path[1] : 0));
  let last = first - 1;
  while (last >= 0 && names.indexOf(names[last]) !== names.lastIndexOf(names[last])) last -= 1;
  const through = last < 0 ? "start" : names[last];
  if (draft.value(["study", "shared_through"]) !== through) draft.put(["study", "shared_through"], through);
}
