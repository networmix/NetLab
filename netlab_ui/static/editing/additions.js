// What a new part of a model says before a person fills it in, for every way to add one from the outline.
import { anyOne, needDomain, newDomain } from "./changes.js";
import { free } from "./draft.js";
import { recordsOf } from "./records.js";

const single = all => new Set(all).size === 1 ? all[0] : null;
/** The set that all demands of the network belong to, or null if there are several. */
const demandSet = view => single(view.demands.map(one => one.name.split("/")[0]));
/** The newest failures of a file that a question can name, or none. */
export const newestFailures = draft => recordsOf(draft, "failures").filter(one => one.name).at(-1) ?? {};

/** A new part takes the seeds of the comparison when it has them, so that every run draws failures of its own. */
export function seedOf(draft) {
  return Array.isArray(draft.value(["study", "vars", "seed"])) ? "$seed" : 1;
}

/** What a field that names failures can have: the records of the file, and what NetLab calls the members of families. */
export const failureNames = (draft, view) => [...new Set([
  ...recordsOf(draft, "failures").flatMap(one => one.name ?? []),
  ...view.failures.filter(name => name.includes("[") && !view.failures.some(other => other.startsWith(`${name}/`))),
])];

/** Adds an entry to a section under the name `wanted`, or with a number if that is taken. Returns its name. */
export function addEntry(draft, section, wanted, value) {
  const name = free(wanted, new Set(Object.keys(draft.section(section))));
  if (section === "demands" || section === "questions") needDomain(draft);
  draft.put([section, name], value);
  return name;
}

export const addDomain = draft => addEntry(draft, "domains", "net", newDomain);

/** Traffic between all nodes, or between the first two. */
export function addDemand(draft, view, all) {
  if (all) {
    return addEntry(draft, "demands", "all-pairs", { source: "**", destination: "**", rate: 1, mode: "pairwise" });
  }
  const [a, b] = view.nodes;
  return addEntry(draft, "demands", "demand", { source: a?.id ?? "", destination: b?.id ?? "", rate: 1 });
}

/** A failure of any one element: "link", "node", "cable" or "place". Or a "mix" of kinds with their shares. */
export function addFailure(draft, view, kind) {
  if (kind === "mix") {
    const modes = ["link", "node"].map(one => ({ weight: 50, failures: [anyOne(one)] }));
    return addEntry(draft, "failures", "mix", { modes });
  }
  const cables = { kind: single(view.cables.map(one => one.kind)), names: view.cables.map(one => one.id) };
  const places = view.places.every(one => one.lat != null) ? null : view.places.map(one => one.id);
  return addEntry(draft, "failures", `one-${kind}`, anyOne(kind, { cables, places }));
}

const called = { placement: "lost-traffic", max_scale: "growth", max_flow: "max-flow", loss_over_time: "time" };

/** A question about the newest failures of the file, if it has any. */
export function addQuestion(draft, view, type) {
  const demands = demandSet(view) ?? "**", { name: failures, value } = newestFailures(draft);
  const growth = recordsOf(draft, "questions").find(one => one.name && one.value?.type === "max_scale")?.name;
  const question = { type };
  if (type === "max_flow") {
    const [a, b] = view.nodes;
    Object.assign(question, { source: a?.id ?? "", destination: b?.id ?? "", mode: "combine" });
  } else question.demands = demands;
  if (type === "max_scale") question.resolution = 0.01;
  if (failures && (type === "placement" || type === "loss_over_time")) question.failures = failures;
  if (type === "placement" && growth) question.scale = growth;
  if (type === "placement" && value?.modes) Object.assign(question, { iterations: 1000, seed: seedOf(draft) });
  if (type === "loss_over_time") question.horizon = 60;
  return addEntry(draft, "questions", called[type], question);
}

/** Adds an entry to one of the other sections. */
export function addOther(draft, view, section) {
  const start = {
    components: ["Router", { capex: 0, power: 0, attrs: { capacity: 0, ports: 0 } }],
    blueprints: ["Site", { nodes: { core: {} } }],
    maintenance: ["work", { select: { nodes: view.nodes[0]?.id ?? "**" }, duration: 60 }],
    campaigns: ["upgrade", {}], health: ["policy", {}], vars: ["value1", 1],
  };
  return addEntry(draft, section, ...start[section]);
}

/** Adds a rule and returns its number in the list. */
export function addRule(draft) {
  const at = draft.rules.length;
  draft.insert(["rules"], at, { nodes: "**", set: { "attrs.name": "value" } });
  return at;
}

/**
 * Puts a step in the recipe, in the usual order of `steps`: before the steps that need it and before the parts
 * that a person added by hand. Returns its number. `files` are the data files of the folder, and `sites` says
 * what the steps so far have made.
 */
export function addStep(draft, view, { spec, steps, files = [], sites = {}, own = null }) {
  const recipe = draft.value(["recipe"]) ?? [], values = structuredClone(spec.start ?? {});
  for (const field of spec.fields.filter(one => one.types.includes("file") && one.needed)) {
    const fits = files.filter(file => file.name !== own && (field.named ?? /\.(json|ya?ml)$/).test(file.name));
    if (fits.length === 1) values[field.name] = fits[0].name;
  }
  if (values.seed !== undefined) values.seed = seedOf(draft);
  if (typeof values.dc_power === "string") {  // Power for each data centre, written as "each: 20".
    const power = Number(values.dc_power.split(":")[1]);
    values.dc_power = Object.fromEntries((sites.dcs ?? []).map(name => [name, power]));
  }
  // Variants with different roles leave some of the equipment unused.
  if (spec.name === "equipment" && recipe.some(one => /^\$/.test(one.wiring?.pop))) values.unused_names = "allow";
  const matrix = spec.name === "sizing" ? demandSet(view) : null;
  if (matrix && matrix !== "default") values.matrix = matrix;
  const order = steps.map(one => one.name), rank = order.indexOf(spec.name);
  const next = recipe.findIndex(one => order.indexOf(Object.keys(one)[0]) > rank), at = next < 0 ? recipe.length : next;
  draft.insert(["recipe"], at, { [spec.name]: values });
  // A geography step has places and no routers. Add routing only once the recipe creates sites.
  if (spec.name === "sites" && !draft.value(["network"]) && !recipe.some(one => one?.sites)) needDomain(draft);
  return at;
}
