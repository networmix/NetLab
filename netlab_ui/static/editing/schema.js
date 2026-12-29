// The fields that a model can have, from the description that NetLab-Model gives of its language. This module adds only
// which fields a panel shows first, and the names that the pages use for some of them.
const kinds = {
  nodes: "node", links: "link", physical: "physical", domains: "domain", demands: "demand", failures: "failure",
  questions: "question", components: "component", units: "units", maintenance: "maintenance", health: "health",
  campaigns: "campaign", rules: "rule", blueprints: "blueprint", results: "result",
};
/** What a section of a model has, such as "demand" for `demands`. */
export const kindOf = section => kinds[section] ?? null;

/** The fields that are always on the screen. The others are one search away. */
const usual = {
  node: ["location", "asn", "ebgp_export", "allowas_in"], link: ["ends", "capacity", "delay", "metric"], physical: ["ends", "length"],
  domain: ["nodes", "forwarding"], forwarding: ["routing", "admission", "allocation", "source_allocation"],
  demand: ["source", "destination", "rate", "mode", "priority"], component: ["capex", "power", "power_max"], units: ["rate", "length", "time"],
  maintenance: ["select", "duration"], campaign: ["select", "set", "start", "stages"], health: ["nodes", "links", "require"],
  failure: ["nodes", "links", "physical", "domains", "match", "any"], rule: ["nodes", "links", "match", "set"],
  placement: ["type", "demands", "failures", "iterations", "seed", "scale"], max_scale: ["type", "demands", "resolution", "failures"],
  max_flow: ["type", "source", "destination", "mode", "failures"], loss_over_time: ["type", "demands", "failures", "horizon", "iterations", "seed"],
};
const labels = {
  asn: "AS number", ebgp_export: "eBGP export", allowas_in: "Allowas-in", capex: "Cost", capex_per_length: "Cost per length", power: "Power, typical", power_max: "Power, maximum", count: "Copies", params: "Parameters", match: "Only where", transit: "Transit traffic",
  resolution: "Step", horizon: "Simulated time", max_loss: "Largest loss", max_loss_ratio: "Largest loss, share", max_excused: "Largest excused loss", max_utilization: "Highest link utilization", max_delay: "Largest delay",
  any: "How many at once", physical: "Cables and places", attrs: "Attributes", rate: "Rate",
};
// A name that another kind of record uses otherwise.
const special = {
  link: { via: "Cable" }, campaign: { via: "Cable" }, health: { for: "Unhealthy for" },
  question: { at: "At time", iterations: "Random cases", seed: "Random seed", scale: "Traffic scale", up_to: "Search up to" }, demand: { scale: "Traffic scale" },
  failure: { from: "From node", expand_groups: "Whole groups fail", modes: "Kinds of failure", probability: "Chance of each", weight_by: "Chance in proportion to" },
};
const variable = value => typeof value === "string" && value.startsWith("$");

/** Reads the list that NetLab-Model gives: each field with its dotted path, `*` for a key of a map, and `[]` for an entry of a list. */
export function readFields(list) {
  const root = { fields: new Map() };
  const under = (node, step) => { if (!node.fields.has(step)) node.fields.set(step, { name: step, fields: new Map() }); return node.fields.get(step); };
  for (const { path, label, types, allowed, unit, default: standard, unwritten, question_types: questions, description } of list) {
    const steps = path.split("."), node = steps.reduce(under, root);
    // What is not scaled is taken once.
    Object.assign(node, { label: steps.length === 2 && special[steps[0]]?.[steps[1]] || (labels[node.name] ?? label), types, allowed, unit, standard: standard ?? (unwritten === "no scaling" ? "1" : standard), without: unwritten, needed: unwritten === "refused", questions, about: description });
  }
  const kind = name => root.fields.get(name)?.fields ?? new Map(), shared = kind("generic");

  /** Shows the usual fields of a record first and in their order. */
  function ordered(all, shown) {
    const place = one => shown.includes(one.name) ? shown.indexOf(one.name) : shown.length;
    return all.map(one => ({ ...one, common: shown.includes(one.name) || one.needed })).sort((a, b) => place(a) - place(b));
  }

  return {
    /** The fields of a record. Those of a question depend on its type. */
    fieldsOf(name, value) {
      const own = [...kind(name).values()], held = new Set(Object.keys(kinds)), type = name === "question" ? value?.type : null;
      const more = [...shared.values()].filter(one => name !== "units" && !kind(name).has(one.name));
      // What a holder holds are records of their own.
      const all = [...own, ...more].filter(one => !(one.types.includes("map") && held.has(one.name) && name !== "rule"));
      const asked = type && !variable(type) ? all.filter(one => !one.questions.length || one.questions.includes(type)) : all;
      return ordered(asked, usual[type] ?? usual[name] ?? []);
    },
    /** The fields of a record inside a record, such as the forwarding of a domain. */
    inside: node => ordered([...node.fields.values()].filter(one => !["*", "[]"].includes(one.name)), usual[node.name] ?? []),
    /** The description of the field at a path of the model, or null. */
    specOf(path) {
      let rest = path[0] === "network" ? path.slice(1) : path, name = kinds[rest[0]];
      if (!name) return null;
      rest = rest.slice(name === "units" ? 1 : 2);
      while (kinds[rest[0]] && rest.length > 2 && kind(name).get(rest[0])?.types.includes("map")) { name = kinds[rest[0]]; rest = rest.slice(2); }
      let node = { fields: new Map([...shared, ...kind(name)]) };
      for (const step of rest) {
        node = node.fields.get(String(step)) ?? node.fields.get(/^\d+$/.test(String(step)) ? "[]" : "*");
        if (!node) return null;
      }
      return node;
    },
  };
}

let loading;
/** Reads the description once. */
export const loadFields = () => loading ??= fetch("/netlab/fields.json").then(answer => answer.json()).then(readFields)
  .catch(error => { loading = undefined; throw error; });
