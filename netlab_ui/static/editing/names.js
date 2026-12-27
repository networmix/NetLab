// Which record of a model each name in its text stands for. A node and a place can share one name, so a name is
// followed the way NetLab-Model reads an address: from the holder of the record in which it stands.
import { tupleKey } from "../identity.js";
import { isMap, isScalar, isSeq } from "../editor-deps.js";

// What a bare name in a field stands for. The ends of a link are nodes, and those of a cable are places.
const kinds = {
  nodes: "nodes", source: "nodes", destination: "nodes", from: "nodes", igp_domain: "nodes", bgp_edge: "nodes",
  links: "links", link: "links", exclude: "links",
  physical: "physical", location: "physical", segments: "physical", via: "physical", carriers: "physical",
  domains: "domains", demands: "demands", failures: "failures", questions: "questions",
  maintenance: "maintenance", campaigns: "campaigns", gate: "gate", blueprint: "blueprints",
  component: "components", default_optic: "components",
};
const inStudy = {
  placement: "questions", max_scale: "questions", time: "questions", failure_study: "failures",
  max_scale_study: "failures", time_study: "failures", campaign: "campaigns", maintenance_plan: "maintenance",
  health_policy: "health",
};
const byEnd = new Set(["capacity", "metric", "delay", "hardware"]);  // Fields of a link with a value for each end.
const notNames = new Set(["component", "count", "default_optic"]);
const parts = ["platforms", "optics", "fabric_optics"];  // What the equipment step of a recipe takes from components.
const sections = new Set([
  "physical", "domains", "demands", "failures", "questions", "maintenance", "campaigns", "health", "components",
  "blueprints",
]);

const field = pair => String(pair.key?.value ?? "");
/** The name of a record without the numbers of its members. */
export const base = step => /^[^[]*/.exec(step)[0];
/** The steps of an address and the "/" between them. A step can have "/" only between its brackets. */
const stepsOf = address => address.match(/(?:[^/[]|\[[^\]]*\])+|\//g) ?? [];
/** One text for the place of a record in the model, whatever step of a recipe adds it. */
export const keyOf = path => tupleKey(path.map(step => base(String(step))));

/** The records that the text of a model declares, and every name in it that stands for one. */
export function readNames(draft) {
  const records = new Map(), names = [], found = new Map();

  // A record: its key, name and address, its kind, the record that holds it, its places in the file, its blueprint and
  // the records inside it by kind and name. One family can have several places, such as leaf and leaf[1].
  function declare(node, model, at, kind, holder) {
    const key = keyOf(model), old = records.get(key);
    const name = base(String(model.at(-1) ?? "")), address = holder?.address ? `${holder.address}/${name}` : name;
    const record = old ?? { key, name, address, kind, holder, places: [], own: {} };
    if (at) record.places.push(at);
    records.set(key, record);
    if (holder && !old) (holder.own[kind] ??= new Map()).set(record.name, record);
    if (!isMap(node)) return record;
    for (const pair of node.items) {
      const inside = field(pair);
      if (inside === "blueprint" && isScalar(pair.value)) record.blueprint = String(pair.value.value);
      if (!isMap(pair.value) || !holds(kind, inside, pair.value)) continue;
      for (const one of pair.value.items) {
        declare(one.value, [...model, inside, field(one)], [...at, inside, field(one)], inside, record);
      }
    }
    return record;
  }

  const root = declare(null, [], null, "root"), network = declare(null, ["network"], null, "root");
  network.address = "";
  const homes = [[], ...draft.homes];
  for (const home of homes) {
    const top = home.length ? draft.exact(home)?.value : draft.tree.contents;
    if (!isMap(top)) continue;
    for (const { key, value } of top.items) {
      const section = String(key?.value);
      if (!isMap(value)) continue;
      if (section === "network") {
        for (const pair of value.items) {
          const kind = field(pair);
          if (["nodes", "links"].includes(kind) && isMap(pair.value)) {
            for (const one of pair.value.items) {
              const path = ["network", kind, field(one)];
              declare(one.value, path, [...home, ...path], kind, network);
            }
          }
        }
      } else if (sections.has(section)) {
        for (const one of value.items) {
          const path = [section, field(one)];
          declare(one.value, path, [...home, ...path], section, root);
        }
      }
    }
  }

  /** The records that a holder has: its own, and those of its blueprint. */
  function inner(holder, kind) {
    const from = holder.blueprint && root.own.blueprints?.get(holder.blueprint);
    return [...holder.own[kind]?.values() ?? [], ...from ? from.own[kind]?.values() ?? [] : []];
  }
  function deep(chain, kind, all = []) {
    all.push(chain);
    for (const one of inner(chain.at(-1), kind)) if (!chain.includes(one)) deep([...chain, one], kind, all);
    return all;
  }

  /** The records that an address names, each with its holders, and what each step of the address names. */
  function follow(address, kind, holder) {
    const key = tupleKey([kind, holder.key, address]);
    if (found.has(key)) return found.get(key);
    const taken = stepsOf(address), top = kind === "nodes" || kind === "links" ? network : root, said = [];
    let chains = [[taken[0] === "/" ? top : holder]], offset = 0;
    for (const [i, step] of taken.entries()) {
      if (step !== "/") {
        const last = i === taken.length - 1, any = /^\*\*?$/.test(step), holders = kind === "links" ? "nodes" : kind;
        const tree = last ? kind : holders;
        const from = step === "**" ? chains.flatMap(chain => deep(chain, holders)) : chains;
        if (step === "**" && !last) chains = from;
        else {
          chains = from.flatMap(chain => inner(chain.at(-1), tree)
            .filter(one => any || one.name === base(step)).map(one => [...chain, one]));
          said.push({ offset, length: base(step).length, any, records: new Set(chains.map(chain => chain.at(-1))) });
        }
      }
      offset += step.length;
    }
    const result = { steps: said, chains, all: said.length > 0 && said.every(one => one.any) };
    found.set(key, result);
    return result;
  }

  // The values that a variable can have. One of the study has several, and `sure` says that there is only one.
  function valuesOf(variable) {
    const all = [], visit = node => {
      if (isScalar(node)) all.push(node);
      else if (isSeq(node)) node.items.forEach(visit);
      else if (isMap(node)) for (const pair of node.items) visit(pair.value);
    };
    visit(draft.exact(["vars", variable])?.value);
    const axes = draft.exact(["study", "vars"])?.value;
    if (isMap(axes)) {
      for (const { key, value: axis } of axes.items) {
        if (String(key.value) === variable && isSeq(axis)) visit(axis);
        else if (isMap(axis)) {
          for (const option of axis.items) if (isMap(option.value)) visit(option.value.get(variable, true));
        }
      }
    }
    return all.map(node => ({ node, sure: all.length === 1 }));
  }

  // Names. `from` says where they are looked up, and `owner` is the record that states them. The `node` of a name
  // that a variable stands for is the value of the variable, and `use` is where the record reads the variable.
  function say(node, path, kind, from, owner, isKey = false) {
    const address = String(node?.value ?? "");
    if (!node?.range || !address) return;
    if (address[0] === "$") {
      for (const one of valuesOf(address.slice(1))) {
        const known = typeof one.node.value === "string" && one.node.value[0] !== "$";
        if (known) put(one.node, path, kind, from, owner, isKey, one.sure, node);
      }
    } else put(node, path, kind, from, owner, isKey, true);
  }
  function put(node, path, kind, from, owner, isKey, sure, use = null) {
    const address = String(node.value), inNetwork = kind === "nodes" || kind === "links";
    const holder = (inNetwork ? from.network : kind === "physical" ? from.physical : root) ?? root;
    let found = follow(address, kind === "gate" ? "questions" : kind, holder);
    if (kind === "gate" && !found.chains.length) found = follow(address, "health", root);
    names.push({ node, path, kind, address, owner, isKey, sure, use, ...found });
  }
  function value(node, path, kind, from, owner, physical = false) {
    if (isScalar(node)) {
      if (kind && typeof node.value === "string") say(node, path, kind, from, owner);
    } else if (isSeq(node)) node.items.forEach((one, i) => value(one, [...path, i], kind, from, owner, physical));
    else if (isMap(node)) {
      const place = physical || node.items.some(one => field(one) === "physical");
      for (const pair of node.items) facet(pair, [...path, field(pair)], kind, from, owner, place);
    }
  }
  function facet(pair, path, kind, from, owner, physical) {
    const name = path.at(-1), study = path[0] === "study";
    if (/^attrs(\.|$)/.test(name)) return;
    const keys = isMap(pair.value) ? keysOf(name) : null;
    if (keys) {
      for (const one of pair.value.items) {
        if (!notNames.has(field(one))) say(one.key, [...path, field(one)], keys, from, owner, true);
      }
    }
    let next = kinds[name] ?? null;
    if (study) next = path.length === 2 ? inStudy[name] ?? null : null;
    else if (name === "ends") next = physical ? "physical" : "nodes";
    else if (name === "scale") next = owner.kind === "questions" ? "questions" : null;
    else if (name === "from" && path.at(-2) === "forwarding") next = "questions";
    else if (name === "not" || name === "contains") next = kind;
    value(pair.value, path, keys ? null : next, from, owner, physical);
  }

  /** Reads what a record states. The records inside it are read by themselves. */
  function body(node, path, record, from) {
    if (!isMap(node)) return;
    const stone = record.kind === "physical";
    for (const pair of node.items) {
      const name = field(pair), at = [...path, name];
      if (isMap(pair.value) && holds(record.kind, name, pair.value)) continue;
      if (name === "params" && isMap(pair.value)) {
        for (const one of pair.value.items) param(one, [...at, field(one)], record);
      } else if (stone && isMap(pair.value) && name === "ends") value(pair.value, at, "physical", from, record, true);
      else facet(pair, at, null, from, record, stone);
    }
  }
  /** A parameter is named after the record whose field it fills, as in leaf.count. */
  function param(pair, path, record) {
    const holder = record.kind === "blueprints" ? record : root.own.blueprints?.get(record.blueprint);
    const name = field(pair), dot = name.indexOf(".");
    if (!holder || dot < 1) return;
    const fits = ["nodes", "links", "physical"].flatMap(kind => holder.own[kind]?.get(name.slice(0, dot)) ?? []);
    if (!fits.length) return;
    names.push({
      node: pair.key, path, kind: "params", address: name, owner: record, isKey: true, sure: true, use: null, all: false,
      steps: [{ offset: 0, length: dot, any: false, records: new Set(fits) }], chains: fits.map(one => [one]),
    });
  }

  for (const record of records.values()) {
    // A name in a record of a tree is looked up among the records beside it.
    let beside = record.holder;
    while (beside?.kind === "links") beside = beside.holder;
    const from = {
      network: ["nodes", "links"].includes(record.kind) ? beside : network,
      physical: record.kind === "physical" ? record.holder : root, root,
    };
    for (const path of record.places) body(draft.exact(path)?.value, path, record, from);
  }
  for (const home of homes) {
    const rules = draft.exact([...home, "rules"])?.value;
    if (isSeq(rules)) {
      rules.items.forEach((rule, i) => {
        const path = [...home, "rules", i];
        value(rule, path, null, { network, physical: root, root }, { kind: "rules", places: [path] });
      });
    }
  }
  const steps = draft.exact(["recipe"])?.value;
  if (isSeq(steps)) {
    steps.items.forEach((step, i) => {
      for (const part of parts) {
        const path = ["recipe", i, "equipment", part], given = draft.exact(path)?.value;
        if (!isMap(given)) continue;
        const owner = { kind: "recipe", places: [path] };
        for (const pair of given.items) value(pair.value, [...path, field(pair)], "components", { root }, owner);
      }
    });
  }
  value(draft.exact(["study"])?.value, ["study"], null, { root }, { kind: "study", places: [["study"]] });
  return { records, names, record: path => records.get(keyOf(path)) ?? null };
}

/** Every place in the text that reads a variable, also inside a longer value. */
export function uses(draft, variable) {
  const found = [], visit = node => {
    if (isScalar(node)) {
      const read = typeof node.value === "string" ? node.value.match(/\$[\w-]+/g) ?? [] : [];
      if (read.includes(variable)) found.push(node);
    } else for (const one of node?.items ?? []) if (one?.key) { visit(one.key); visit(one.value); } else visit(one);
  };
  visit(draft.tree.contents);
  return found;
}

/** What the keys of a map in a field name, or null. */
function keysOf(name) {
  if (byEnd.has(name)) return "nodes";
  if (name === "via" || name === "carriers") return "physical";
  return name === "maintenance" || name === "campaigns" ? name : null;
}

/** Tells the records inside a record from a selection under the same key, as in {links: {links: '**', match: …}}. */
function holds(kind, name, node) {
  if (kind === "nodes") return ["nodes", "links"].includes(name);
  if (kind === "blueprints") return ["nodes", "links", "physical"].includes(name);
  if (kind !== name) return false;
  if (kind === "physical" || kind === "links") return true;
  return node.items.every(one => isMap(one.value) && field(one) !== "match" && field(one) !== name);
}
