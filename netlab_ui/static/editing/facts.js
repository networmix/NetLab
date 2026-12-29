// A fact of some nodes, such as their AS number, written so that every other statement of the file keeps its reach. The
// network on the page is one variant of a study, and in another one a family can have more members, or none. So what
// a statement reaches is read from its address, and never from the nodes that are there now.
import { isMap } from "../editor-deps.js";
import { declare, parameterOf } from "./copies.js";
import { Draft } from "./draft.js";
import { pathInFile, pathOfPlace } from "./view.js";
import { flow, written } from "./yaml.js";

// Addresses ------------------------------------------------------------------------------------------------------

const steps = address => address.replace(/^\//, "").match(/(?:[^/[]|\[[^\]]*\])+/g) ?? [];
const indexed = address => address.includes("[");
/** The address of all members of the families that an address goes through. */
const familyOf = address => address.replace(/\[[^\]]*\]/g, "");

/** A step as its name and its indices, each { from, to } or a name. All members have no index. Null for any other form. */
function read(step) {
  const name = step.replace(/\[.*$/, ""), all = [...step.matchAll(/\[([^\]]*)\]/g)].map(one => one[1]);
  if (!name || /[*$]/.test(name)) return null;
  const index = all.every(one => one === "*") ? [] : all.map(one => {
    const [, from, to = from] = /^(\d+)(?:\.\.(\d+))?$/.exec(one) ?? [];
    return from ? { from: Number(from), to: Number(to) } : /[*$]|\.\.|^(group|position) \d/.test(one) ? null : one;
  });
  return index.includes(null) ? null : { name, index };
}
const show = ({ name, index }) => name + index.map(one => `[${typeof one === "string" ? one : one.from === one.to ? one.from : `${one.from}..${one.to}`}]`).join("");
const inside = (a, b) => typeof a === "string" || typeof b === "string" ? a === b : a.from >= b.from && a.to <= b.to;
const apart = (a, b) => typeof a === "string" || typeof b === "string" ? a !== b : a.to < b.from || b.to < a.from;

/**
 * What an address has in common with that of some nodes: null for nothing, or { within, whole, rest, both }. `within`
 * says that it reaches no other node. Otherwise `whole` is the family it reaches them through, `rest` lists the other
 * members of its ranges, and `both` is what the two have in common. Undefined for a form that this does not know.
 */
function common(address, nodes) {
  const all = steps(address), theirs = steps(nodes).map(read);
  if (all.length !== theirs.length) return null;
  const mine = all.map(read);
  if (mine.some((one, i) => one && one.name !== theirs[i].name)) return null;
  if (mine.includes(null)) return undefined;
  const now = [...mine], both = [], rest = [];
  let within = true;
  for (const [i, { name, index }] of mine.entries()) {
    const other = theirs[i].index;
    both.push(show({ name, index: index.length ? index : other }));
    if (!other.length) continue;
    if (!index.length) { within = false; continue; }
    if (index.length !== other.length) return undefined;
    if (index.some((one, n) => apart(one, other[n]))) return null;
    if (index.every((one, n) => inside(one, other[n]))) continue;
    if (index.length > 1) return undefined;
    const [{ from, to }] = index, [{ from: first, to: last }] = other;
    for (const [a, b] of [[from, first - 1], [last + 1, to]]) {
      if (a <= b) rest.push([...now.slice(0, i), { name, index: [{ from: a, to: b }] }, ...now.slice(i + 1)].map(show).join("/"));
    }
    now[i] = theirs[i];
    both[i] = show(theirs[i]);
  }
  return { within: within && !rest.length, whole: within ? null : now.map(show).join("/"), rest, both: both.join("/") };
}

// Statements -----------------------------------------------------------------------------------------------------

/** Where the network has, or can have, a record of its own for an address. It stands above a record of the family. */
const recordOf = address => ["network", ...steps(address).flatMap(step => ["nodes", step])];

/** The records of nodes at a path and in them, as [address, record]. */
function records(draft, path, above = "") {
  const walk = (nodes, before) => Object.entries(nodes ?? {}).flatMap(([name, one]) =>
    one && typeof one === "object" ? [[before + name, one], ...walk(one.nodes, `${before}${name}/`)] : []);
  return walk(draft.value([...path, "nodes"]), above);
}

/** Refuses an edit. `about` has the path of the statement in its way, or its line. */
class Refusal extends Error {
  constructor(reason, about) { super(reason); this.reason = reason; this.about = about; }
}
const lineOf = (draft, path) => { const pair = draft.pair(path); return pair?.value ? draft.lineOf(pair.value.range[0]) : lineOf(draft, path.slice(0, -1)); };

/** Writes a value and, on one line, the records on the way to it that are not there yet. */
function write(draft, path, text) {
  let known = path.length - 1;
  while (known > 1 && !draft.pair(path.slice(0, known))) known -= 1;
  const record = draft.pair(path.slice(0, known))?.value;
  if (record && record.value !== null && !isMap(record)) throw new Refusal("record", { path: path.slice(0, known) });
  if (known === path.length - 1) draft.set(path, text);
  else draft.add(path.slice(0, known), path[known], path.slice(known + 1).reduceRight((inner, key) => `{${written(key)}: ${inner}}`, text));
}

/** The names of a rule that gives nodes a fact by their addresses and has no other condition, or null. */
function namesOf(rule, fact) {
  if (!rule?.nodes || Object.keys(rule).length !== 2 || rule.set?.[fact] === undefined) return null;
  const names = [rule.nodes].flat();
  return names.every(name => typeof name === "string" && steps(name).every(read)) ? names : null;
}

/** Whether an address finds a node in every variant, or is refused where it does not. An empty family is neither. */
const sure = (draft, address) => steps(address).every((step, i, all) => {
  const record = indexed(step) ? {} : draft.value(recordOf(all.slice(0, i + 1).join("/")));
  return record && !record.expand && (record.count === undefined || Number.isInteger(record.count) && record.count > 0);
});

/**
 * Refuses the edit when a statement that it cannot change gives the nodes the fact: a line of another file, or a rule
 * that names them in another way than by plain addresses.
 */
function checkStatements(draft, view, targets, fact) {
  const home = draft.home(["rules"]) ?? ["rules"], plain = new Set(draft.rules.flatMap((rule, i) => namesOf(rule, fact) ? [[...home, i, "set", fact].join("\n")] : []));
  for (const target of targets) {
    for (const { id, fields } of view.nodes) {
      for (const place of common(target, id) && fields[fact]?.places || []) {
        const path = pathInFile(place), ours = place.source === view.source, rule = pathOfPlace(place)[0] === "rules";
        if (ours && (!rule || plain.has(path.join("\n")))) continue;
        // In a study no place has a line, so the text tells it.
        const pair = ours && draft.exact(path);
        throw new Refusal(rule ? "rule" : "record", { line: pair ? draft.lineOf(pair.value.range[0]) : place.line, file: ours ? null : place.source, nodes: target });
      }
    }
  }
}

/**
 * Takes nodes out of the rules that give them a fact. Nothing stands above a rule, but the record of a member stands
 * above that of its family, so what a rule says of the family moves there as it is written.
 */
function unlist(draft, targets, fact) {
  for (let i = draft.rules.length - 1; i >= 0; i -= 1) {
    const path = ["rules", i], names = namesOf(draft.rules[i], fact);
    if (!names) continue;
    const moved = new Set();
    let left = names;
    for (const target of targets) {
      left = left.flatMap(name => {
        const found = common(name, target);
        if (found === null) return [name];
        if (found === undefined) throw new Refusal("rule", { path, nodes: target });
        if (found.whole) moved.add(found.whole);
        return found.rest;
      });
    }
    if (left.length === names.length && left.every((name, n) => name === names[n])) continue;
    // A rule that finds nothing is an error, also in a variant in which its last families are empty.
    if (left.length && !left.some(name => sure(draft, name))) for (const name of left.splice(0)) moved.add(steps(name).map(read).map(show).join("/"));
    const said = draft.source(draft.pair([...path, "set", fact]).value), value = draft.rules[i].set[fact];
    for (const address of moved) {
      if (!draft.pair(recordOf(familyOf(steps(address)[0])))) throw new Refusal("rule", { path, nodes: address });
      if (!draft.pair([...recordOf(address), fact])) write(draft, [...recordOf(address), fact], said);
    }
    if (Object.keys(draft.rules[i].set).length > 1) {
      draft.remove([...path, "set", fact]);
      if (left.length) draft.insert(["rules"], i + 1, { nodes: left, set: { [fact]: value } });
    } else if (left.length) draft.put([...path, "nodes"], left);
    else draft.remove(path);
  }
}

/** Gives nodes that a record of the network describes their fact. `path` is that record, maybe in a blueprint. */
function state(draft, target, path, fact, text) {
  const own = [target];
  for (const [address, record] of records(draft, ["network"])) {
    if (record[fact] === undefined) continue;
    const found = common(address, target), at = [...recordOf(address), fact];
    if (found === null) continue;
    if (found === undefined) throw new Refusal("record", { path: at });
    if (found.within ? address !== target : found.rest.length) {
      const said = draft.source(draft.pair(at).value);
      draft.remove(at);
      if (found.within) continue;
      for (const one of [...found.rest, ...found.whole ? [found.whole] : []]) write(draft, [...recordOf(one), fact], said);
    }
    if (!found.within && found.both !== target) own.push(found.both);
  }
  if (path[0] !== "blueprints") { for (const one of own) write(draft, [...recordOf(one), fact], text); return; }

  const template = path.slice(0, 2), depth = path.length / 2 - 1, all = steps(target);
  const holder = all.slice(0, -depth).join("/"), inner = all.slice(-depth).join("/"), keys = [];
  const defaults = Object.keys(draft.value([...template, "params"]) ?? {}).filter(key => key.endsWith(`.${fact}`));
  const said = [
    ...records(draft, template).filter(([, record]) => record[fact] !== undefined).map(([address]) => address),
    ...defaults.map(key => key.slice(0, -fact.length - 1).replace(/\.(?![^[]*\])/g, "/")),
  ];
  for (const address of said) {
    const found = common(address, inner), at = [...template, ...steps(address).flatMap(step => ["nodes", step])];
    if (found === null) continue;
    if (found === undefined || found.rest.length) throw new Refusal("record", { path: at });
    // A copy cannot state again what its blueprint states, except for one member of a family there.
    if (!found.within) { if (found.both !== inner) own.push(`${holder}/${found.both}`); continue; }
    declare(draft, at, fact);
    keys.push(parameterOf(at, fact));
    if (address === inner) own.shift();
  }
  for (const [address, { params }] of records(draft, ["network"])) {
    const found = address !== holder && params && common(address, holder);
    if (found?.within) for (const key of keys) draft.remove([...recordOf(address), "params", key]);
  }
  for (const key of keys) write(draft, [...recordOf(holder), "params", key], text);
  for (const one of own) write(draft, [...recordOf(one), fact], text);
}

/**
 * Nodes by the addresses of their families where all members are among them and the file writes the number of the
 * members, so that no variant has others.
 */
function byFamily(draft, view, addresses) {
  const paths = new Map([...view.nodes, ...view.holders].map(one => [one.id, one.path]));
  let all = [...new Set(addresses)].map(address => ({ address, id: address }));
  for (let up = 0; up < Math.max(0, ...all.map(one => steps(one.id).length)); up += 1) {
    const groups = Map.groupBy(all, ({ address, id }) => {
      const names = steps(address), at = names.length - 1 - up;
      return at >= 0 && paths.has(id) && /^[^[]+\[\d+\]$/.test(names[at]) ? names.with(at, familyOf(names[at])).join("/") : null;
    });
    all = [...groups].flatMap(([family, some]) => {
      if (family === null) return some;
      const [{ id }] = some, path = paths.get(steps(id).slice(0, steps(id).length - up).join("/"));
      return path && draft.value([...path, "count"]) === some.length ? [{ address: family, id }] : some;
    });
  }
  return all.map(one => one.address);
}

/**
 * The addresses that a mark of the drawing stands for: a member or a whole family, as its name says. In a place that
 * is a family only if all of it stands together, whatever the number of its members is.
 */
export function addressesOf(draft, { path, nodes }) {
  const named = path.filter(step => step.kind === "node").map(step => step.name), together = new Map();
  return [...new Set(nodes.map(({ id, trail }) => {
    const names = id.split("/"), head = names.length - trail.length + path.length;
    const address = names.map((name, i) => i < head ? named[i - head + named.length] ?? name : familyOf(name)).join("/");
    if (named.length === path.length || address === id) return address;
    if (!together.has(address)) together.set(address, standsTogether(draft, address));
    return together.get(address) ? address : id;
  }))];
}

/** Whether all that an address reaches stands at one place, because the record of the family or a holder says so. */
function standsTogether(draft, address) {
  const names = steps(address), above = names.map((_, i) => names.slice(0, i + 1).join("/"));
  const placed = records(draft, ["network"]).filter(([, record]) => record.location !== undefined);
  const holds = ([one, { location }]) => typeof location === "string" && !location.includes("$") && above.some(up => one === up || one === familyOf(up));
  return placed.some(holds) && placed.every(one => holds(one) || above.every(up => common(one[0], up) === null));
}

/**
 * Gives nodes a fact. `nodes` are addresses, each of one node or of all members of a family. Returns nothing, or
 * { reason, about } when the file says it in a way that this cannot change without reaching other nodes: then the
 * draft is of no use.
 */
export function giveFact(draft, { view, nodes, fact, value }) {
  const targets = byFamily(draft, view, nodes), text = String(value), listed = [], before = new Draft(draft.text);
  try {
    checkStatements(draft, view, targets, fact);
    unlist(draft, targets, fact);
    for (const target of targets) {
      const paths = new Map(view.nodes.filter(node => common(target, node.id)).map(({ path }) => [String(path), path]));
      const known = [...paths.values()].filter(path => path && path[0] !== "rules" && draft.pair(path));
      if (known.length) for (const path of known) state(draft, target, path, fact, text); else listed.push(target);
    }
  } catch (error) {
    if (!(error instanceof Refusal)) throw error;
    const { path, ...about } = error.about;
    return { reason: error.reason, about: path ? { ...about, line: lineOf(before, path) } : about };
  }
  if (!listed.length) return null;
  // No record of the file describes these nodes, so a rule does. One rule has all nodes with the same value.
  const at = draft.rules.findIndex(rule => Object.keys(rule?.set ?? {}).length === 1 && rule.set[fact] === value && namesOf(rule, fact));
  if (at < 0) draft.addRule(`{nodes: ${flow(listed)}, set: {${fact}: ${text}}}`);
  else draft.put(["rules", at, "nodes"], [...namesOf(draft.rules[at], fact), ...listed]);
  return null;
}
