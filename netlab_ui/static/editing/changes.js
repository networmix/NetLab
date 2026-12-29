// The changes that the drawing and its forms make. Each takes a Draft and what the person chose, and several of
// them on one draft are one change of the file.
import { tupleKey } from "../identity.js";
import { declare, parameterOf } from "./copies.js";
import { free } from "./draft.js";
import { flow, number, written } from "./yaml.js";

const spot = value => number(Number(value).toFixed(4));
const unused = (draft, section, name) => free(name, new Set(Object.keys(draft.section(section))));
const list = names => `[${names.map(written).join(", ")}]`;

// Rules ----------------------------------------------------------------------------------------------------------

// A fact for all nodes or all links is one rule. A second rule may not state it again, so the old one changes.
const everywhere = (draft, kind, field) => draft.rules.findIndex(rule =>
  rule[kind] === "**" && Object.keys(rule).length === 2 && rule.set && field in rule.set);

function state(draft, kind, facts, times = {}) {
  const fresh = new Map(), add = (who, fact) => fresh.set(who, [...fresh.get(who) ?? [], fact]);
  for (const [field, value] of Object.entries(facts)) {
    const where = times[field], fact = `${field}: ${value}`;
    if (where?.stated.length) {
      restate(draft, where, String(value), field === "switchover");
      if (where.without.length) add(list(where.without), fact);
      continue;
    }
    const at = everywhere(draft, kind, field);
    if (at < 0) add("'**'", fact); else draft.set(["rules", at, "set", field], String(value));
  }
  for (const [who, said] of fresh) draft.addLastRule(`{${kind}: ${who}, set: {${said.join(", ")}}}`);
}

/**
 * The most common value of a field with its statements, and the other values. Statements about one object have to
 * agree, so they change together. Without a value at most objects, all values are exceptions.
 */
export function common({ stated, without }) {
  if (!stated.length || without.length > stated[0].count) return { paths: [], others: stated };
  const key = path => path.join("\n"), group = new Set([stated[0]]);
  const paths = new Map(stated[0].paths.map(path => [key(path), path]));
  for (let size = 0; size !== paths.size;) {
    size = paths.size;
    for (const one of stated) {
      if (!one.paths.some(path => paths.has(key(path)))) continue;
      group.add(one);
      for (const path of one.paths) paths.set(key(path), path);
    }
  }
  return { value: stated[0].value, paths: [...paths.values()], files: [...new Set([...group].flatMap(one => one.files ?? []))], others: stated.filter(one => !group.has(one)) };
}

/**
 * Writes a value over the most common one. Objects with another value of their own keep it. The same value is not
 * written again, because the file may have an expression there.
 */
function restate(draft, where, value, all = false) {
  const other = one => String(one.value) !== value && Number(one.value) !== Number(value), most = common(where);
  const paths = all ? where.stated.filter(other).flatMap(one => one.paths) : other(most) ? most.paths : [];
  for (const path of paths) if (draft.pair(path)) draft.set(path, value);
}

/** The addresses in a rule that gives nodes this fact and has no other condition, or null. */
function giving(rule, fact) {
  if (!rule?.nodes || Object.keys(rule).length !== 2 || rule.set?.[fact] === undefined) return null;
  const names = [rule.nodes].flat();
  return names.every(name => typeof name === "string") ? names : null;
}
/** The same for a rule that only lists single nodes with this fact. */
const listing = (rule, fact) =>
  Object.keys(rule?.set ?? {}).length === 1 && giving(rule, fact)?.every(name => !/[*]|\.\./.test(name));

const steps = address => address.replace(/^\//, "").match(/(?:[^/[]|\[[^\]]*\])+/g) ?? [];

/** Tells whether an address of a rule means a node: by its name, its family, its number in a range or its holder. */
function means(address, id) {
  const fits = (step, own) => {
    const [, name, index] = /^([^[]*)(.*)$/.exec(step), range = /^\[(\d+)\.\.(\d+)\]$/.exec(index);
    if (name !== "*" && name !== own.replace(/\[.*$/, "")) return false;
    const number = Number(/\[(\d+)\]$/.exec(own)?.[1]);
    if (range) return number >= Number(range[1]) && number <= Number(range[2]);
    return !index || index === "[*]" || step === own;
  };
  const walk = ([step, ...rest], [own, ...inner]) => {
    if (step === undefined) return true;
    if (step === "**" && !rest.length) return true;
    if (own === undefined) return false;
    if (step === "**") return walk(rest, [own, ...inner]) || walk([step, ...rest], inner);
    return fits(step, own) && walk(rest, inner);
  };
  return walk(steps(address), steps(id));
}

const indexed = address => address.includes("[");
/** The address of all members of the families that an address goes through. */
const familyOf = address => address.replace(/\[[^\]]*\]/g, "");
/** Where the network has, or can have, a record of its own for an address. It stands above a record of the family. */
const recordOf = address => ["network", ...steps(address).flatMap(step => ["nodes", step])];

/** Writes a value and, on one line, the records on the way to it that are not there yet. */
function write(draft, path, text) {
  let known = path.length - 1;
  while (known > 1 && !draft.pair(path.slice(0, known))) known -= 1;
  if (known === path.length - 1) draft.set(path, text);
  else draft.add(path.slice(0, known), path[known], path.slice(known + 1).reduceRight((inner, key) => `{${written(key)}: ${inner}}`, text));
}

/** The records of the network, by name, by family or by a range, that describe a node. */
const recordsAbout = (draft, id) => steps(id).reduce((homes, step) => homes.flatMap(home =>
  Object.keys(draft.value([...home, "nodes"]) ?? {}).filter(name => means(name, step)).map(name => [...home, "nodes", name])), [["network"]]);

/**
 * Takes nodes out of the rules that give them this fact. The other nodes of a rule keep theirs as the rule writes it,
 * and so does a family of which the rule names all members, whatever their number is.
 */
function unlist(draft, view, ids, fact) {
  for (let i = draft.rules.length - 1; i >= 0; i -= 1) {
    const rule = draft.rules[i], names = giving(rule, fact) ?? [];
    const chosen = names.map(name => view.nodes.map(node => node.id).filter(id => means(name, id)));
    const loses = all => all.some(id => ids.has(id)), others = all => all.filter(id => !ids.has(id));
    if (!chosen.some(loses)) continue;
    // A name that means none of these nodes stays, and a pattern becomes the families and nodes that it still means.
    const left = [...new Set(names.flatMap((name, n) => {
      if (!loses(chosen[n])) return [name];
      if (indexed(name.replaceAll("[*]", ""))) return others(chosen[n]);
      return [...Map.groupBy(chosen[n], familyOf)].flatMap(([family, all]) => {
        if (!loses(all)) return [family];
        const rest = others(all), home = recordOf(family);
        if (!rest.length || !draft.pair(home.slice(0, 3))) return rest;
        // Nothing stands above a rule, but the record of a member stands above that of its family.
        if (!draft.pair([...home, fact])) write(draft, [...home, fact], flow(rule.set[fact]));
        return [];
      });
    }))];
    if (Object.keys(rule.set).length > 1) {
      draft.remove(["rules", i, "set", fact]);
      if (left.length) draft.insert(["rules"], i + 1, { nodes: left, set: { [fact]: rule.set[fact] } });
    } else if (left.length) draft.put(["rules", i, "nodes"], left);
    else draft.remove(["rules", i]);
  }
}

/**
 * Takes a fact of nodes out of the records that name them or a range with them, so that a record of their own can
 * state it, and out of those of their family too with `families`. The record at `kept` keeps it. The other nodes of a
 * range get it as the range writes it.
 */
function unstate(draft, view, { chosen, ids, fact, kept, families = false }) {
  const paths = chosen.flatMap(node => recordsAbout(draft, node.id)).filter(path => draft.pair([...path, fact])?.value);
  for (const path of new Map(paths.map(path => [tupleKey(path), path])).values()) {
    const address = path.filter((_, n) => n && n % 2 === 0).join("/");
    if (!indexed(address) && !families || kept && tupleKey(path) === tupleKey(kept)) continue;
    const said = draft.source(draft.pair([...path, fact]).value);
    draft.remove([...path, fact]);
    for (const { id } of view.nodes) if (!ids.has(id) && means(address, id)) write(draft, [...recordOf(id), fact], said);
  }
}

// A new domain states that no traffic is refused at the edge of the network, so that answers for one moment and
// over time agree.
export const newDomain = { nodes: "**", forwarding: { routing: "shortest_paths", admission: "none" } };

/** Whether a question gets the simulated time of the form: it has the same as the others, or none. */
export const sharesTime = (one, horizon) => one?.type === "loss_over_time" && (one.horizon == null || horizon !== undefined && Number(one.horizon) === Number(horizon));

/** Where the file has a domain. A group of domains has them in a section of its own. */
export const domainAt = address => address.split("/").flatMap(one => ["domains", one]);

/** Demands need a domain that carries them. The first one takes all nodes. */
export function needDomain(draft) {
  if (!Object.keys(draft.section("domains")).length) draft.add(["domains"], "net", flow(newDomain));
}

/** The name of a new link between two nodes. */
export function linkName(a, b, taken) {
  return free(`${a}-${b}`.toLowerCase().replace(/[^\w.]+/g, "-").replace(/-+$/, ""), taken);
}

/**
 * A failure of any one link, node, place or cable. Places are those with coordinates, and cables those of one kind,
 * or both are listed by their names.
 */
export function anyOne(kind, { cables, places } = {}) {
  if (kind === "link") return { links: "**", any: 1 };
  if (kind === "node") return { nodes: "**", any: 1 };
  if (kind === "place" && places) return { physical: places, any: 1 };
  if (kind === "place") return { physical: "*", match: { "attrs.lat": { exists: true } }, any: 1 };
  if (cables?.kind) return { physical: "**", match: { "attrs.kind": cables.kind }, any: 1 };
  return { physical: cables?.names ?? [], any: 1 };
}

export const changes = {
  place(draft, { name, lat, lon, nodes, asn }) {
    if (!draft.value([])) needDomain(draft);
    draft.add(["physical"], name, `{attrs.lat: ${spot(lat)}, attrs.lon: ${spot(lon)}}`);
    for (const node of nodes) changes.node(draft, { name: node, place: name, asn });
  },

  node(draft, { name, place, asn }) {
    if (!draft.value([])) needDomain(draft);
    const facts = { ...asn == null ? {} : { asn }, ...place ? { location: place } : {} };
    draft.add(["network", "nodes"], name, flow(facts));
  },

  /** Puts nodes in an AS. */
  asn(draft, { view, ids, asn }) { changes.nodeFact(draft, { view, ids, fact: "asn", value: asn }); },

  /**
   * Gives nodes a fact, such as their AS number, and leaves what the file says of the other nodes as it is written,
   * because it may be a variable of a study. A record that describes only these nodes states the fact. Otherwise
   * members of a family get it in records of their own, and a copy of a blueprint as its parameter. Where nothing
   * states the fact yet, a rule gives it.
   */
  nodeFact(draft, { view, ids, fact, value }) {
    const listed = [];
    unlist(draft, view, ids, fact);
    for (const nodes of Map.groupBy(view.nodes, node => tupleKey(node.path ?? [])).values()) {
      const chosen = nodes.filter(node => ids.has(node.id)), [{ path }] = nodes;
      if (!chosen.length) continue;
      if (!path || path[0] === "rules" || !draft.pair(path)) { listed.push(...chosen.map(node => node.id)); continue; }
      const inside = path[0] === "blueprints" ? ["blueprints", path[1]] : null, depth = inside ? path.length / 2 - 1 : Infinity;
      const holderOf = id => inside ? steps(id).slice(0, -depth).join("/") : "", stated = one => draft.pair([...one, fact])?.value;
      const parameter = inside && [...inside, "params", parameterOf(path, fact)];
      if (chosen.length === nodes.length) {
        unstate(draft, view, { chosen, ids, fact, kept: path, families: true });
        draft.set(parameter && draft.pair(parameter) ? parameter : [...path, fact], String(value));
        if (inside) for (const holder of new Set(chosen.map(node => holderOf(node.id)))) draft.remove([...recordOf(holder), "params", parameter.at(-1)]);
        continue;
      }
      for (const [holder, all] of Map.groupBy(nodes, node => holderOf(node.id))) {
        const mine = all.filter(node => ids.has(node.id));
        if (!mine.length) continue;
        const shared = Boolean(inside && (stated(path) || draft.pair(parameter)));
        if (!shared && !mine.some(({ id }) => recordsAbout(draft, id).some(stated))) { listed.push(...mine.map(node => node.id)); continue; }
        const whole = inside && mine.length === all.length, family = whole && familyOf(mine[0].id.slice(holder.length));
        const homes = whole ? [recordOf(`${holder}${family}`)] : mine.map(node => recordOf(node.id));
        unstate(draft, view, { chosen: mine, ids, fact, kept: homes.length === 1 ? homes[0] : null });
        if (shared && whole) {
          declare(draft, path, fact);
          write(draft, [...recordOf(holder), "params", parameter.at(-1)], String(value));
        } else for (const home of homes) write(draft, [...home, fact], String(value));
      }
    }
    if (!listed.length) return;
    const at = draft.rules.findIndex(rule => listing(rule, fact) && rule.set[fact] === value);
    if (at < 0) draft.addRule(`{nodes: ${list(listed)}, set: {${fact}: ${value}}}`);
    else draft.put(["rules", at, "nodes"], [...giving(draft.rules[at], fact), ...listed]);
  },

  /**
   * Sets the routing of a domain with what BGP cannot do without: an IGP below it and an AS number at each of its
   * nodes. The nodes of other domains keep what they have. While NetLab refuses the text, no nodes may be known.
   */
  routing(draft, { view, name, routing }) {
    const at = ["domains", name, "forwarding"];
    draft.put([...at, "routing"], routing);
    if (routing !== "bgp") {
      for (const path of [[...at, "igp"], ["domains", name, "decision_delay"]]) if (draft.pair(path)) draft.clear(path);
      return;
    }
    if (!draft.pair([...at, "igp"])) draft.put([...at, "igp"], "shortest_paths");
    if (draft.pair([...at, "admission"])) draft.put([...at, "admission"], "none");  // BGP has no other admission.
    const own = new Set(view.domains.find(one => one.name === name)?.nodes), nodes = view.nodes.filter(node => own.has(node.id));
    const without = nodes.filter(node => node.asn == null).map(node => node.id);
    const least = nodes.reduce((least, node) => Math.min(least, node.asn ?? least), 65000);
    if (without.length) changes.asn(draft, { view, ids: new Set(without), asn: least });
  },

  link(draft, { a, b, capacity, delay = null, unit, same = false, inside = ["network"] }) {
    if (unit) changes.measure(draft, "rate", unit);
    const name = linkName(a, b, new Set(Object.keys(draft.value([...inside, "links"]) ?? {})));
    const end = one => same ? `${one}[$i]` : one;
    const facts = { ends: [end(a), end(b)], capacity: Number(capacity) };
    if (delay != null) facts.delay = Number(delay);
    draft.add([...inside, "links"], name, flow(facts));
    return name;
  },

  /** States the unit of a quantity: rate, time, length or resolution. */
  measure(draft, what, unit) {
    if (draft.pair(["units"])) draft.set(["units", what], unit); else draft.addSection("units", ` {${what}: ${unit}}`);
  },

  capacity(draft, { path, capacity }) { draft.set([...path, "capacity"], number(capacity)); },
  move(draft, { path, place }) { draft.set([...path, "location"], written(place)); },

  traffic(draft, { total, source, destination }) {
    needDomain(draft);
    const taken = new Set(Object.keys(draft.section("demands"))), rate = Number(total);
    const name = source ? `${source}-to-${destination}`.replace(/[^\w.-]+/g, "-") : "all-pairs";
    const facts = source ? { source, destination, rate } : { source: "**", destination: "**", rate, mode: "pairwise" };
    draft.add(["demands"], free(name, taken), flow(facts));
  },

  /** Adds single failures of links, nodes, places or cables, each with a question about the traffic lost. */
  failures(draft, kinds, { cables, places, overTime = false } = {}) {
    for (const kind of kinds) {
      const failures = unused(draft, "failures", `one-${kind}`), question = { type: "placement", demands: "**", failures };
      draft.add(["failures"], failures, flow(anyOne(kind, { cables, places })));
      if (!overTime) draft.add(["questions"], unused(draft, "questions", `loss-${failures}`), flow(question));
    }
  },

  healthy(draft) {
    draft.add(["questions"], unused(draft, "questions", "no-failures"), flow({ type: "placement", demands: "**" }));
  },

  /**
   * The times of a simulation and its questions. A time that the file states gets the new value in its place, and
   * the others are added. `times` tells where the file states each one. Each of `failures` gets a question about it, a
   * model without failures gets one, and without `failures` only the present questions change. Without `follow` the
   * questions stay as they are, and only those with the simulated time `horizon` or none get a new one. `admitted` are
   * the domains that take all traffic already. A domain that no line of the file states, as one from another file of a
   * recipe, gets its times by a rule, with the routing that `routings` has for it.
   */
  times(draft, options) {
    const { unit = "s", notice, compute, decide, period, apply, install, delay, undelayed = [], follow } = options;
    const { repair, failures, domains, controlled = [], setAdmission, times, admitted = [], routings = {}, horizon, stated = {} } = options;
    // Another file of the model can state the units too.
    if (stated.time == null && !draft.pair(["units", "time"])) changes.measure(draft, "time", unit);
    if (stated.resolution == null && !draft.pair(["units", "resolution"])) changes.measure(draft, "resolution", "0.0009765625");
    // The delay is a property of a link, so each link gets its own.
    if (delay != null) for (const path of undelayed) draft.set([...path, "delay"], number(delay));
    const tunnels = domains.some(domain => draft.value([...domainAt(domain), "meshes"]));
    const facts = { detection_time: number(notice), fib_update_time: number(install), local_repair: repair };
    // The simulator has no tunnel heads that switch over by themselves.
    state(draft, "nodes", { ...facts, ...tunnels ? { switchover: false } : {} }, times);

    const delays = { spf_delay: compute, decision_delay: decide, controller_period: period, controller_delay: apply };
    for (const [field, value] of Object.entries(delays)) {
      if (value != null && times?.[field]?.stated.length) restate(draft, times[field], number(value));
    }
    for (const domain of domains) {
      const at = domainAt(domain), own = draft.pair(at), rule = [];
      const say = (field, value) => {
        const where = times?.[field], stated = where?.stated.length && !where.without.includes(domain);
        if (value == null || stated) return;
        if (own) draft.set([...at, field], number(value)); else rule.push(`${field}: ${number(value)}`);
      };
      say("spf_delay", compute);
      say("decision_delay", decide);
      if (controlled.includes(domain)) {
        say("controller_period", period);
        say("controller_delay", apply);
      }
      if (setAdmission && !admitted.includes(domain)) {
        // NetLab takes no admission in a rule without the routing beside it.
        if (own) draft.set([...at, "forwarding", "admission"], "none"); else rule.push(`forwarding: {routing: ${routings[domain]}, admission: none}`);
      }
      if (rule.length) draft.addLastRule(`{domains: ${written(domain)}, set: {${rule.join(", ")}}}`);
      if (!setAdmission) continue;
      for (const [mesh, { admission }] of Object.entries(draft.value([...at, "meshes"]) ?? {})) {
        if (admission !== "none") draft.set([...at, "meshes", mesh, "admission"], "none");
      }
    }

    if (follow === undefined) return;
    const questions = Object.entries(draft.section("questions")), taken = new Set(questions.map(([name]) => name));
    const timed = questions.filter(([, one]) => one?.type === "loss_over_time");
    const followed = new Set(timed.map(([, one]) => one.failures ?? null));
    for (const [name, one] of timed) {
      if (sharesTime(one, horizon) && (one.horizon == null || Number(follow) !== Number(horizon))) draft.set(["questions", name, "horizon"], number(follow));
    }
    for (const name of failures?.length === 0 ? [null] : failures ?? []) {
      if (followed.has(name)) continue;
      const question = { type: "loss_over_time", demands: "**" };
      if (name) question.failures = name;
      question.horizon = Number(follow);
      draft.add(["questions"], free(name ? `time-${name}` : "time", taken), flow(question));
    }
  },
};
