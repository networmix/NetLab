// The changes that the drawing and its forms make. Each takes a Draft and what the person chose, and several of
// them on one draft are one change of the file.
import { tupleKey } from "../identity.js";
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

/** Takes nodes out of the rules that give them this fact. The other nodes of a rule keep theirs. */
function unlist(draft, view, ids, fact) {
  for (let i = draft.rules.length - 1; i >= 0; i -= 1) {
    const rule = draft.rules[i], names = giving(rule, fact) ?? [];
    const chosen = names.map(name => view.nodes.map(node => node.id).filter(id => means(name, id)));
    const loses = all => all.some(id => ids.has(id));
    if (!chosen.some(loses)) continue;
    // A name that means none of these nodes stays, and a pattern becomes the nodes that it still means.
    const left = [...new Set(names.flatMap((name, n) => loses(chosen[n]) ? chosen[n].filter(id => !ids.has(id)) : [name]))];
    if (Object.keys(rule.set).length > 1) {
      draft.remove(["rules", i, "set", fact]);
      if (left.length) draft.insert(["rules"], i + 1, { nodes: left, set: { [fact]: rule.set[fact] } });
    } else if (left.length) draft.put(["rules", i, "nodes"], left);
    else draft.remove(["rules", i]);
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
  asn(draft, { view, ids, asn }) {
    changes.nodeFact(draft, { view, ids, fact: "asn", value: asn });
  },

  /**
   * Gives nodes a fact, such as their AS number. A record that describes only these nodes states it. A rule gives it
   * to a part of a family or of the copies of a blueprint.
   */
  nodeFact(draft, { view, ids, fact, value }) {
    const listed = new Map();
    unlist(draft, view, ids, fact);
    for (const nodes of Map.groupBy(view.nodes, node => tupleKey(node.path ?? [])).values()) {
      if (!nodes.some(node => ids.has(node.id))) continue;
      const { path } = nodes[0], stated = path && draft.value([...path, fact]) !== null;
      if (path && path[0] !== "rules" && nodes.every(node => ids.has(node.id)) && draft.pair(path)) {
        draft.set([...path, fact], String(value));
        continue;
      }
      if (stated) draft.clear([...path, fact]);
      for (const node of nodes) {
        const own = ids.has(node.id) ? value : stated ? node[fact] : null;
        if (own != null) listed.set(own, [...listed.get(own) ?? [], node.id]);
      }
    }
    for (const [own, names] of listed) {
      const at = draft.rules.findIndex(rule => listing(rule, fact) && rule.set[fact] === own);
      if (at < 0) draft.addRule(`{nodes: ${list(names)}, set: {${fact}: ${own}}}`);
      else draft.put(["rules", at, "nodes"], [...giving(draft.rules[at], fact), ...names]);
    }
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
