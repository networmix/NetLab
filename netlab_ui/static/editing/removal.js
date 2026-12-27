// What leaves a model together with a record: links without an end, demands without a source or a destination,
// and what names those in turn. Where a list goes on without a name, only the name leaves it. A statement about
// everything, such as nodes: '**', stays, because it is also about what a person adds next.
import { isSeq } from "../editor-deps.js";
import { readNames } from "./names.js";

const id = path => JSON.stringify(path.map(String));

// A record goes when one of these fields names nothing any more. Any other field only leaves its record.
const needed = {
  nodes: ["location", "blueprint"], physical: ["ends", "segments"], links: ["ends"],
  domains: ["nodes", "links", "physical", "domains"], demands: ["source", "destination"],
  questions: ["demands", "source", "destination", "failures", "scale", "random_failures", "outages"],
  maintenance: ["select"], campaigns: ["select"], health: ["nodes", "links", "domains"],
};
// A holder of only such records goes with the last of them. An empty holder of nodes would be a node itself.
const grouped = new Set(["nodes", "demands", "failures", "questions", "maintenance", "campaigns", "health"]);
// The keys of a selection. When one of them names nothing, the selection is empty.
const selects = new Set(["nodes", "links", "physical", "domains", "demands", "failures", "questions", "from"]);
const named = ["domains", "demands", "failures", "questions", "maintenance", "campaigns", "health"];

/**
 * What goes with the records at `paths` of the model. The answer has the nodes and links of the network in `view`
 * by their ids and keys, the names of the places, cables, meshes and other records, and the number of rules. The records
 * that were asked for are only among the nodes, links, places and cables. `remove` takes all of it out of the
 * draft as one change.
 */
export function removal(draft, view, paths) {
  const read = readNames(draft), asked = paths.map(read.record).filter(Boolean);
  const gone = new Set(), out = new Map(), kept = new Map(), namedLines = new Set();
  const at = path => draft.exact(path)?.value;
  const take = path => out.set(id(path), path);
  const isGone = record => Boolean(record) && (gone.has(record) || isGone(record.holder));
  const inBlueprint = record => Boolean(record) && (record.kind === "blueprints" || inBlueprint(record.holder));
  function lose(record) {
    gone.add(record);
    record.places.forEach(take);
    const { holder, kind } = record, all = holder?.own[kind];
    if (holder?.kind !== kind || !grouped.has(kind) || holder.blueprint || gone.has(holder)) return;
    if ([...all.values()].every(one => gone.has(one))) lose(holder);
  }

  /** The value at a path of the file names nothing any more. */
  function dies(path, owner) {
    const home = owner.places.find(place => id(path.slice(0, place.length)) === id(place));
    const first = path[home.length], last = path.at(-1), up = path.slice(0, -1), list = isSeq(at(up));
    if (path.length <= home.length) { lose(owner); return; }
    const match = path.lastIndexOf("match");
    if (match >= home.length) {
      const not = path.indexOf("not", match), top = isSeq(at(path.slice(0, match + 1))) ? match + 2 : match + 1;
      if (not > 0) { take(path.slice(0, not)); return; }  // It holds for all that is left.
      if (path.length === match + 1) { dies(up, owner); return; }
      if (path.length > top && (!list || up.at(-1) === "ends")) { dies(path.slice(0, top), owner); return; }
    } else if (list && ["links", "physical"].includes(owner.kind) && needed[owner.kind].includes(first)) {
      lose(owner);  // A link needs both ends, and a route all of its cables.
      return;
    }
    if (list) {
      take(path);
      if (at(up).items.every((_, i) => out.has(id([...up, i])))) dies(up, owner);
      return;
    }
    if (first === "forwarding" && last === "from") { lose(owner); return; }  // It asks to repeat a question that goes.
    const one = first === "outages" && path.length > home.length + 1;  // One of several, which goes by itself.
    if (needed[owner.kind]?.includes(first) && !one) {
      const others = owner.kind === "domains" ? needed.domains.filter(one => one !== first && at([...home, one])) : [];
      if (others.every(one => out.has(id([...home, one])))) { lose(owner); return; }
    } else if (selects.has(last) && first !== "forwarding" || last === "nodes") { dies(up, owner); return; }
    take(path);
    kept.set(id(home), home);
    if (owner.kind !== "rules") return;
    const set = [...home, "set"];
    if (at(set).items.every(pair => out.has(id([...set, String(pair.key.value)])))) lose(owner);
  }

  asked.forEach(lose);
  // A pattern at an end of a link does not say which nodes it finds. The links of the network do.
  const wires = [...Map.groupBy(view.links, link => read.record(link.path ?? [])?.key)]
    .map(([key, links]) => [read.records.get(key), links]).filter(([record]) => record?.kind === "links");
  let nodes = new Set(), size = -1;
  while (size !== out.size + gone.size) {
    size = out.size + gone.size;
    const own = new Set(view.nodes.filter(one => isGone(read.record(one.path ?? []))).map(one => one.id));
    const holders = new Set(view.holders.filter(one => isGone(read.record(one.path ?? []))).map(one => one.id));
    nodes = new Set([...own, ...view.nodes.map(one => one.id).filter(name => within(name, holders))]);
    for (const [record, links] of wires) {
      // The links of a blueprint stay when a copy of it goes.
      const lost = inBlueprint(record) ? own : nodes;
      if (!isGone(record) && links.every(one => lost.has(one.a) || lost.has(one.b))) lose(record);
    }
    for (const { path, owner, chains, all, isKey, sure } of read.names) {
      if (all || !sure || owner.kind === "recipe" || !chains.length || out.has(id(path)) || isGone(owner)) continue;
      if (!chains.every(chain => chain.some(isGone))) continue;
      if (["demands", "failures"].includes(owner.kind)) {
        const range = draft.exact(path)?.[isKey ? "key" : "value"]?.range;
        if (range) namedLines.add(draft.lineOf(range[0]));
      }
      if (!isKey) { dies(path, owner); continue; }
      take(path);
      for (const home of owner.places) kept.set(id(home), home);
    }
  }

  const extra = kind => [...gone].filter(one => one.kind === kind && !asked.includes(one)).map(one => one.address);
  const stones = [...gone].filter(one => one.kind === "physical").map(one => one.address);
  const meshes = [...out.values()].filter(path => path.at(-2) === "meshes" && path.at(-4) === "domains")
    .map(path => path.slice(-3)).filter(([domain]) => !gone.has(read.record(["domains", domain])));
  const laid = new Set(view.cables.map(one => one.id));
  const links = view.links.filter(one => nodes.has(one.a) || nodes.has(one.b) || isGone(read.record(one.path ?? [])));
  return {
    nodes: [...nodes], links: links.map(one => one.key),
    places: stones.filter(one => !laid.has(one)), cables: stones.filter(one => laid.has(one)),
    ...Object.fromEntries(named.map(kind => [kind, extra(kind)])),
    meshes: meshes.map(([domain, , mesh]) => `${domain}/${mesh}`), rules: extra("rules").length,
    namedLines: [...namedLines].sort((a, b) => a - b),
    remove: () => draft.takeOut([...out.values()], [...kept.values()]),
  };
}

/** Tells whether a holder in the set has a node by this address. */
function within(address, holders) {
  for (let at = address.indexOf("/"); at > 0; at = address.indexOf("/", at + 1)) {
    if (holders.has(address.slice(0, at))) return true;
  }
  return false;
}
