// The cables of a model, and the routes of its links over them. A route over several cables is a record of its
// own, which all links that take it share.
import { changes } from "./changes.js";
import { free } from "./draft.js";
import { flow, written } from "./yaml.js";

const turned = (a, b) => a.length === b.length && a.every((one, i) => one === b[b.length - 1 - i]);
const same = (a, b) => a.length === b.length && a.every((one, i) => one === b[i]) || turned(a, b);
const plain = name => name.toLowerCase().replace(/[^\w-]+/g, "-");

/** The cables between two places. A route made of several cables is not one of them. */
export const laid = view => view.cables.filter(cable => cable.ends.length === 2 && !cable.segments.length);

/** The cables that a route consists of, from end to end. */
export function parts(view, name) {
  const cable = view.cables.find(one => one.id === name);
  if (!cable) return [];
  return cable.segments.length ? cable.segments.flatMap(one => parts(view, one)) : [name];
}

const carried = new WeakMap();  // The links over each cable of a view, found once.
/** The route or cable that a port or a wave is a part of, or null. */
export const routeAround = (view, id) => { const up = holder(id); return up && (view.cables.find(cable => cable.id === up) ?? null); };
const holder = id => id.includes("/") ? id.slice(0, id.lastIndexOf("/")) : null;

/**
 * The links that run over a cable: [{ link, whole }], where `whole` tells that nothing of the link runs elsewhere. A
 * link names what carries it: a cable, a route of cables, or a port or a wave inside of either.
 */
export function linksOver(view, id) {
  if (!carried.has(view)) {
    const cables = new Map(view.cables.map(cable => [cable.id, cable])), known = new Map(), found = new Map();
    const through = name => {
      if (known.has(name)) return known.get(name);
      const all = new Set(cables.has(name) ? [name] : []);
      known.set(name, all);
      for (const one of [...cables.get(name)?.segments ?? [], ...holder(name) ? [holder(name)] : []]) for (const cable of through(one)) all.add(cable);
      return all;
    };
    for (const link of view.links) {
      const counts = new Map();
      for (const name of link.over) for (const cable of through(name)) counts.set(cable, (counts.get(cable) ?? 0) + 1);
      for (const [cable, count] of counts) found.set(cable, [...found.get(cable) ?? [], { link, whole: count === link.over.length }]);
    }
    carried.set(view, found);
  }
  return carried.get(view).get(id) ?? [];
}

// The way with the fewest cables of unknown length, and then the shortest one.
function shortest(cables, from, to, without) {
  const meets = (a, b) => a === b || a.startsWith(`${b}/`) || b.startsWith(`${a}/`);
  const less = (a, b) => a.unknown - b.unknown || a.length - b.length;
  const best = new Map(cables.flatMap(cable => cable.ends).filter(end => meets(end, from))
    .map(end => [end, { unknown: 0, length: 0, path: [], through: [] }]));
  const done = new Set();
  for (;;) {
    const [at, here] = [...best].filter(([end]) => !done.has(end)).sort((a, b) => less(a[1], b[1]))[0] ?? [];
    if (!at) return null;
    if (here.path.length && meets(at, to)) return here;
    done.add(at);
    for (const { id, ends, length } of cables) {
      if (id === without || !ends.includes(at)) continue;
      const next = ends[0] === at ? ends[1] : ends[0], known = best.get(next);
      const way = {
        unknown: here.unknown + (length == null), length: here.length + (length ?? 0), path: [...here.path, id],
        through: here.path.length ? [...here.through, at] : [],
      };
      if (!done.has(next) && (!known || less(way, known) < 0)) best.set(next, way);
    }
  }
}

/** Up to four routes over the cables between two places: [{ cables, through, length }]. An unknown length is null. */
export function routes(view, from, to) {
  const cables = laid(view), first = from && to ? shortest(cables, from, to) : null;
  if (!first) return [];
  const found = [first];
  for (const cable of first.path) {
    const other = shortest(cables, from, to, cable);
    if (other && !found.some(one => same(one.path, other.path))) found.push(other);
  }
  return found.sort((a, b) => a.unknown - b.unknown || a.length - b.length).slice(0, 4)
    .map(({ path, through, length, unknown }) => ({ cables: path, through, length: unknown ? null : length }));
}

/** The name of a cable as a person reads it. A generated name has the names of other objects in it, written for an address. */
export function cableName(id) {
  for (let now = id; ;) {
    let next;
    try { next = decodeURIComponent(now); } catch { return now; }
    if (next === now) return now;
    now = next;
  }
}

/** Lays a cable between two places. A length that is not known is left out. */
export function addCable(draft, { a, b, length, unit }) {
  if (length != null && !unit) changes.measure(draft, "length", "km");
  const name = free(plain(`${a}-${b}`), new Set(Object.keys(draft.section("physical"))));
  draft.add(["physical"], name, flow({
    ends: [a, b], ...length == null ? {} : { length: Number(length) }, "attrs.kind": "cable",
  }));
  return name;
}

/** Puts a link on a route over the cables, in their order, or on none. The record of the route before it stays. */
export function setRoute(draft, { path, cables }) {
  if (!cables.length) draft.clear([...path, "via"]);
  else draft.set([...path, "via"], written(cables.length === 1 ? cables[0] : routeOf(draft, cables)));
}

function routeOf(draft, cables) {
  const physical = draft.section("physical"), ends = name => physical[name].ends;
  const isRoute = one => Array.isArray(physical[one]?.segments) && same(physical[one].segments, cables);
  const known = Object.keys(physical).find(isRoute);
  if (known) return known;
  const outer = (one, next) => ends(one).filter(end => !ends(next).includes(end));
  const from = outer(cables[0], cables[1]), to = outer(cables.at(-1), cables.at(-2));
  const name = free(plain(`${[...from, ...to].join("-")}-route`), new Set(Object.keys(physical)));
  draft.add(["physical"], name, flow({ segments: cables }));
  return name;
}
