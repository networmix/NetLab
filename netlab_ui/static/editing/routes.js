// The cables of a model, and the routes of its links over them. A route over several cables is a record of its
// own, which all links that take it share.
import { changes } from "./changes.js";
import { free } from "./draft.js";
import { flow, written } from "./yaml.js";

const turned = (a, b) => a.length === b.length && a.every((one, i) => one === b[b.length - 1 - i]);
const same = (a, b) => a.length === b.length && a.every((one, i) => one === b[i]) || turned(a, b);
const plain = name => name.toLowerCase().replace(/[^\w-]+/g, "-");

/** The cables that a route consists of, from end to end. */
export function parts(view, name) {
  const cable = view.cables.find(one => one.id === name);
  if (!cable) return [];
  return cable.segments.length ? cable.segments.flatMap(one => parts(view, one)) : [name];
}

const carried = new WeakMap();  // The links and cables of a view by their keys, made once.
/** The route or cable that a port or a wave is a part of, or null. */
export const routeAround = (view, id) => { const up = holder(id); return up && (view.cables.find(cable => cable.id === up) ?? null); };
const holder = id => id.includes("/") ? id.slice(0, id.lastIndexOf("/")) : null;

/** The links that NetLab counts over a cable: [{ link, whole }], where `whole` tells that nothing of the link runs elsewhere. */
export function linksOver(view, id) {
  if (!carried.has(view)) carried.set(view, { links: new Map(view.links.map(link => [link.key, link])), cables: new Map(view.cables.map(cable => [cable.id, cable])) });
  const { links, cables } = carried.get(view), { over = [], partly = [] } = cables.get(id) ?? {}, some = new Set(partly);
  return over.flatMap(key => links.has(key) ? [{ link: links.get(key), whole: !some.has(key) }] : []);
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
