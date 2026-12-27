// What a drawing shows at once. The path of a node is its place, then its name, and a level of the drawing groups
// nodes by the next step of their paths.
import { tupleKey } from "../identity.js";
import { groupPoint, neighbouringParts } from "../map/geo.js";
import { drawingAddress, drawingPath, sameStep } from "../map/path.js";

const family = name => name.replace(/\[.*?\]/g, "");
const split = address => address.split("/");
const above = address => address.includes("/") ? address.slice(0, address.lastIndexOf("/")) : "";
const holds = (place, end) => end === place || end.startsWith(`${place}/`);
const meets = (a, b) => holds(a, b) || holds(b, a);

/** The distance over the ground between two points, each [latitude, longitude]. */
export function kilometres([a, b], [c, d]) {
  const rad = Math.PI / 180;
  const h = Math.sin((c - a) * rad / 2) ** 2
    + Math.cos(a * rad) * Math.cos(c * rad) * Math.sin((d - b) * rad / 2) ** 2;
  return 12742 * Math.asin(Math.min(1, Math.sqrt(h)));
}

/** Prepares a view of a network for its levels: each node gets its point on the map and its path. */
export function indexModel(view) {
  const places = new Map(view.places.map(place => [place.id, place]));
  const cables = new Map(view.cables.map(cable => [cable.id, cable]));
  const holders = new Map(view.holders.map(holder => [holder.id, holder]));
  const point = one => one?.lat != null && one.lon != null ? [one.lat, one.lon] : null;
  const placeSpot = id => id ? point(places.get(id)) ?? placeSpot(above(id)) : null;
  // The place of a node comes before the point of a holder, as in NetLab.
  const held = id => id ? point(holders.get(id)) ?? held(above(id)) : null;
  const spot = node => point(node) ?? placeSpot(node.place) ?? held(above(node.id));
  // A name that repeats its place, as generated ones do, goes on from the place.
  const inner = ({ id, place }) => place?.includes("/") && id.startsWith(`${place}/`) ? id.slice(place.length + 1) : id;
  const nodes = view.nodes.map(node =>
    ({ ...node, spot: spot(node), trail: [...node.place ? drawingPath("place", node.place) : [], ...drawingPath("node", inner(node))] }));
  const used = new Set();
  for (const node of view.nodes) for (let at = node.place ?? ""; at && !used.has(at); at = above(at)) used.add(at);
  const holding = new Set(view.places.map(place => above(place.id)));
  const empty = view.places.filter(place => !used.has(place.id) && !holding.has(place.id))
    .map(place => ({ place, spot: placeSpot(place.id), path: drawingPath("place", place.id) }));
  const byName = new Map(nodes.map(node => [node.id, node]));
  return { view, places, cables, nodes, empty, titled: view.places.some(place => place.label), byName };
}

const under = (path, at) => at.every((step, i) => sameStep(path[i], step)
  || step.kind === "node" && path[i]?.kind === "node" && family(path[i].name) === step.name);
const stepKey = ({ kind, name }) => tupleKey([kind, name]);

function grouped(index, at, depth, unfolded) {
  const groups = new Map();
  const limit = index.view.mapGroupChord;
  const put = (path, node, spot) => {
    if (path.length <= depth || !under(path, at)) return;
    const { kind, name } = path[depth], step = { kind, name: unfolded || kind === "place" ? name : family(name) }, key = stepKey(step);
    if (!groups.has(key)) groups.set(key, { step, held: [] });
    groups.get(key).held.push({ path, node, spot });
  };
  for (const node of index.nodes) put(node.trail, node, node.spot);
  for (const item of index.empty) put(item.path, null, item.spot);
  // Members of a family that stand in different cities are drawn one by one.
  for (const [key, { held }] of [...groups]) {
    const members = Map.groupBy(held, item => stepKey(item.path[depth]));
    if (members.size < 2) continue;
    const spots = [...members.values()].map(items => items.map(item => item.spot).filter(Boolean));
    if (!spots.some(part => part.length) || neighbouringParts(spots, limit)) continue;
    groups.delete(key);
    for (const [member, items] of members) groups.set(member, { step: items[0].path[depth], held: items });
  }
  return groups.values();
}

function described(index, { step, held }, before) {
  const depth = before.length, path = [...before, step], place = step.kind === "place";
  const nodes = held.map(item => item.node).filter(Boolean), deeper = held.some(item => item.path.length > depth + 1);
  const placeId = place ? drawingAddress(path, "place") : null;
  const own = place ? index.places.get(placeId) : null;
  return {
    key: stepKey(step), path, name: own?.label || step.name,
    kind: place ? "place" : nodes.length === 1 && !deeper ? "node" : "group",
    way: Boolean(own && index.titled && !own.label && !nodes.length),  // A point on a road between named places.
    placeId, nodes, copies: new Set(held.map(item => stepKey(item.path[depth]))).size,
    inner: place || nodes.length > 1 || deeper,
    spot: place ? own?.mapPoint ?? null : groupPoint(held.map(item => item.spot), index.view.mapGroupChord),
  };
}

/** Follow the segments from the given end. A bounded view can omit part of a cable. */
function trace(cables, cable, path) {
  const [a, b] = cable?.ends ?? [];
  if (!a || !b) return false;
  const start = path.at(-1), forward = meets(start, a);
  if (!forward && !meets(start, b)) return false;
  if (!cable.segments.length) {
    path.push(forward ? b : a);
    return true;
  }
  const segments = forward ? cable.segments : cable.segments.toReversed();
  return segments.every(id => trace(cables, cables.get(id), path)) && meets(path.at(-1), forward ? b : a);
}

/**
 * The drawing at a path: its items, the bundles of links between them, the cables between places, and the links
 * that leave it. `mappable` tells whether the items stand at different points of a map, and `unplaced` counts the
 * links that a map cannot draw, because an end of theirs has no point.
 */
export function level(index, at) {
  // A family such as leaf[1], leaf[2] opens into its members, which stand at the same step of the path.
  const unfolded = at.length > 0
    && index.nodes.some(node => under(node.trail, at) && !sameStep(node.trail[at.length - 1], at.at(-1)));
  const depth = unfolded ? at.length - 1 : at.length, before = at.slice(0, depth);
  const items = [...grouped(index, at, depth, unfolded)].map(group => described(index, group, before));
  items.sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true }));

  const home = new Map(items.flatMap(item => item.nodes.map(node => [node.id, item])));
  const bundles = new Map(), out = new Map(), cables = new Map();
  const join = (map, prefix, a, b, field, one) => {
    const [x, y] = a.key < b.key ? [a, b] : [b, a], key = tupleKey([prefix, x.key, y.key]);
    if (!map.has(key)) map.set(key, { key, a: x, b: y, [field]: [] });
    map.get(key)[field].push(one);
  };
  let inside = 0;
  for (const link of index.view.links) {
    const a = home.get(link.a), b = home.get(link.b);
    if (a && b) {
      inside += 1;
      if (a !== b) join(bundles, "bundle", a, b, "links", link);
    } else if (a || b) {
      const item = a ?? b, far = index.byName.get(a ? link.b : link.a), key = tupleKey(["out", item.key, far.id]);
      if (!out.has(key)) out.set(key, { key, item, far, name: far.place ? split(far.place)[0] : far.id, links: [] });
      out.get(key).links.push(link);
    }
  }
  const standing = end => items.find(item => item.placeId && holds(item.placeId, end));
  for (const cable of index.view.cables) {
    if (cable.ends.length !== 2) continue;
    if (!cable.segments.length) {
      const [a, b] = cable.ends.map(standing);
      if (a && b && a !== b) join(cables, "cable", a, b, "cables", cable);
      continue;
    }
    const path = [cable.ends[0]];
    if (!trace(index.cables, cable, path)) continue;
    let from = null, missing = [];
    for (const name of path) {
      const place = index.places.get(name);
      if (!place) break;  // A place left out of the view is different from one without coordinates.
      if (!place.mapPoint) { missing.push(place.label ?? place.id); continue; }
      const to = standing(name);
      if (from?.spot && to?.spot && from !== to && missing.length) {
        join(cables, "gap", from, to, "cables", { ...cable, missing });
      }
      from = to;
      missing = [];
    }
  }
  const spots = items.map(item => item.spot).filter(Boolean), apart = spots.length > 1 && !groupPoint(spots, index.view.mapGroupChord);
  const unplaced = [...bundles.values()].reduce((sum, { a, b, links }) => sum + (a.spot && b.spot ? 0 : links.length), 0);
  return {
    at, items, unplaced, bundles: [...bundles.values()], cables: [...cables.values()], out: [...out.values()], inside,
    nodes: items.reduce((sum, item) => sum + item.nodes.length, 0), mappable: at.length ? apart : spots.length > 0,
  };
}

/** Where opening an item leads: a container that holds one thing opens at once. */
export function opened(index, path) {
  for (let now = path; ;) {
    const { items } = level(index, now);
    if (items.length !== 1 || items[0].kind !== "group" || items[0].copies !== 1) return now;
    now = items[0].path;
  }
}

/** The level that shows a node or place by itself. */
export const levelOf = path => path.slice(0, -1);
