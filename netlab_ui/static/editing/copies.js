// Parts that repeat: a blueprint that several places share, and changes to one copy of it or to all.
import { tupleKey } from "../identity.js";
import { isMap } from "../editor-deps.js";
import { free } from "./draft.js";
import { readNames } from "./names.js";
import { flow, number, written } from "./yaml.js";

/**
 * The nodes and links of the network that the record at a path describes: all the members of a family, in every copy
 * of its blueprint. A change of the record reaches all of them.
 */
export function described(view, path) {
  const same = one => tupleKey(one.path) === tupleKey(path);
  return { nodes: view.nodes.filter(same).map(one => one.id), links: view.links.filter(same).map(one => one.key) };
}

const holderPath = (view, id) => view.holders.find(one => one.id === id).path;

/**
 * The copy that holds an object, with the copies that share its blueprint, or null for an object outside any.
 * `alone` says that a line of the file states only this copy, so that it can differ from the others.
 */
export function copyOf(view, draft, id) {
  const holders = new Map(view.holders.map(holder => [holder.id, holder]));
  const blueprint = holder => holder?.path ? draft.value([...holder.path, "blueprint"]) : null;
  for (let at = id; at; at = at.includes("/") ? at.slice(0, at.lastIndexOf("/")) : "") {
    const holder = holders.get(at), template = blueprint(holder);
    if (typeof template !== "string" || !draft.pair(["blueprints", template])) continue;
    const all = view.holders.filter(one => blueprint(one) === template).map(one => one.id);
    const inner = name => name.slice(holder.id.length + 1);
    return { holder, template, all, alone: holder.own, inside: ["blueprints", template], inner };
  }
  return null;
}

/** The name that a copy uses for a field of a record at a path inside its blueprint. */
export const parameterOf = (path, field) => [...path.slice(2).filter((_, n) => n % 2), field].join(".");

/** Makes a field of a blueprint one that each copy can change. The others keep the value as the blueprint writes it. */
export function declare(draft, path, field) {
  const params = [...path.slice(0, 2), "params"], key = parameterOf(path, field);
  if (draft.pair([...params, key])) return;
  const own = draft.pair([...path, field])?.value, before = own ? draft.source(own) : "1";
  draft.clear([...path, field]);
  if (draft.pair(params)) { draft.add(params, key, before); return; }
  // What a copy can change stands first in the blueprint.
  const map = draft.pair(params.slice(0, -1)).value;
  if (map.flow) draft.add(params.slice(0, -1), "params", `{${key}: ${before}}`);
  else {
    const at = map.items[0].key.range[0];
    draft.apply(at, at, `params: {${key}: ${before}}\n${" ".repeat(at - draft.lineStart(at))}`);
  }
}

/** Changes a number of a node or link inside a copy, in all copies or `only` in this one. */
export function setInCopy(draft, { copy, path, field, value, only }) {
  const key = parameterOf(path, field), shared = ["blueprints", copy.template, "params", key];
  if (!draft.pair(shared) && !only) { draft.set([...path, field], number(value)); return; }
  declare(draft, path, field);
  draft.set(only ? [...copy.holder.path, "params", key] : shared, number(value));
}

/** The copies that have a value of their own for a number, and keep it when the shared one changes. */
export function keepers(view, draft, copy, path, field) {
  const key = `${path.at(-1)}.${field}`;
  return copy.all.filter(id => draft.value([...holderPath(view, id), "params", key]) != null);
}

/**
 * The nodes or links on the page that a change of the record at a path reaches: in `all` copies but those of `keeps`,
 * which have their own value, and in `only` this one.
 */
export function reached(view, { copy, path, keeps }) {
  const same = view[path.at(-2)].filter(one => tupleKey(one.path) === tupleKey(path));
  const inside = (one, id) => (one.a ?? one.id).startsWith(`${id}/`);
  return { all: same.filter(one => !keeps.some(id => inside(one, id))), only: same.filter(one => inside(one, copy.holder.id)) };
}

/** Gives one copy a blueprint of its own, so that later changes do not reach the others. */
export function separate(draft, copy) {
  const pair = draft.pair(["blueprints", copy.template]), all = draft.pair(["blueprints"]).value;
  const taken = new Set(Object.keys(draft.value(["blueprints"])));
  const name = free(`${copy.template}-${copy.holder.id.replace(/[^\w-]+/g, "-")}`, taken);
  if (all.flow) draft.add(["blueprints"], name, draft.text.slice(pair.value.range[0], pair.value.range[1]));
  else {
    const [from, to] = pair.key.range, start = draft.lineStart(from), end = draft.pairEnd(pair);
    draft.apply(end, end, `\n${draft.text.slice(start, from)}${written(name)}${draft.text.slice(to, end)}`);
  }
  draft.set([...copy.holder.path, "blueprint"], written(name));
  return { ...copy, template: name, all: [copy.holder.id], inside: ["blueprints", name] };
}

/** Lines whose pattern may select other objects once the names in a place get one more step. */
export function patterns(draft) {
  const names = readNames(draft).names.filter(one => ["nodes", "links"].includes(one.kind));
  const found = names.filter(one => one.address.includes("*") && one.address !== "**");
  return [...new Set(found.map(one => draft.lineOf(one.node.range[0])))];
}

/** Why the nodes of a place cannot become a blueprint by drawing: "rooms", "nested" or "cables". Or null. */
export function obstacle(view, place, nodes, copy = null) {
  const names = new Set(nodes.map(node => node.id)), isInner = link => names.has(link.a) && names.has(link.b);
  const plain = one => copy ? one.path?.length === 4 && one.path[0] === "blueprints" && one.path[1] === copy.template
    : one.path?.length === 3 && one.path[0] === "network";
  if (nodes.some(node => node.place !== place)) return "rooms";
  const inner = view.links.filter(isInner);
  const outside = new Set(view.links.filter(link => !isInner(link)).map(link => link.id));
  if (!nodes.every(plain) || !inner.every(plain) || inner.some(link => outside.has(link.id))) return "nested";
  return inner.some(link => link.over.length) ? "cables" : null;
}

/** Turns the nodes of a place, and the links between them, into a blueprint that copies can share. */
export function share(draft, view, { place, nodes, template }) {
  const names = new Set(nodes.map(node => node.id));
  const position = path => draft.pair(path).key.range[0];
  const unique = paths => [...new Map(paths.map(path => [path[2], path])).values()].sort((a, b) => position(a) - position(b));
  const records = unique(nodes.map(node => node.path));
  const links = unique(view.links.filter(link => names.has(link.a) && names.has(link.b)).map(link => link.path));
  const own = new Set(records.map(path => path[2]));
  const first = [...view.holders, ...view.nodes].map(node => node.id.split("/")[0]);
  const holder = free(place.split("/").at(-1), new Set(first.filter(name => !own.has(name))));

  // What names a moved record from outside gets the name of the copy before it.
  const read = readNames(draft), moved = new Set([...records, ...links].map(read.record));
  const outside = read.names.filter(({ steps, owner }) =>
    !moved.has(owner) && steps.length && !steps[0].any && [...steps[0].records].some(one => moved.has(one)));
  const spots = outside.map(({ node, steps }) => [node.range, steps[0].offset, String(node.value)]);
  for (const [[from, to], at, name] of spots.sort((a, b) => b[0][0] - a[0][0])) {
    draft.apply(from, to, written(`${name.slice(0, at)}${holder}/${name.slice(at)}`));
  }

  // A record moves with its comments and with its values as they are written, and leaves its location behind.
  const kept = path => {
    const pair = draft.pair(path), map = pair.value, key = pair.key.range[0];
    const flowParent = draft.pair(path.slice(0, -1)).value.flow;
    const column = key - draft.lineStart(key), from = flowParent ? key : draft.entryStart(pair.key);
    const end = flowParent ? (map?.range[1] ?? pair.key.range[1] + 1) : draft.pairEnd(pair);
    const at = isMap(map) ? map.items.findIndex(one => String(one.key.value) === "location") : -1;
    let start = from, body = "";
    if (!map || (at >= 0 && !map.flow && map.items.length === 1)) {
      const colon = pair.key.range[1] + 1;
      body = draft.text.slice(from, colon) + " {}" + draft.text.slice(colon, draft.lineEnd(colon));
      start = end;
    } else if (at >= 0) {
      const field = map.items[at];
      const cut = map.flow ? draft.flowSpots(map, map.items.map((_, i) => i === at))[0]
        : { from: draft.lineStart(field.key.range[0]), to: Math.min(end, draft.pairEnd(field) + 1) };
      body = draft.text.slice(from, cut.from);
      start = cut.to;
    }
    return (body + draft.text.slice(start, end)).replace(/\n$/, "").split("\n").map((line, i) =>
      flowParent && i === 0 || !line.startsWith(" ".repeat(column)) ? line : line.slice(column)).join("\n      ");
  };
  const list = (name, all) => all.length ? [`    ${name}:`, ...all.map(path => `      ${kept(path)}`)] : [];
  const body = `\n${[`  ${written(template)}:`, ...list("nodes", records), ...list("links", links)].join("\n")}`;
  draft.takeOut([...links, ...records], [["network", "nodes"], ["network", "links"]], { withComments: true });
  if (draft.pair(["blueprints"])) {
    const last = draft.pairEnd(draft.pair(["blueprints"]).value.items.at(-1));
    draft.afterLine(last, body.slice(1));
  } else draft.addSection("blueprints", body);
  draft.add(["network", "nodes"], holder, flow({ blueprint: template, location: place }));
  return { path: ["network", "nodes", holder], id: holder };
}

/** Adds one more copy of a holder in another place. */
export function addCopy(draft, { path, place, taken }) {
  const name = free(place.split("/").at(-1), taken), said = draft.pair(path).value.items
    .filter(one => String(one.key.value) !== "location").map(one => `${draft.source(one.key)}: ${draft.inline(one.value)}`);
  draft.add(path.slice(0, -1), name, `{${[...said, `location: ${written(place)}`].join(", ")}}`);
  return name;
}
