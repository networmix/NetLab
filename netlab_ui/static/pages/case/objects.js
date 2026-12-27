// What a place, a group of nodes, a link or a cable of a case is made of, from the network of the record.
import { readTupleKey, tupleKey } from "../../identity.js";
import { wireKey } from "../../map/network.js";
import { quantityText } from "../../quantity.js";
import { button, element } from "../../frame/controls.js";
import { text } from "./text.js";

export const isCable = one => one.ends !== null || one.segments.length > 0;
export const linkName = ([, a, b]) => text.between(a, b);

/** The nodes in a physical place, including the places inside it. */
export function nodesAt(network, name) {
  const within = address => address === name || ["/", "["].some(sign => address?.startsWith(name + sign));
  return network.nodes.filter(one => one.is_leaf && within(one.site)).map(one => one.address);
}

export function readNodeGroup(key) {
  const nodes = readTupleKey(key);
  return nodes?.length && nodes.every(name => typeof name === "string" && name.length) ? nodes : null;
}

export function readWireGroup(key) {
  const wires = readTupleKey(key);
  return wires?.length && wires.every(wire => Array.isArray(wire) && wire.length === 3 && wire.every(part => typeof part === "string")) ? wires : null;
}

/** The name that several nodes share up to a step of their addresses, or null. */
export function sharedName([first, ...rest]) {
  const steps = name => name.split(/(?=[/[])/), own = steps(first);
  let n = own.length - 1;
  for (const one of rest) { const other = steps(one); while (n && own.slice(0, n).join("") !== other.slice(0, n).join("")) n -= 1; }
  return own.slice(0, n).join("") || null;
}

const list = parts => parts.flatMap((one, i) => i ? [", ", one] : [one]);
const facts = rows => element("dl", { class: "object" }, ...rows.flatMap(([name, ...said]) => [element("dt", {}, name), element("dd", {}, ...said)]));
const back = (link, change, label) => element("a", { class: "up", href: link(change) }, `‹ ${label}`);
export const wireAddress = wire => ({ node: null, node_group: null, place: null, cable: null, wire_group: null, wire: wire ? wireKey(wire) : null });
const linkTo = (link, wire, label = linkName(wire)) => element("a", { href: link({ tab: "links", ...wireAddress(wire) }), title: wire[0] }, label);
const cableTo = (link, name) => element("a", { href: link({ tab: "links", ...wireAddress(null), cable: name }) }, name);

/** The head of the nodes of a place. `enter` shows them on the map by themselves. */
export function placeHead({ link, name, nodes, enter }) {
  return [back(link, { place: null, node_group: null }, text.nodes.all), element("h3", {}, name), element("p", { class: "note" }, text.objects.nodes(nodes.length)), nodes.length > 1 && enter ? button(text.objects.enter, enter) : ""];
}

/** A chosen link: what it can carry, the cables that it runs over, and the links beside it. */
export function linkCard({ network, down, link, wire }) {
  const [name, a, b] = wire.identity, site = new Map(network.nodes.map(one => [one.address, one.site ?? one.address]));
  const ends = one => tupleKey(one.identity.slice(1).map(node => site.get(node)).sort()), endKey = ends(wire), key = wireKey(wire.identity);
  const beside = network.wires.filter(one => one !== wire && ends(one) === endKey), [there, home] = wire.directions.map(one => quantityText(one.capacity, "number", true));
  const byEnds = one => tupleKey(one.identity.slice(1).sort()), parallel = Map.groupBy([wire, ...beside], byEnds);
  return [element("h3", {}, linkName(wire.identity)), facts([
    [text.objects.name, wire.label ?? name],
    ...down.wires.some(one => wireKey(one) === key) ? [[text.objects.state, text.objects.failed]] : [],
    [text.links.capacity, there === home ? there : `${text.flow(a, b)} ${there}, ${text.flow(b, a)} ${home}`],
    ...wire.carriers.length ? [[text.objects.cables, ...list([...new Set(wire.carriers.map(one => one.address))].map(one => cableTo(link, one)))]] : [],
    ...beside.length ? [[text.objects.beside, ...list(beside.map(one => linkTo(link, one.identity, parallel.get(byEnds(one)).length > 1 ? one.label ?? `${one.identity[0]} · ${linkName(one.identity)}` : undefined)))]] : [],
  ])];
}

/** A chosen cable: its ends, length and sections, and the links that it carries. */
export function cableCard({ network, down, either, link, name }) {
  const cable = network.physical.find(one => one.address === name), failed = new Set(down.wires.map(wireKey));
  if (!cable) return [back(link, { cable: null }, text.objects.allLinks), element("p", { class: "note" }, text.nothing)];
  const same = one => isCable(one) && one !== cable && one.ends && cable.ends && tupleKey([...one.ends].sort()) === tupleKey([...cable.ends].sort()), beside = network.physical.filter(same);
  // A cable of several sections is cut with any of them. Of alternatives only one failed: `either` names them, and the
  // cable is down for sure if each of them cuts it.
  const own = [name, ...cable.segments], cut = own.filter(one => down.physical.includes(one)), ways = (down.either ?? []).map(set => set.filter(one => own.includes(one)));
  const state = cut.length ? cut[0] === name ? text.objects.failed : text.objects.section(cut.join(", "))
    : !ways.some(one => one.length) ? null : ways.every(one => one.length) ? text.objects.section(ways.map(one => one.join(", ")).join(text.loss.or)) : text.objects.either(either);
  return [back(link, { cable: null }, text.objects.allLinks), element("h3", {}, name), facts([
    ...cable.ends ? [[text.objects.ends, text.between(...cable.ends)]] : [],
    [text.objects.length, cable.length ? quantityText(cable.length, "number", true) : text.objects.unknown],
    ...state ? [[text.objects.state, state]] : [],
    ...cable.segments.length ? [[text.objects.sections, ...list(cable.segments.map(one => cableTo(link, one)))]] : [],
    ...cable.segment_of.length ? [[text.objects.within, ...list(cable.segment_of.map(one => cableTo(link, one)))]] : [],
    ...beside.length ? [[text.objects.beside, ...list(beside.map(one => cableTo(link, one.address)))]] : [],
  ]), element("h3", {}, text.objects.through(cable.wires.length)), element("table", { class: "facts", "aria-label": text.objects.through(cable.wires.length) }, element("tbody", {}, ...cable.wires.map(wire =>
    element("tr", {}, element("td", {}, linkTo(link, wire)), element("td", {}, wire[0]), element("td", {}, failed.has(wireKey(wire)) ? text.objects.failed : "")))))];
}
