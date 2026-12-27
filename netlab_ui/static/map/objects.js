// The objects of a drawing by their addresses: { kind: "node" | "wire" | "physical", address }. A mark or a line for
// several nodes or links has the kind "nodes" or "wires" and a list of addresses.
import { levelOf } from "../editing/levels.js";
import { wireKey } from "./network.js";
import { drawingPath, sameStep } from "./path.js";

/** What a mark, a line or a cable of the drawing stands for, with the addresses of `topology_view`. */
export function objectOf(drawn) {
  if (drawn.links) return drawn.links.length === 1 ? { kind: "wire", address: drawn.links[0].wire } : { kind: "wires", address: drawn.links.map(link => link.wire) };
  if (drawn.cables) return { kind: "physical", address: drawn.cables[0].id };
  if (drawn.placeId) return { kind: "physical", address: drawn.placeId };
  return drawn.nodes.length === 1 ? { kind: "node", address: drawn.nodes[0].id } : { kind: "nodes", address: drawn.nodes.map(node => node.id) };
}

/** What shows an object in a level of the drawing, or undefined when it is somewhere else. */
export function drawnOf(now, object) {
  if (!object) return undefined;
  const { kind, address } = object, first = ["nodes", "wires"].includes(kind) ? address[0] : address;
  if (kind === "node" || kind === "nodes") return now.items.find(item => item.nodes.some(node => node.id === first));
  if (kind === "wire" || kind === "wires") return now.bundles.find(bundle => bundle.links.some(link => link.key === wireKey(first)));
  return now.items.find(item => item.placeId === address) ?? now.cables.find(group => group.cables.some(cable => cable.id === address))
    ?? now.items.find(item => item.placeId && address.startsWith(`${item.placeId}/`));
}

/** The path of the level where an object stands by itself. A link or a cable is drawn where the paths of its ends part. */
export function placeOf(index, { kind, address }) {
  const steps = id => drawingPath("place", id), trail = name => index.byName.get(name)?.trail ?? [];
  if (kind === "node") return levelOf(trail(address));
  const [first] = ["wires", "nodes"].includes(kind) ? address : [address];
  if (kind === "nodes") return levelOf(trail(first));
  const ends = kind === "physical" ? index.view.cables.find(cable => cable.id === address)?.ends.map(steps) : first.slice(1).map(trail);
  if (ends?.length !== 2) return levelOf(steps(address));
  const [a, b] = ends;
  const apart = a.findIndex((step, i) => !sameStep(step, b[i]));
  return apart < 0 ? a : a.slice(0, apart);
}
