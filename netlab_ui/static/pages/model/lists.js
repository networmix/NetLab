// The panel with all places, nodes, links, cables or demands of a kind, to find one by its name.
import { button, element, input } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { cableName, linksOver } from "../../editing/routes.js";
import { text } from "./text.js";

const words = text.outline, most = 200;
const number = (value, unit) => value == null ? "" : `${[value].flat().map(one => one.toLocaleString("en-US")).join(" / ")} ${unit}`;

/** A cable, or the links over it when it is a route of other cables, which are drawn in its place. */
function cableObject(view, { id, segments }) {
  if (!segments.length) return { kind: "physical", address: id };
  const links = linksOver(view, id).map(({ link }) => link.wire);
  return links.length > 1 ? { kind: "wires", address: links } : links.length ? { kind: "wire", address: links[0] } : null;
}

/** All objects of a kind: { label, note, object }, where `object` is what the drawing shows for it, or null. */
export function objectsOf(view, what) {
  const names = new Map(view.places.map(one => [one.id, one.label ?? one.id])), sites = new Map(view.nodes.map(one => [one.id, one.place])), place = id => names.get(sites.get(id)) ?? id;
  const ends = names => names.length === 1 ? place(names[0]) : text.status.nodes(names.length);
  if (what === "places") return view.places.map(one => ({ label: names.get(one.id), note: one.label ? one.id : "", object: { kind: "physical", address: one.id } }));
  if (what === "nodes") return view.nodes.map(one => ({ label: one.id, note: names.get(one.place) ?? "", object: { kind: "node", address: one.id } }));
  if (what === "links") return view.links.map(one => ({ label: text.link.between(one.a, one.b), name: one.id, note: number(one.capacity, view.units.rate), object: { kind: "wire", address: one.wire } }));
  if (what === "cables") return view.cables.map(one => ({ label: cableName(one.id), note: number(one.length, view.units.length), get object() { return cableObject(view, one); } }));
  const set = what.slice("demands/".length);
  return view.demands.filter(({ name }) => name === set || name.startsWith(`${set}/`)).sort((a, b) => (b.rate ?? 0) - (a.rate ?? 0))
    .map(one => ({ label: `${ends(one.from)} → ${ends(one.to)}`, name: one.name, note: number(one.rate, view.units.rate), object: one.from.length === 1 ? { kind: "node", address: one.from[0] } : null }));
}
const plain = said => said.toLowerCase().replaceAll("-", " ");
/** The objects whose label or name has the typed text. */
export const matching = (all, typed) => { const query = plain(typed.trim()); return all.filter(one => plain(`${one.label} ${one.name ?? ""} ${one.note}`).includes(query)); };

export function createLists(desk) {
  /** The panel for "places", "nodes", "links", "cables", or a set of demands as "demands/default". */
  return what => {
    const title = element("h3", {}, words.counted[what] ?? what.slice("demands/".length));
    if (!desk.checked) return [title, element("p", { class: "note" }, desk.drawingStatus)];
    const { view } = desk, all = objectsOf(view, what), { omitted } = view;
    // NetLab leaves out cables and places together, and demands of all sets, so the number says what it counts.
    const [kind, left] = { places: ["physical", omitted.physical], cables: ["physical", omitted.physical], nodes: ["nodes", omitted.nodes], links: ["links", omitted.wires] }[what] ?? ["demands", omitted.demands];
    const box = input({ placeholder: text.find.any, "aria-label": text.find.any }), rows = element("div", { class: "menu-list tall" });
    const fill = () => {
      const hit = matching(all, box.value);
      rows.replaceChildren(...hit.slice(0, most).map(one => {
        const node = button(one.label, () => { if (one.object) desk.find(one.object); }, { title: one.name ?? null, disabled: one.object ? null : "" });
        node.append(element("small", {}, one.note));
        return node;
      }), ...hit.length > most ? [element("p", { class: "note" }, text.more(hit.length - most))] : hit.length ? [] : [element("p", { class: "note" }, text.find.nothing)]);
    };
    box.addEventListener("input", fill);
    fill();
    return [title, left ? element("p", { class: "note" }, tip(element("span", {}, text.notListed(text.elements[kind](left))), text.notListedTip)) : "", box, rows];
  };
}
