// The names of nodes and places of a case. The answer about the network has them, by the cities that hold them, and this
// page only shows them. What has no name there keeps its address.
import { element } from "../../frame/controls.js";

/** The names in the network of `recordNetworkOf`. */
export function namesOf({ nodes, holders, places, nodeNames, placeNames }) {
  const titles = new Map(places.map(one => [one.id, one.title])), sites = new Map([...nodes, ...holders].map(one => [one.id, one.place]));
  const read = list => {
    const rows = new Map(list.map(one => [one.id, one])), called = address => rows.get(address)?.text ?? address;
    return {
      called,
      show: address => called(address) === address ? address : element("span", { title: address }, called(address)),
      /** Where a search looks, as that of the server does. Two cities can share the name that they are found by. */
      words(address) {
        const title = titles.get(rows.get(address)?.city);
        return [address, list === nodeNames && sites.get(address), title, title?.replaceAll("--", "–"), called(address)].filter(Boolean);
      },
    };
  };
  const node = read(nodeNames), place = read(placeNames);
  return {
    node: node.called, show: node.show, words: node.words,
    place: place.called, showPlace: place.show, placeWords: place.words,
    /** A failed element with its ends, or itself, by name. A cable has none. */
    cause: one => one.ends ? { ...one, ends: one.ends.map(node.called) } : one.kind === "node" ? { ...one, address: node.called(one.address) } : one.kind === "place" ? { ...one, address: place.called(one.address) } : one,
  };
}

/** The addresses themselves. */
export const addresses = namesOf({ nodes: [], holders: [], places: [], nodeNames: [], placeNames: [] });

/** A tooltip: what the page says in addresses, where that is not what stands there, and what else belongs in it. */
export const tipOf = (inAddresses, said, more = null) => [inAddresses === said ? null : inAddresses, more].filter(Boolean).join("\n") || null;
