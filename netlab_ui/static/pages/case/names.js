// The names of nodes and places of a case. A record names them by their addresses, and a place can have a name too.
import { element } from "../../frame/controls.js";

/**
 * Names from the places of a network. A node is called by the nearest named place that its address begins with and by the
 * rest of the address. A name that two places share does not tell them apart, so these keep their addresses.
 */
export function namesOf(places) {
  const count = Map.groupBy(places.filter(one => one.label), one => one.label);
  const labels = new Map([...count].flatMap(([label, [one, ...more]]) => more.length ? [] : [[one.id, label]]));
  function node(address) {
    const steps = address.split("/");
    for (let i = steps.length; i; i -= 1) {
      const label = labels.get(steps.slice(0, i).join("/"));
      if (label) return i < steps.length ? `${label}: ${steps.slice(i).join("/")}` : label;
    }
    return address;
  }
  return {
    node,
    /** A failed element with its ends, or itself, by name. */
    cause: one => one.ends ? { ...one, ends: one.ends.map(node) } : { ...one, address: node(one.address) },
    /** A name on the page, with the address in its tooltip. */
    show: address => node(address) === address ? address : element("span", { title: address }, node(address)),
  };
}

/** The addresses themselves. */
export const addresses = namesOf([]);

/** A tooltip: what the page says in addresses, where that is not what stands there, and what else belongs in it. */
export const tipOf = (inAddresses, said, more = null) => [inAddresses === said ? null : inAddresses, more].filter(Boolean).join("\n") || null;
