// A model made of what NetLab has read in a list of links: { document, places }. The document has the units, nodes and
// links, and a place has nodes that stand near each other, which the map shows as one mark.
import { linkName, newDomain } from "./changes.js";
import { free } from "./draft.js";
import { kilometres } from "./levels.js";
import { flow, written } from "./yaml.js";

const reach = 40, degree = 111;  // How far a city can give its name, and how many kilometres a degree of latitude has.

/** The name of a place: that of a large city near it, and otherwise that of its first node. */
function called(spot, first, cities) {
  let best = null, most = 0;
  for (const city of cities) {
    if (Math.abs(city.lat - spot[0]) * degree > reach) continue;
    // A large city wins over its suburbs, unless it is much farther away.
    const far = kilometres(spot, [city.lat, city.lon]), weight = city.people / (1 + far);
    if (far <= reach && weight > most) { best = city; most = weight; }
  }
  return best ? best.name.replace(/[^\p{L}\p{N}_]+/gu, "-").replace(/^-+|-+$/g, "") : `${first}-site`;
}

/** What the answer about a list holds: its places with their names, the numbers of nodes and links, and what the list does not say. */
export function listed({ counts, places: groups }, { cities }) {
  const taken = new Set(), places = groups.map(({ nodes, center }) => {
    const name = free(center ? called(center, nodes[0], cities) : `${nodes[0]}-site`, taken);
    taken.add(name);
    return { name, nodes, ...center ? { lat: center[0], lon: center[1] } : {} };
  });
  return { places, nodes: counts.nodes, links: counts.links, without: counts.missing };
}

/** The text of the model. `capacity` is for the links without one, in `unit` if the list has no capacity at all. */
export function modelText(answer, { cities, capacity, unit }) {
  const { places, links: count, without } = listed(answer, { cities }), { document } = answer, { nodes, links } = document.network;
  const home = new Map(places.flatMap(one => one.nodes.map(node => [node, one.name]))), taken = new Set(), lines = (entries, value) => entries.map(([name, one]) => `    ${written(name)}: ${flow(value(name, one))}`);
  const rows = Object.values(links).map(one => {
    const name = linkName(...one.ends, taken);
    taken.add(name);
    return [name, { ...one, capacity: one.capacity ?? capacity }];
  });
  return [
    `units: ${flow({ ...document.units, ...unit && without.capacity === count ? { rate: unit } : {} })}`,
    ...places.length ? ["physical:", ...places.map(({ name, lat, lon }) => `  ${written(name)}: ${flow(lat === undefined ? {} : { "attrs.lat": lat, "attrs.lon": lon })}`)] : [],
    "network:", "  nodes:", ...lines(Object.entries(nodes), name => home.has(name) ? { location: home.get(name) } : {}),
    "  links:", ...lines(rows, (name, one) => one),
    "domains:", `  net: ${flow(newDomain)}`,
  ].join("\n") + "\n";
}
