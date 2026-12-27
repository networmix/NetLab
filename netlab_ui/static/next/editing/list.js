// A model made of a list of links that NetLab has read: { units, network: { nodes, links } }. The list has names,
// links and perhaps coordinates. Nodes that stand near each other get one place, which the map shows as one mark.
import { linkName } from "./changes.js";
import { free } from "./draft.js";
import { kilometres } from "./levels.js";
import { flow, written } from "./yaml.js";

const reach = 40, degree = 111;  // How far a city can give its name, and how many kilometres a degree of latitude has.

/** Nodes with coordinates in groups, in which each is within `near` km of another one of the group. */
function groups(nodes, near) {
  const all = Object.entries(nodes).flatMap(([name, { attrs }], order) => attrs ? [{ name, order, spot: [attrs.lat, attrs.lon] }] : []).sort((a, b) => a.spot[0] - b.spot[0]);
  const parent = new Map(all.map(one => [one, one]));
  const head = one => { while (parent.get(one) !== one) { parent.set(one, parent.get(parent.get(one))); one = parent.get(one); } return one; };
  all.forEach((one, i) => {
    for (let k = i + 1; k < all.length && (all[k].spot[0] - one.spot[0]) * degree <= near + 1; k += 1) {
      if (head(one) !== head(all[k]) && kilometres(one.spot, all[k].spot) <= near) parent.set(head(one), head(all[k]));
    }
  });
  return [...Map.groupBy(all, head).values()].map(group => group.sort((a, b) => a.order - b.order)).sort((a, b) => a[0].order - b[0].order);
}

const mean = values => Number((values.reduce((sum, one) => sum + one, 0) / values.length).toFixed(4));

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

/** What a list holds: the places that its nodes get, the numbers of nodes and links, and what the list does not say. */
export function listed({ network: { nodes, links } }, { near, cities }) {
  const taken = new Set(), places = groups(nodes, near).map(group => {
    const lat = mean(group.map(one => one.spot[0])), lon = mean(group.map(one => one.spot[1])), name = free(called([lat, lon], group[0].name, cities), taken);
    taken.add(name);
    return { name, lat, lon, nodes: group.map(one => one.name) };
  });
  const all = Object.values(links);
  return { places, nodes: Object.keys(nodes).length, links: all.length,
    without: { capacity: all.filter(one => one.capacity === undefined).length, coordinates: Object.values(nodes).filter(one => !one.attrs).length } };
}

/** The text of the model. `capacity` is for the links without one, in `unit` if the list has no capacity at all. */
export function modelText(document, { near, cities, capacity, unit }) {
  const { places, links: count, without } = listed(document, { near, cities }), { nodes, links } = document.network;
  const home = new Map(places.flatMap(one => one.nodes.map(node => [node, one.name]))), taken = new Set(), lines = (entries, value) => entries.map(([name, one]) => `    ${written(name)}: ${flow(value(name, one))}`);
  const rows = Object.values(links).map(one => {
    const name = linkName(...one.ends, taken);
    taken.add(name);
    return [name, { ...one, capacity: one.capacity ?? capacity }];
  });
  return [
    `units: ${flow({ ...document.units, ...unit && without.capacity === count ? { rate: unit } : {} })}`,
    ...places.length ? ["physical:", ...places.map(({ name, lat, lon }) => `  ${written(name)}: ${flow({ "attrs.lat": lat, "attrs.lon": lon })}`)] : [],
    "network:", "  nodes:", ...lines(Object.entries(nodes), name => home.has(name) ? { location: home.get(name) } : {}),
    "  links:", ...lines(rows, (name, one) => one),
  ].join("\n") + "\n";
}

/** The format of a pasted list, as the reader of NetLab has to be told: "gml", "csv" or "text". */
export function formatOf(list) {
  if (/\bgraph\s*\[/.test(list)) return "gml";
  return list.split("\n").find(line => line.trim() && !line.trim().startsWith("#"))?.includes(",") ? "csv" : "text";
}
