// The network that `netlab.views.topology_view` gives, in the shape that levels, colors and edits read: one entry for
// each place, cable, node and link, with the key path of its record in the file.
import { readTupleKey, tupleKey } from "../identity.js";
const step = one => one !== null && typeof one === "object" ? String(one.position ?? one.value) : one;
const written = (item, field = "address") => item.fields[field]?.places[0] ?? null;
const record = item => {
  const place = written(item);
  return { path: place ? place.key_path.map(step) : null, source: place?.source ?? null, line: place?.line ?? null, others: item.fields.address?.other_objects ?? 0 };
};
/** The point that an object states itself. A node in a place takes the point of the place, and `levels.js` finds it there. */
const point = ({ geo_location: at }) => at && at.inherited_from === null
  ? { lat: at.latitude, lon: at.longitude } : { lat: null, lon: null };
const amount = quantity => quantity === null ? null : quantity.approx;

/** One value for both directions of a link, or a pair when they differ. Null when a direction has none. */
function both(directions, field) {
  const [a, b] = directions.map(one => one[field]);
  return a === null || b === null ? null : a.exact === b.exact ? a.approx : [a.approx, b.approx];
}

export const wireKey = tupleKey;
export function readWireKey(key) {
  const identity = readTupleKey(key);
  return identity?.length === 3 && identity.every(part => typeof part === "string") ? identity : null;
}

/** A checked record's drawing carries no editor provenance. Its references index one table of addresses. */
export function recordNetworkOf({ names, nodes, wires, places, cables, units, map_group_chord, data_sources: dataSources, node_names: nodeNames, place_names: placeNames }) {
  const name = index => names[index];
  const called = rows => rows.map(([id, city, text]) => ({ id: name(id), city: name(city), text }));
  const point = coords => ({ lat: coords?.[0] ?? null, lon: coords?.[1] ?? null });
  const leaves = [], holders = [];
  for (const [id, place, coords, asn, leaf] of nodes) {
    (leaf ? leaves : holders).push({ id: name(id), place: name(place) ?? null, ...point(coords), asn });
  }
  return {
    places: places.map(([id, coords, mapPoint, title]) => ({ id: name(id), ...point(coords), mapPoint, title, label: title?.replaceAll("--", "–") ?? null })),
    cables: cables.map(([id, ends, segments]) => ({ id: name(id), ends: ends.map(name), segments: segments.map(name) })),
    nodes: leaves, holders,
    links: wires.map(([id, a, b, capacity, delay]) => {
      const wire = [name(id), name(a), name(b)];
      return { key: wireKey(wire), id: wire[0], a: wire[1], b: wire[2], wire, capacity, delay };
    }),
    nodeNames: called(nodeNames), placeNames: called(placeNames),
    units, mapGroupChord: map_group_chord, dataSources,
  };
}

/** Reads a view. Objects that it left out for their number are counted in `omitted`. */
export function networkOf(view) {
  const cable = item => item.ends !== null || item.segments.length > 0;
  const places = view.physical.filter(item => !cable(item)).map(item => ({ id: item.address, ...record(item), ...point(item), mapPoint: item.map_point, label: item.name?.replaceAll("--", "–") ?? null, kind: item.kind ?? null }));
  const cables = view.physical.filter(cable).map(item => ({
    id: item.address, ...record(item), ends: item.ends ?? [], segments: item.segments,
    length: amount(item.length), kind: item.kind ?? null, ratedCapacity: item.rated_capacity ?? null,
    // Only the drawing of a model says which links lie on a cable in part. A record does not.
    over: item.wires.map(wireKey), partly: item.partly?.map(wireKey) ?? null,
  }));
  const named = item => ({
    id: item.address, ...record(item), ...point(item), place: item.site, asn: item.asn, ebgp_export: item.ebgp_export ?? null, allowas_in: item.allowas_in ?? null, role: item.role, family: item.family, fields: item.fields,
  });
  const nodes = view.nodes.filter(item => item.is_leaf).map(named), holders = view.nodes.filter(item => !item.is_leaf).map(named);
  const links = view.wires.map(item => {
    const [id, a, b] = item.identity;
    return {
      key: wireKey(item.identity), id, a, b, wire: item.identity, ...record(item),
      capacity: both(item.directions, "capacity"), delay: both(item.directions, "delay"),
      over: [...new Set(item.carriers.map(one => one.address))].sort(),
    };
  });
  const units = Object.fromEntries(["rate", "time", "length"].map(name => [name, view.units[name].effective]));
  return { places, cables, nodes, holders, links, units, omitted: view.omitted, mapGroupChord: view.map_group_chord, dataSources: view.data_sources };
}
