import { element } from "../../frame/controls.js";
import { createMap } from "../../map/map.js";
import { recordNetworkOf, wireKey } from "../../map/network.js";
import { quantityText } from "../../quantity.js";
import { same } from "./names.js";
import { text } from "./text.js";

const words = text.maps;
const share = number => quantityText(number, "percent");

export function mapTarget(answer, chosen, growth, question) {
  if (growth) {
    const design = answer.extra_capacity?.after_key ?? chosen?.variant_key;
    const limits = answer.bottleneck?.boundaries.flatMap(one => one.rows) ?? [];
    const rows = limits.filter(row => row.variant_key === design && (!question || row.question === question));
    const row = rows.find(one => one.status === "established") ?? rows[0];
    const ref = row?.ref;
    const record = chosenRecord(answer, ref);
    return record && { record, ref, row };
  }
  const found = chosen && answer.sources.find(one => same(one.variant, chosen.variant));
  const ref = found?.rows.find(one => one.map_refs?.length)?.worst.ref;
  const record = chosenRecord(answer, ref);
  return record && { record, ref, found };
}

function chosenRecord(answer, ref) {
  return ref && answer.variants.flatMap(one => one.rows).find(row => row.revision === ref.record_revision)?.record;
}

export async function readMap(target, read) {
  const { record: id, ref, row } = target, revision = ref.record_revision;
  const prepared = await read("/screens/record", { id, revision, view: "record_map" });
  const network = recordNetworkOf(prepared);
  if (!row) return { network };
  const { scale } = await read("/screens/record", { id, revision, view: "failure", question: ref.question });
  return { network, wires: (scale?.bottleneck?.boundary?.corridors ?? []).flatMap(one => one.wires).map(wireKey) };
}

export function drawing(room, { network, wires }, target) {
  const map = createMap(room, { network, layers: { color: null }, drawingFallback: () => words.tooLarge });
  if (target.row) {
    const marked = new Set(wires);
    const placed = map.level.bundles.some(bundle => bundle.a.spot && bundle.b.spot && bundle.links.some(one => marked.has(one.key)));
    if (!placed) { map.destroy(); room.append(element("p", { class: "note" }, words.noGeometry)); return null; }
    map.mark(marked);
    room.append(element("p", { class: "note" }, words.boundary(
      Object.entries(target.row.coordinates).map(([name, value]) => `${name} ${value}`).join(" · "),
      target.row.status === "established")));
    return map;
  }

  const lookup = new Map(), key = (kind, id) => JSON.stringify([kind, id]);
  for (const row of target.found.rows) for (const ref of row.map_refs ?? []) {
    const name = key(ref.kind, ref.id);
    if (!lookup.has(name)) lookup.set(name, row);
  }
  const mapped = new Set();
  const measure = (keys, note = false) => {
    const list = keys.flatMap(one => lookup.has(one) ? [lookup.get(one)] : []);
    if (note) list.forEach(one => mapped.add(one.key));
    const row = list.reduce((best, one) => !best || one.share.approx > best.share.approx ? one : best, null);
    return row && { share: row.share.approx, label: words.mark(row.label, share(row.share), share(row.alone)) };
  };
  const bundle = (items, note) => measure(items.map(one => key("wire", one.wire)), note);
  const cable = (items, note) => measure(items.map(one => key("physical", one.id)), note);
  const item = (items, place, note) => measure([...items.map(one => key("node", one.id)), key("physical", place)], note);
  for (const one of map.level.bundles) if (one.a.spot && one.b.spot) bundle(one.links, true);
  for (const one of map.level.cables) if (one.a.spot && one.b.spot) cable(one.cables, true);
  for (const one of map.level.items) if (one.spot) item(one.nodes, one.placeId, true);
  if (!mapped.size) { map.destroy(); room.append(element("p", { class: "note" }, words.noGeometry)); return null; }
  map.measure({ bundle, cable, item });
  room.append(element("p", { class: "note" }, words.coverage(mapped.size, target.found.count)));
  return map;
}
