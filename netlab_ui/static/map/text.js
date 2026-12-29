// The words of the map.
import { numberFormat } from "../quantity.js";

const number = numberFormat({ maximumSignificantDigits: 4 });
const count = numberFormat();
const many = (n, one) => `${count(n)} ${one}${n === 1 ? "" : "s"}`;
const measured = (value, unit) => unit ? `${number(value)} ${unit}` : number(value);

export const text = {
  title: "Network", all: "All places", backTo: name => `Back to ${name}`, noPlace: "No place", more: n => `+ ${n}`,
  bare: n => many(n, "empty place"), undrawn: n => `${many(n, "link")} not drawn`,
  between: (a, b) => `${a} – ${b}`, along: (a, b) => `${a} → ${b}`,
  nodes: n => many(n, "node"), links: n => many(n, "link"), cables: n => many(n, "cable"),
  unplaced: names => `${text.noPlace}: ${names}`,
  omitted: ({ nodes, wires }) => `Not shown: ${many(nodes, "node")}, ${many(wires, "link")}`,
  layers: { title: "Layers", color: "Color", none: "None", as: "AS", capacity: "Link capacity", delay: "Link delay", utilization: "Link utilization", path: "Path", show: "Show" },
  overlays: { cables: "Cables", stacked: "Links above cables" },
  as: { name: asn => `AS ${asn}`, none: "No AS", between: "Between AS" },
  steps: (from, to, unit) => measured(from, "") + (to > from ? `–${measured(to, "")}` : "") + (unit ? ` ${unit}` : ""),
  loads: ["0–25%", "25–50%", "50–75%", "75–100%", "100%"],
  ways: { now: "Path", old: "Path before", blackhole: "Lost here", loop: "Loop" },
  failed: "Failed", failedCable: "Failed cable", either: "One of these failed", drained: "Drained", failedOrDrained: "Failed or drained", someFailed: (down, of, name = "Failed") => `${down} of ${of} ${name.toLowerCase()}`,
  downCount: n => `${n} down`, downLinks: n => `${many(n, "link")} down`,
  missing: "Traffic not received",
  load: (way, load, capacity, unit) => `${way}: ${number(load)} of ${measured(capacity, unit)}`,
  received: (got, want, unit) => `Received ${number(got)} of ${measured(want, unit)}`,
  zoomIn: "Zoom in", zoomOut: "Zoom out", fit: "Show the whole network", drawAnyway: "Draw anyway",
  credit: "Cities: GeoNames, CC BY 4.0", sources: "GeoNames, CC BY 4.0, shortened; airport codes: OurAirports; outlines: Natural Earth",
  source: name => `Source: ${name}`,
};
