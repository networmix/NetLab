// How far the traffic can grow, and which links hold it. Where NetLab did not establish them, the table says so.
import { element, select } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { metricName } from "../../metrics/metric.js";
import { distinctTexts, quantityText, unitText } from "../../quantity.js";
import { over, placeOf, variantHeading } from "./names.js";
import { text } from "./text.js";

const words = text.growth;
const times = value => quantityText(value, "ratio"), amount = value => quantityText(value, "number", true);

/** What has to cross the boundary at the next scale, in as many digits as tell it from the capacity. */
function lacks({ boundary, next_scale: next }) {
  if (!boundary) return "–";
  const [, asked] = distinctTexts(boundary.capacity, boundary.needed_next);
  return words.asked(`${asked} ${unitText(boundary.needed_next.unit)}`, times(next));
}

/** `link` gives the address of the network at the largest scale that fits. */
export function limits({ bottleneck, axis, variants }, link) {
  if (!bottleneck) return "";
  const named = bottleneck.boundaries.flatMap(group => group.rows.map(row => ({ ...row, name: group.name }))), rows = [...named, ...bottleneck.unnamed];
  const place = row => Object.entries(row.coordinates).filter(([name]) => name !== axis).map(([name, value]) => `${name} ${value}`).join(", ");
  const rank = row => placeOf(variants, row.variant_key);
  const status = row => row.status === "established"
    ? element("span", {}, words.proof)
    : element("p", { class: "unknown" }, tip(element("span", {}, row.boundary ? words.nearest : words.unknown), row.text.join(" · ")));
  const way = (ends, direction) => (direction === "in" ? ends.toReversed() : ends).join(" → ");
  const corridor = direction => one => element("li", {}, `${way(one.ends, direction)}: ${quantityText(one.load)} / ${amount(one.capacity)}`);
  const tight = ({ boundary, name }) => boundary ? element("details", {}, element("summary", {}, name), element("ul", { "aria-label": words.corridors }, ...boundary.corridors.map(corridor(boundary.direction)))) : "";
  const largest = row => { const href = row.scale && link(row.ref); return href ? element("a", { href }, times(row.scale)) : times(row.scale); };
  const names = [text.variant, text.question, "", metricName("alpha_star"), metricName("boundary"), tip(element("span", { class: "metric-label" }, words.allow), words.allowTip), words.capacity, words.needed];
  return element("section", {}, element("h2", {}, words.limits), element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words.limits },
    element("thead", {}, element("tr", {}, ...names.map(one => element("th", { scope: "col" }, one)))),
    element("tbody", {}, ...rows.sort((a, b) => rank(a) - rank(b)).map(row => element("tr", {}, element("th", { scope: "row" }, variantHeading(axis, variants[rank(row)])), element("td", {}, row.question), element("td", { class: "place" }, place(row)), element("td", { class: "number" }, largest(row)),
      element("td", {}, status(row), tight(row)), element("td", { class: "number" }, times(row.boundary?.limit)), element("td", { class: "number" }, amount(row.boundary?.capacity)), element("td", { class: "number" }, lacks(row))))))));
}

/** A reason of NetLab with the name that Model gives to the field of the file in it. */
export const noteOf = note => note.replace("units.resolution", words.step);

/** Which run a boundary is of, and whether it is proven. */
const boundaryOf = row => words.boundary(Object.entries(row.coordinates).map(([name, value]) => `${name} ${value}`).join(" · "), row.status === "established");

/** What the colors of the map with a boundary mean. The page takes it away with the drawing. */
export const sidesKey = (row = null) => element("p", { class: "keys map-sides" }, ...["side", "across"].map(kind =>
  tip(element("span", {}, element("i", { class: kind }), words[kind]), row && boundaryOf(row))));

/** The capacity and load between each pair of places on the boundary. */
export function tightest(rows, target, boundary, network, choose, link) {
  if (!rows.length) return "";
  const row = target ?? rows[0], scale = times(row.scale);
  const point = one => Object.entries(one.coordinates).filter(([axis]) => axis !== row.axis)
    .map(([name, value]) => `${name} ${value}`).join(" · ");
  const options = rows.map(one => [one.row, [point(one), times(one.scale)].filter(Boolean).join(" · ")]);
  const seed = select(options, row.row);
  seed.addEventListener("change", () => choose(seed.value));
  const titles = new Map(network?.places.map(place => [place.id, place.label]));
  const lines = (boundary?.corridors ?? []).map(corridor => {
    const places = corridor.refs.map(({ kind, id }, i) => kind === "physical" && titles.get(id) || corridor.ends[i]);
    const label = (boundary.direction === "in" ? places.toReversed() : places).join(" – ");
    const lines = corridor.links.map(one => [one.wire[0], `${one.from} → ${one.to}`]);
    return element("tr", {},
      element("th", { scope: "row" }, tip(element("span", {}, label), words.linkCount(lines.length), { lines, scroll: true })),
      element("td", { class: "number" }, quantityText(corridor.capacity)),
      element("td", { class: "number" }, quantityText(corridor.load)));
  });
  const unit = boundary?.capacity?.unit;
  const total = boundary && element("tr", { class: "sum" }, element("th", { scope: "row" }, words.total),
    element("td", { class: "number" }, quantityText(boundary.capacity)), element("td", { class: "number" }, quantityText(boundary.load)));
  const address = row.scale && link(row.ref);
  const header = element("div", { class: "tightest-scales" }, rows.length > 1 ? element("label", { class: "picker" },
    element("span", {}, text.run), seed) : "", address ? element("a", { href: address }, words.openScale(scale)) : "");
  const table = lines.length ? element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words.selectedBoundary },
    element("thead", {}, element("tr", {}, ...[words.corridors, words.amount(words.capacity, unit), words.amount(words.load(scale), unit)]
      .map(name => element("th", { scope: "col" }, name)))),
    element("tbody", {}, ...lines, ...(boundary.corridors.length === boundary.corridor_count ? [total] : [])))) : "";
  const proof = tip(element("span", {}, row.status === "established" ? words.proof : words.unproven), row.text.join(" · "));
  return element("section", { class: "tightest" }, element("h2", {}, words.limits), header, table,
    boundary || proof ? element("p", { class: "note" }, boundary ? tip(element("span", {}, `${words.allow} `, element("strong", {}, times(boundary.limit))), `${boundaryOf(row)}. ${words.allowTip}`) : "",
      boundary && proof ? " · " : "", proof) : "", boundary ? sidesKey() : "");
}

/** What the capacity of one variant adds to the baseline, and at what cost. `choice` has the other variants. */
export function added({ extra_capacity: found, variants, axis }, choice) {
  if (!found) return "";
  const [before, after] = [found.before_key, found.after_key].map(key => variantHeading(axis, variants[placeOf(variants, key)]));
  return element("section", {}, element("h2", {}, words.added(after, before)), choice, element("dl", { class: "facts" }, ...found.fields.flatMap(one =>
    [element("dt", {}, one.label), element("dd", {}, tip(element("span", {}, one.text ?? amount(one.value)), one.notes.map(noteOf).join(" · ")), one.value ? over({ used: one.pairs.usable, planned: one.pairs.planned }, text.effect.few) : "")])));
}
