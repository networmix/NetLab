// How far the traffic can grow, and which links hold it. Where NetLab did not establish them, the table says so.
import { element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { metricName } from "../../metrics/metric.js";
import { distinctTexts, quantityText, unitText } from "../../quantity.js";
import { over, placeOf } from "./names.js";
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
  const unknown = row => row.status === "established" ? "" : element("p", { class: "unknown" }, row.text[0][0].toUpperCase() + row.text[0].slice(1));
  const way = (ends, direction) => (direction === "in" ? ends.toReversed() : ends).join(" → ");
  const corridor = direction => one => element("li", {}, `${way(one.ends, direction)}: ${quantityText(one.load)} / ${amount(one.capacity)}`);
  const tight = ({ boundary, name }) => boundary ? element("details", {}, element("summary", {}, name), element("ul", { "aria-label": words.corridors }, ...boundary.corridors.map(corridor(boundary.direction)))) : "";
  const largest = row => { const href = row.scale && link(row.ref); return href ? element("a", { href }, times(row.scale)) : times(row.scale); };
  const names = [text.variant, "", metricName("alpha_star"), metricName("boundary"), tip(element("span", { class: "metric-label" }, words.allow), words.allowTip), words.capacity, words.needed];
  return element("section", {}, element("h2", {}, words.limits), element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words.limits },
    element("thead", {}, element("tr", {}, ...names.map(one => element("th", { scope: "col" }, one)))),
    element("tbody", {}, ...rows.sort((a, b) => rank(a) - rank(b)).map(row => element("tr", {}, element("th", { scope: "row" }, variants[rank(row)].label), element("td", { class: "place" }, place(row)), element("td", { class: "number" }, largest(row)),
      element("td", {}, unknown(row), tight(row)), element("td", { class: "number" }, times(row.boundary?.limit)), element("td", { class: "number" }, amount(row.boundary?.capacity)), element("td", { class: "number" }, lacks(row))))))));
}

/** A reason of NetLab with the name that Model gives to the field of the file in it. */
export const noteOf = note => note.replace("units.resolution", words.step);

/** What the capacity of one variant adds to the baseline, and at what cost. `choice` has the other variants. */
export function added({ extra_capacity: found, variants }, choice) {
  if (!found) return "";
  const [before, after] = [found.before_key, found.after_key].map(key => variants[placeOf(variants, key)].label);
  return element("section", {}, element("h2", {}, words.added(after, before)), choice, element("dl", { class: "facts" }, ...found.fields.flatMap(one =>
    [element("dt", {}, one.label), element("dd", {}, tip(element("span", {}, one.text ?? amount(one.value)), one.notes.map(noteOf).join(" · ")), one.value ? over({ used: one.pairs.usable, planned: one.pairs.planned }, text.effect.few) : "")])));
}
