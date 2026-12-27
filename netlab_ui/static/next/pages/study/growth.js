// How far the traffic can grow, and which links hold it. Where NetLab did not establish them, the table says so.
import { element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { metricName } from "../../metrics/metric.js";
import { quantityText } from "../../../quantity.js";
import { over, placeOf } from "./names.js";
import { text } from "./text.js";

const words = text.growth;
const times = value => quantityText(value, "ratio"), amount = value => quantityText(value, "number", true);

export function limits({ bottleneck, axis, variants }, link) {
  if (!bottleneck) return "";
  const named = bottleneck.boundaries.flatMap(group => group.rows.map(row => ({ ...row, name: group.name }))), rows = [...named, ...bottleneck.unnamed];
  const place = row => Object.entries(row.coordinates).filter(([name]) => name !== axis).map(([name, value]) => `${name} ${value}`).join(", ");
  const rank = row => placeOf(variants, row.variant_key);
  const unknown = row => row.status === "established" ? "" : element("p", { class: "unknown" }, row.text[0][0].toUpperCase() + row.text[0].slice(1));
  const corridor = one => element("li", {}, `${one.ends.join(" – ")}: ${quantityText(one.load)} / ${amount(one.capacity)}`);
  const tight = ({ boundary, name, ref }) => boundary ? element("details", {}, element("summary", {}, name), element("ul", { "aria-label": words.corridors }, ...boundary.corridors.map(corridor)), ref && link(ref) ? element("a", { href: link(ref) }, words.healthy) : "") : "";
  const names = [text.variant, "", metricName("alpha_star"), metricName("boundary"), tip(element("span", { class: "metric-label" }, words.allow), words.allowTip), words.capacity, words.needed];
  return element("section", {}, element("h2", {}, words.limits), element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words.limits },
    element("thead", {}, element("tr", {}, ...names.map(one => element("th", { scope: "col" }, one)))),
    element("tbody", {}, ...rows.sort((a, b) => rank(a) - rank(b)).map(row => element("tr", {}, element("th", { scope: "row" }, variants[rank(row)].label), element("td", { class: "place" }, place(row)), element("td", { class: "number" }, times(row.scale)),
      element("td", {}, unknown(row), tight(row)), element("td", { class: "number" }, times(row.boundary?.limit)), element("td", { class: "number" }, amount(row.boundary?.capacity)), element("td", { class: "number" }, amount(row.boundary?.needed_next))))))));
}

/** What the capacity of one variant adds to the baseline, and at what cost. `choice` has the other variants. */
export function added({ extra_capacity: found, variants }, choice) {
  if (!found) return "";
  const [before, after] = [found.before_key, found.after_key].map(key => variants[placeOf(variants, key)].label);
  return element("section", {}, element("h2", {}, words.added(after, before)), choice, element("dl", { class: "facts" }, ...found.fields.flatMap(one =>
    [element("dt", {}, one.label), element("dd", {}, tip(element("span", {}, one.text ?? amount(one.value)), one.notes.join(" · ")), one.value ? over({ used: one.pairs.usable, planned: one.pairs.planned }, text.effect.few) : "")])));
}
