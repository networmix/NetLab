// What the variants cost and draw, part by part. The parts are those of the run in the middle, so they add up to its total.
import { element, segmented } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { quantityText } from "../../../quantity.js";
import { swatch } from "./marks.js";
import { over } from "./names.js";
import { text } from "./text.js";

const words = text.equipment;
const kinds = { cost: "capex", power: "power" };

export function equipment({ cost, variants }, { shows, choose }) {
  const kind = kinds[shows] && cost[kinds[shows]].status === "ready" ? shows : "cost", found = cost[kinds[kind]];
  const key = value => JSON.stringify(value), columns = found.variants.map(one => ({ ...one, at: variants.findIndex(each => each.label === String(one.variant)), run: found.runs.find(run => run.row === one.bounds[0].row) }));
  const parts = new Map(columns.flatMap(one => one.run.parts.map(part => [key(part.key), part.label])));
  const cells = value => columns.map(one => element("td", { class: "number" }, ...[value(one)].flat()));
  const row = (name, value, options = {}) => element("tr", options, element("th", { scope: "row" }, name), ...cells(value));
  const amount = value => quantityText(value, "number", true);
  return element("section", {}, element("div", { class: "bar-line" }, segmented(words.shown, Object.keys(kinds).filter(id => cost[kinds[id]].status === "ready").map(id => ({ id, label: words[id] })), kind, choose)),
    element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words[kind] },
      element("thead", {}, element("tr", {}, element("th", { scope: "col" }, words.part), ...columns.map(one => element("th", { scope: "col", class: "number" }, swatch(one.at), String(one.variant))))),
      element("tbody", {}, row(words.median, one => [amount(one.total), over(one.runs)], { class: "sum" }),
        ...[...parts].map(([id, label]) => row(label, one => quantityText(one.run.parts.find(part => key(part.key) === id)?.value))),
        row(tip(element("span", { class: "metric-label" }, words.total), words.partsTip), one => [amount(one.run.total), element("small", {}, words.at(one.bounds[0].point))], { class: "sum" })))));
}
