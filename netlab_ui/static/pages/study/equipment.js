// What the variants cost and draw, part by part. The parts are those of the run in the middle, so they add up to its total.
import { element, segmented } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { exactText } from "../../dom.js";
import { absent, quantityText, readableQuantities } from "../../quantity.js";
import { swatch } from "./marks.js";
import { over, placeOf } from "./names.js";
import { text } from "./text.js";

const words = text.equipment;
const kinds = { cost: "capex", power: "power" };

export function equipment({ cost, variants }, { shows, choose, design, wide, designs }) {
  const ready = Object.keys(kinds).filter(id => cost[kinds[id]].status === "ready");
  if (!ready.length) return element("p", { class: "note" }, words.unavailable);
  const kind = ready.includes(shows) ? shows : ready[0], found = cost[kinds[kind]];
  const key = value => JSON.stringify(value), columns = found.variants
    .filter(one => wide || !design || one.variant_key === design.variant_key)
    .map(one => ({ ...one, at: placeOf(variants, one.variant_key), run: found.runs.find(run => run.row === one.bounds[0].row) }));
  if (!columns.length) return element("section", {}, designs, element("p", { class: "note" }, words.unavailable));
  const parts = new Map(columns.flatMap(one => one.run.parts.map(part => [key(part.key), part.label])));
  const cells = value => columns.map(one => element("td", { class: "number" }, ...[value(one)].flat()));
  const row = (name, value, options = {}) => element("tr", options, element("th", { scope: "row" }, name), ...cells(value));
  const quantity = (value, label) => absent(value) ? "–"
    : element("span", { title: exactText(value) }, label ?? quantityText(value, "number", true));
  const shown = (values, details) => {
    const displayed = readableQuantities(values);
    return one => {
      const at = columns.indexOf(one);
      return [quantity(values[at], displayed[at]), details(one)];
    };
  };
  const partRow = id => {
    const found = columns.map(one => one.run.parts.find(part => key(part.key) === id));
    return shown(found.map(part => part?.value), one => {
      const part = found[columns.indexOf(one)];
      return absent(part?.count) ? "" : element("small", {},
        ...part.components.flatMap(({ name, count }, index) => [index ? " · " : "",
          element("span", { title: exactText(count) }, words.count(quantityText(count), name))]));
    });
  };
  return element("section", {}, !wide ? designs : "",
    ready.length > 1 ? element("div", { class: "bar-line" }, segmented(words.shown, ready.map(id => ({ id, label: words[id] })), kind, choose)) : "",
    element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words[kind] },
      element("thead", {}, element("tr", {}, element("th", { scope: "col" }, words.part), ...columns.map(one => element("th", { scope: "col", class: "number" }, swatch(one.at), variants[one.at].label)))),
      element("tbody", {}, row(words.median, shown(columns.map(one => one.total), one => over(one.runs)), { class: "sum" }),
        ...[...parts].map(([id, label]) => row(label, partRow(id))),
        row(tip(element("span", { class: "metric-label" }, words.total), words.partsTip),
          shown(columns.map(one => one.run.total), one => element("small", {}, words.at(one.bounds[0].point))), { class: "sum" })))));
}
