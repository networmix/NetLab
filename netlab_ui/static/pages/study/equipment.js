// The comparison uses matched runs. The composition belongs to one checked run of the selected design.
import { button, element, segmented } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { exactText } from "../../dom.js";
import { absent, quantityText } from "../../quantity.js";
import { swatch } from "./marks.js";
import { over, placeOf, written } from "./names.js";
import { text } from "./text.js";

const words = text.equipment;
const kinds = { cost: "capex", power: "power" };
const head = name => element("th", { scope: "col" }, name);
const measure = value => element("span", { title: absent(value) ? value?.message : exactText(value) },
  quantityText(value, "number", true));
const numeric = (...contents) => element("td", { class: "number" }, ...contents);

export function equipment({ cost, variants, progress }, { shows, choose, design, wide, selectDesign, download, table }) {
  const ready = Object.keys(kinds).filter(id => cost[kinds[id]].status === "ready");
  if (!ready.length) return element("p", { class: "note" }, words.unavailable);
  const kind = ready.includes(shows) ? shows : ready[0], metric = kinds[kind], found = cost[metric];
  const columns = found.variants.map(one => ({
    ...one,
    variant: variants[placeOf(variants, one.variant_key)],
    rate: found.per_rate?.find(each => each.variant_key === one.variant_key),
  }));
  const selected = columns.find(one => one.variant_key === design?.variant_key) ?? columns[0];
  if (!selected) return element("p", { class: "note" }, words.unavailable);
  const run = found.runs.find(one => one.row === selected.bounds[0]?.row);
  const name = one => element("span", { class: "variant" }, swatch(placeOf(variants, one.variant_key)),
    button(one.variant.label, () => selectDesign(written(one.variant.variant)), {
      class: "quiet", "aria-pressed": String(one === selected),
    }));
  const total = one => numeric(measure(one.total), over(one.runs));
  const rate = one => numeric(measure(one.rate?.total), one.rate ? over(one.rate.runs) : "");
  const totalName = kind === "cost" ? text.totalCost : words.totalPower;
  const rateName = kind === "cost" ? words.pricePerDelivery : words.powerPerDelivery;
  const comparison = element("table", { class: "rows equipment-totals", "aria-label": words[kind] },
    wide ? element("thead", {}, element("tr", {}, head(""), ...columns.map(one => head(name(one)))))
      : element("thead", {}, element("tr", {}, head(text.variant), head(totalName), head(rateName))),
    wide ? element("tbody", {},
      element("tr", { class: "sum" }, element("th", { scope: "row" }, totalName), ...columns.map(total)),
      element("tr", {}, element("th", { scope: "row" }, rateName), ...columns.map(rate)))
      : element("tbody", {}, ...columns.map(one => element("tr", { class: one === selected ? "chosen" : null },
        element("th", { scope: "row" }, name(one)), total(one), rate(one)))));
  if (!run?.inventory?.length) return comparison;

  const query = { ...run.table_query, table: "equipment_summary", selection: {
    ...run.table_query.selection, cost_metric: metric,
  } };
  const inventory = run.inventory.map(item => {
    const price = item.value.reason === "shared-component-price"
      ? tip(element("span", {}, "–"), words.shared) : measure(item.value);
    return element("tr", {}, element("th", { scope: "row" }, item.name),
      numeric(measure(item.count)), numeric(price));
  });
  const grouped = run.parts.map(part => element("tr", {},
    element("th", { scope: "row" }, part.label), numeric(measure(part.value))));
  const composition = element("section", { class: "equipment-parts" },
    element("div", { class: "study-toolbar" },
      element("h2", {}, words.parts(selected.variant.label)),
      button(text.studyRows.csv, () => download(query), { disabled: progress.running ? "" : null })),
    selected.bounds.length > 1 ? element("p", { class: "note" }, words.at(run.point)) : "",
    element("table", { class: "rows", "aria-label": words.parts(selected.variant.label) },
      element("thead", {}, element("tr", {}, head(words.part), head(words.quantity), head(words[kind]))),
      element("tbody", {}, ...inventory),
      element("tfoot", {}, element("tr", { class: "sum" },
        element("th", { scope: "row" }, tip(element("span", {}, totalName), words.partsTip)),
        element("td", {}), numeric(measure(run.total))))),
    element("details", {}, element("summary", {}, words.details),
      element("table", { class: "rows", "aria-label": words.details },
        element("thead", {}, element("tr", {}, head(words.part), head(words[kind]))),
        element("tbody", {}, ...grouped)),
      element("a", { href: table(run.table_query) }, words.lines)));
  return element("section", { class: "study-equipment" },
    ready.length > 1 ? element("div", { class: "bar-line" }, segmented(words.shown,
      ready.map(id => ({ id, label: words[id] })), kind, choose)) : "",
    comparison, composition);
}
