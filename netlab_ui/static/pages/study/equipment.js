// A column for each design and a row for each component: of the platforms, and of the optics of each kind of link.
import { button, element, segmented } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { absent, tooltipQuantityText } from "../../quantity.js";
import { number, over, stateTip, variantHeading } from "./names.js";
import { text } from "./text.js";

const words = text.equipment;
const kinds = { cost: "capex", power: "power" };
const order = ["platforms", "optics", "physical"];
const rank = item => order.includes(item.kind) ? order.indexOf(item.kind) : order.length;
const label = item => item.kind === "optics" ? words.optics(item.name, item.link_kind) : item.name;
const keyOf = item => JSON.stringify([item.kind, item.link_kind, item.name]);
const count = item => item?.count?.exact ? `${words.quantity} ${tooltipQuantityText(item.count)}` : "";
const head = (...parts) => element("th", { scope: "col" }, ...parts);

export function equipment({ cost, progress, variants, axis }, { shows, choose, download }) {
  const ready = Object.keys(kinds).filter(id => cost[kinds[id]].status === "ready");
  if (!ready.length) return element("p", { class: "note" }, stateTip(cost.capex));
  const kind = ready.includes(shows) ? shows : ready[0], metric = kinds[kind], found = cost[metric];
  const columns = found.variants.map(one => {
    const run = found.runs.find(run => run.row === one.bounds[0]?.row);
    const variant = variants.find(variant => variant.variant_key === one.variant_key);
    return { ...one, run, variantName: variantHeading(axis, variant ?? { label: String(one.variant) }),
      source: variant?.rows.find(row => row.row === run?.row) };
  });
  const inventory = new Map();
  for (const column of columns) for (const item of column.run?.inventory ?? []) {
    if (!inventory.has(keyOf(item))) inventory.set(keyOf(item), { item, readings: new Map() });
    inventory.get(keyOf(item)).readings.set(column.variant_key, item);
  }
  const rows = [...inventory.values()].sort((a, b) =>
    rank(a.item) - rank(b.item) || (a.item.link_kind ?? "").localeCompare(b.item.link_kind ?? "", "en", { numeric: true }) || a.item.name.localeCompare(b.item.name, "en", { numeric: true }));
  const largest = Math.max(0, ...rows.flatMap(row => [...row.readings.values()].map(item => item.value?.approx ?? 0)));
  const runs = columns.filter(one => one.run).map(one => one.run);
  const template = runs[0]?.table_query;
  const fields = { ...template?.selection, cost_metric: metric };
  delete fields.variant_keys;
  const query = template && {
    ...template, table: "equipment_summary", selection: fields,
    filters: [{ any: runs.map(run => ({ key: "row", op: "eq", value: run.row })) }],
  };
  const heading = column => head(column.variantName,
    column.source?.seed ? tip(element("small", {}, text.seedName(column.source.seed.value)),
      words.billSeed(kind, column.runs.used, column.bounds.length > 1)) : "");
  const onePlatform = rows.filter(row => row.item.kind === "platforms").length === 1;
  const cell = item => {
    const reading = item?.value;
    if (absent(reading)) return element("td", { class: "number" },
      reading?.state ? stateTip(reading) : count(item) ? tip(element("span", {}, "–"), count(item)) : "–");
    const bar = element("span", { class: "study-equipment-bar", "aria-hidden": "true" });
    bar.style.inlineSize = `${largest ? 100 * reading.approx / largest : 0}%`;
    return element("td", { class: "number" },
      tip(element("span", { class: "equipment-reading" }, number(reading.approx, 12),
        element("span", { class: "equipment-scale" }, bar)), [tooltipQuantityText(reading), count(item)].filter(Boolean).join(" · ")));
  };
  const total = column => {
    const own = column.run?.total;
    const source = own?.exact ? tooltipQuantityText(own) : "";
    const rate = column.run?.per_rate;
    const perRate = rate?.exact ? [tooltipQuantityText(rate), rate.question, rate.study].filter(Boolean).join(" · ") : "";
    const basis = column.bounds.length > 1 || perRate && column.runs.used > 1 ? words.at(column.run?.point) : "";
    return element("td", { class: "number" },
      tip(element("span", {}, own?.approx == null ? "–" : number(own.approx, 12)),
        [source, perRate, basis, column.source?.record ?? column.source?.row].filter(Boolean).join(" · ")),
      over(column.runs));
  };
  const layout = element("table", { class: "rows equipment-totals", "aria-label": words[kind] },
    element("thead", {}, element("tr", {}, head(words.part), ...columns.map(heading))),
    element("tbody", {}, ...rows.map(row => element("tr", {}, element("th", { scope: "row", title: row.item.name },
      onePlatform && row.item.kind === "platforms" ? "Router platforms" : label(row.item)),
      ...columns.map(column => cell(row.readings.get(column.variant_key)))))),
    element("tfoot", {}, element("tr", { class: "sum" }, element("th", { scope: "row" }, "Total"), ...columns.map(total))));
  return element("section", { class: "study-equipment" },
    element("div", { class: "study-toolbar" }, ready.length > 1 ? segmented(words.shown,
      ready.map(id => ({ id, label: words[id] })), kind, choose) : "",
    query ? button(text.studyRows.csv, () => download(query), { disabled: progress.running || !download ? "" : null }) : ""),
    element("div", { class: "scroll", tabindex: 0 }, layout));
}
