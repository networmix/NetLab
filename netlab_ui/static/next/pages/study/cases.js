// One value of every case: its curve for each variant, a limit on it, and the kinds of failure that go beyond the limit.
import { element, input, select } from "../../frame/controls.js";
import { absent, quantityText, unitText } from "../../../quantity.js";
import { curves } from "./curve.js";
import { swatch } from "./marks.js";
import { partOf } from "./names.js";
import { text } from "./text.js";

const words = text.cases;

/** The least width in which the kinds of failure have a column for each variant. */
export const least = variants => 100 + 90 * variants.length;

/** A typed limit as an exact fraction, or null. A percentage is a share of one. */
export function readLimit(said, display) {
  const [, whole, rest = ""] = /^\s*(\d+)(?:[.,](\d+))?\s*%?\s*$/.exec(said) ?? [];
  return whole === undefined ? null : `${BigInt(whole + rest)}/${10n ** BigInt(rest.length + (display === "percent" ? 2 : 0))}`;
}

/** What the page asks for. The address keeps a limit as [operator, exact value, unit], or as "none". */
export const asked = ({ metric, limit }, { question, study }) => ({
  selection: { question, ...study ? { study } : {} }, ...metric ? { metric } : {},
  ...limit ? { limits: limit === "none" ? [] : [limit].map(one => JSON.parse(one)).map(([op, exact, unit]) => ({ metric, op, exact, unit })) } : {},
});

/** The points of a series as steps [cases, value, value, value], from the best value to the worst. */
export function stepsOf({ points, measured_weight: total }, curve) {
  const share = one => one.approx / total.approx;
  const list = curve === "above" ? points.map(one => [1 - share(one.above), one.value.approx]) : points.toReversed().map(one => [share(one.at_or_above), one.value.approx]);
  return list.map(([cases, value]) => [cases, value, value, value]);
}

export function distribution(found, variants, { width, move, table }) {
  const { distribution: shown, limits, metrics, failure_kinds: failures } = found;
  if (!shown?.series.length) return element("p", {}, found.message ?? words.none);
  const { display, unit } = shown, limit = limits[shown.limit], at = one => variants.findIndex(each => each.label === String(one.variant));
  const number = value => quantityText({ approx: value }, display), tick = value => `${Number((display === "percent" ? 100 * value : value).toPrecision(6)).toLocaleString("en-US")}${{ percent: "%", ratio: "×" }[display] ?? ""}`;
  const name = unitText(unit) || (display === "percent" ? "%" : display === "ratio" ? "×" : "");
  const pooled = shown.series.filter(one => one.seed === null), weights = [...new Set(pooled.map(one => one.weight_kind))];

  const known = new Map(metrics.filter(one => one.distribution).map(one => [one.distribution, one.label]));
  const metric = select([...known], shown.metric);
  metric.addEventListener("change", () => move({ metric: metric.value, limit: null }));
  const box = input({ inputmode: "decimal", size: 8, placeholder: words.noLimit, "aria-label": words.limit, value: limit ? String(Number((limit.approx * (display === "percent" ? 100 : 1)).toPrecision(10))) : "" });
  const problem = element("span", { class: "problem", role: "alert" });
  box.addEventListener("change", () => {
    const exact = readLimit(box.value, display), empty = !box.value.trim();
    problem.textContent = exact || empty ? "" : words.number;
    if (exact || empty) move({ metric: shown.metric, limit: empty ? "none" : JSON.stringify([shown.curve === "above" ? "le" : "ge", exact, unit]) });
  });
  const picker = (label, control, after = "") => element("label", { class: "picker" }, element("span", {}, label), control, after);

  // Counts of draws and chances do not add up, so each has its own curves and its own table.
  const part = kind => {
    const series = pooled.filter(one => one.weight_kind === kind), lines = series.map(one => ({ at: at(one), name: variants[at(one)].label, steps: stepsOf(one, shown.curve) }));
    const missing = series.filter(one => one.unmeasured_share.approx).map(one => element("p", { class: "note" }, words.missing(variants[at(one)].label, quantityText(one.unmeasured_share, "percent"))));
    return element("section", {}, weights.length > 1 ? element("h2", {}, words.kinds[kind]) : "", element("p", { class: "legend" }, ...series.map(one => element("span", {}, swatch(at(one)), variants[at(one)].label, partOf(variants[at(one)]) ? element("small", {}, ` ${partOf(variants[at(one)])}`) : ""))),
      lines.some(one => one.steps.length) ? curves(lines, [], width, { title: shown.label, number, tick, limit: limit?.approx }) : "", ...missing, shown.past.label ? beyond(kind, series) : "");
  };

  const linked = (share, query, more = "") => element("a", { href: table(query) }, more + quantityText(share, "percent"));

  function beyond(kind, series) {
    const rows = failures.filter(one => one.weight_kind === kind), key = one => JSON.stringify(one.kinds), kinds = new Map(rows.map(one => [key(one), one.label]));
    // A kind that a variant does not list has none of its cases, unless a value or a cause of some is not recorded.
    const share = (one, id) => {
      const own = rows.filter(row => String(row.variant) === String(one.variant)), cell = own.find(row => key(row) === id);
      return cell ? linked(cell.share, cell.table_query) : absent(one.past.share) || one.past.unmeasured_weight.approx || own.some(row => !row.kinds) ? words.unknown : "0%";
    };
    const name = one => [swatch(at(one)), variants[at(one)].label];
    const lines = [...[...kinds].map(([id, label]) => ({ label, value: one => share(one, id) })), { label: words.all, class: "sum",
      value: one => absent(one.past.share) ? words.unknown : linked(one.past.share, one.past.table_query, one.past.unmeasured_weight.approx ? "≥ " : "") }];
    const table = element("table", { class: "rows", "aria-label": shown.past.label }, element("caption", {}, shown.past.label));
    if (least(series) <= width) table.append(element("thead", {}, element("tr", {}, element("th", { scope: "col" }, words.failed), ...series.map(one => element("th", { scope: "col", class: "number" }, ...name(one))))),
      element("tbody", {}, ...lines.map(line => element("tr", { class: line.class }, element("th", { scope: "row" }, line.label), ...series.map(one => element("td", { class: "number" }, line.value(one)))))));
    else table.append(...lines.map(line => element("tbody", { class: line.class }, element("tr", {}, element("th", { scope: "rowgroup", colspan: 2 }, line.label)),
      ...series.map(one => element("tr", {}, element("th", { scope: "row", class: "place" }, ...name(one)), element("td", { class: "number" }, line.value(one)))))));
    return element("div", { class: "scroll" }, table);
  }

  return element("div", {}, element("div", { class: "tools" }, picker(words.metric, metric), picker(words.limit, box, element("span", {}, name)), problem), ...weights.map(part));
}
