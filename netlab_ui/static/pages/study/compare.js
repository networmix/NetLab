// The variants side by side in columns or as rows where columns do not fit.
import { button, element } from "../../frame/controls.js";
import { recordReason } from "../../frame/record.js";
import { tip, tipRow } from "../../frame/tips.js";
import { roundingText } from "../../metrics/rounding.js";
import { momentText, quantityText, readableQuantities, readableReadingFormatter, tooltipQuantityText, tooltipShareText } from "../../quantity.js";
import { exactShares } from "../../metrics/reading.js";
import { amountTip, studyClock } from "./amounts.js";
import { noteOf } from "./growth.js";
import { dots, swatch } from "./marks.js";
import { described, effectText, medianOf, nameOf, number, over, same, written } from "./names.js";
import { text } from "./text.js";

const first = 220, column = 148;  // The least widths in which the names and the values of a column can be read.
const opening = {
  bandwidth: ["bac.area"],
  loss: ["draw_losses.lost_volume_ratio", "draw_losses.loss_probability", "draw_losses.violation_rate"],
  growth: ["alpha_star"],
  price: ["equipment.total_cost", "equipment.total_power", "cost_power.cost_per_healthy_delivery", "cost_power.power_per_healthy_delivery"],
};
/** The bandwidth levels that a study opens with: those of 99% and more, and the highest one. */
function openingLevels(metrics) {
  const levels = metrics.flatMap(one => /^bac\.bw_at_/.test(one.metric) ? [[one.metric, Number(one.metric.slice("bac.bw_at_".length).replace("_", "."))]] : []);
  const most = Math.max(...levels.map(([, level]) => level));
  return levels.filter(([, level]) => level >= 99 || level === most).sort(([, one], [, other]) => one - other).map(([name]) => name);
}

/** The width that a column for each variant takes at least. */
export const least = variants => first + column * variants.length;

const placeOf = point => point.coordinates.map(one => `${one.name} ${one.value}`).join(", ");

const factor = value => `×${value !== 0 && Math.abs(value) < 0.01 ? Number(value.toPrecision(3)) : value.toFixed(2)}`;
const limitsText = limits => (limits ?? []).map(one => one.text).join(" · ");

function changeText(effect, metric, format, unit) {
  const { normalization, estimate } = effect;
  if (!format || normalization !== "difference" || estimate?.approx == null) return effectText(effect, metric.share);
  return `${estimate.approx > 0 ? "+" : ""}${format({ ...estimate, unit })}`;
}

const goodOf = ({ direction }, { better }) => direction && better ? (direction > 0) === (better === "higher") : null;

/** The lines of the tooltip of an effect. */
function effectLines(effect, metric, baseline) {
  const words = text.effect, { pairs, direction } = effect, good = goodOf(effect, metric);
  return [
    [effect.normalization === "difference" ? words.difference(baseline) : words.ratio(baseline), effect.text ?? "–"],
    [words.interval(`${Number((100 * (1 - (effect.significance ?? 0.05))).toPrecision(6))}%`), effect.interval_text ?? words.none],
    ...good != null ? [[words.result, good ? words.better : words.worse]] : direction === 0 ? [[words.result, words.unclear]] : [],
    [words.pairs, words.of(pairs.usable, pairs.planned)], ...effect.unusable.map(one => ["", one]),
  ].filter(([name]) => effect.interval_text || effect.post_hoc || !name.endsWith("interval"));
}

function effectOf(effect, metric, baseline, compact, cell, showSupport, format) {
  if (!effect) return "";
  const words = text.effect, { pairs } = effect, good = goodOf(effect, metric), lines = effectLines(effect, metric, baseline);
  const { baseline_ratio: ratio, baseline_ratio_pairs: ratioPairs, baseline_ratio_zeros: ratioZeros } = cell;
  const display = effect.normalization === "difference" ? ratio : effect.estimate;
  const support = compact && ratioPairs ? ratioPairs : pairs;
  if (compact && ratioPairs) lines.unshift([words.ratioPairs, words.of(support.usable, support.planned)]);
  if (display?.exact) lines.unshift([words.ratio(baseline), tooltipQuantityText(display)]);
  if (display?.approx != null && (effect.normalization === "ratio" || compact && ratioPairs)) {
    const sameSeed = metric.axis !== "seed" && cell.points.some(point => point.coordinates.some(one => one.name === "seed"));
    lines.unshift([words.estimate, words.averageRatio(baseline, sameSeed)]);
  }
  const value = tip(element("span", { class: `effect ${compact || good == null ? "unclear" : good ? "better" : "worse"}` },
    compact ? display?.approx == null ? "–" : factor(display.approx) : changeText(effect, metric, format, cell.median?.unit ?? effect.estimate?.unit),
    showSupport && compact ? "" : support.usable ? over({ used: support.usable, planned: support.planned }, words.few) : ""), null, { lines });
  const zeros = compact && ratioPairs ? ratioZeros : effect.zero_pairs;
  const notes = [];
  if (compact && showSupport) notes.push(text.ratioPairs(support.usable, support.planned, baseline));
  if (zeros?.baseline) notes.push(text.zeroBaseline(zeros.baseline, support.planned, metric.metric === "draw_losses.lost_volume_ratio"));
  if (zeros?.both) notes.push(text.zeroBoth(zeros.both, support.planned));
  return notes.length ? element("span", {}, value,
    ...notes.map(note => element("small", { class: "compare-support" }, note))) : value;
}

const probability = "draw_losses.loss_probability";
const compares = other => other.beside ?? other.comparable;

/** Probability readings keep their own bases even when their difference has no meaning. */
export function shownBeside(metric, other) {
  return Boolean(other?.median && other.shown !== false && (compares(other) || metric === probability));
}

function besideOf(metric, cell, other, format, medians) {
  if (!shownBeside(metric.metric, other)) return "";
  const change = compares(other) ? other.difference : null;
  const exact = other.median.exact ? (metric.share ? tooltipShareText : tooltipQuantityText)(other.median) : other.text;
  const lines = metric.share && cell.median ? exactShares([text.thisRun, { value: cell.median }], [text.otherRun, { value: other.median }], Boolean(change))
    : [[text.otherRun, exact], ...change ? [[text.difference, change.exact_text ?? change.text]] : []];
  const shown = change && changeText(change, metric, format, other.median.unit);
  return tip(element("span", { class: "beside" }, text.vs(medians.get(other.median) ?? medianOf(metric, other)),
    ...shown ? [" ", element("span", { class: "effect" }, `(${shown})`)] : [],
    over(other.runs)), change ? null : other.reason, { lines });
}

/** The parts of one cell: the median, the effect, the other run and the single runs. */
function cellOf(metric, cell, { baseline, other, range, overview, format, medians }) {
  const lines = cell.median?.exact ? [[text.median, (metric.share ? tooltipShareText : tooltipQuantityText)(cell.median)]] : [];
  // A difference from the baseline that is too small to be written is only in the tooltip of the value.
  const unwritten = !overview && cell.effect && !cell.comparison_reason && !changeText(cell.effect, metric, format, cell.median?.unit);
  if (unwritten) lines.push(...effectLines(cell.effect, metric, baseline));
  lines.push(...cell.points.map(point => [placeOf(point), [format && point.value?.exact ? tooltipQuantityText(point.value) : point.text ?? "–", limitsText(point.limits), !point.included && point.reason].filter(Boolean).join(" · ")]));
  const match = other?.variants?.find(one => same(one.variant, cell.variant));
  const missing = other && metric.metric === probability && !shownBeside(metric.metric, match);
  const value = tip(element("strong", { class: "value" }, medians.get(cell.median) ?? medianOf(metric, cell, { compact: overview })),
    missing ? [text.noOtherReading, match?.shown !== false && (match?.reason ?? other.reason)].filter(Boolean).join(" ") : null,
    { lines: [...lines.slice(0, 12), ...lines.length > 12 ? [["", "…"]] : []] });
  const limit = !metric.limits?.length && limitsText(cell.limits);
  const incompleteMedian = metric.variants.length > 1 && cell.runs.used < cell.runs.planned;
  const pairs = cell.baseline_ratio_pairs ?? cell.effect?.pairs;
  const effect = cell.comparison_reason ? tip(element("span", { class: "effect unclear" }, "–"), cell.comparison_reason)
    : unwritten ? "" : effectOf(cell.effect, metric, baseline, overview, cell,
      incompleteMedian || pairs?.usable < pairs?.planned, format);
  const median = incompleteMedian ? element("span", {}, value,
    element("small", { class: "compare-support" }, text.medianPoints(cell.runs.used, cell.runs.planned))) : value;
  return { value: median, limit: limit ? element("small", { class: "metric-limit" }, limit) : "", effect,
    beside: besideOf(metric, cell, match, format, medians), partial: !incompleteMedian && cell.runs.used ? over(cell.runs) : "",
    dots: cell.points.length > 1 ? dots(cell.points, range) : "" };
}

/** A metric that no variant has does not take a row. The table of what is left out names it with the reason. */
const has = metric => metric.variants.some(cell => cell.points.some(point => point.value));

function rangeOf(metric) {
  const values = metric.variants.flatMap(cell => cell.points).map(point => point.value?.approx).filter(Number.isFinite);
  return values.length ? [Math.min(...values), Math.max(...values)] : [0, 1];
}

function offeredOf(load) {
  if (!load) return "–";
  const { low, high } = load.offered, shown = quantityText(low, "number", true);
  return element("div", {}, tip(element("span", {}, low.exact === high.exact ? shown : `${quantityText(low)} – ${quantityText(high, "number", true)}`), load.text), over(load.runs));
}

/** The comparison of `answer`. `choose` gets the variant whose name was pressed. */
export function comparison(answer, { wide, chosen, every, choose, overview = false, equipmentOnly = false, compactGrowth = false, axisLabel = text.variant }) {
  const { variants } = answer, at = one => variants.findIndex(each => same(each.variant, one)), baseline = variants.find(one => one.baseline)?.label;
  const others = new Map((answer.other?.metrics ?? []).map(one => [one.metric, one]));
  const nameButton = (one, i) => element("span", { class: "variant" }, swatch(i),
    button(one.label, () => choose(one), { class: "quiet", title: one.label, "aria-pressed": String(one === chosen), "data-action": `variant-${written(one.variant)}` }), one.baseline ? element("small", {}, text.isBaseline) : "");
  const mark = (one, more = "") => [more, one === chosen ? "chosen" : ""].filter(Boolean).join(" ") || null;
  const units = metric => metric.units.length ? element("small", {}, ` ${metric.units.join(", ")}`) : "";
  const metrics = equipmentOnly ? [] : answer.metrics.filter(has);
  const metricRow = metric => {
    const range = rangeOf(metric), other = others.get(metric.metric) ?? (answer.other && { reason: answer.other.scope_reason });
    const timed = metric.question_type === "loss_over_time" && !metric.share && metric.units.length;
    const reference = (other?.variants ?? []).filter(cell => shownBeside(metric.metric, cell));
    const quantityFormat = timed ? readableReadingFormatter([...metric.variants, ...reference].map(cell => cell.median)) : null;
    // Quantities of a row share a unit.
    const amounts = timed ? [...metric.variants, ...reference].map(cell => cell.median).filter(one => one?.approx != null) : [];
    const labels = quantityFormat?.(amounts.map(value => ({ value }))) ?? [], medians = new Map(amounts.map((one, i) => [one, labels[i]]));
    const format = quantityFormat && (value => quantityFormat([{ value }])[0]);
    const name = () => {
      let label = nameOf(metric, answer);
      if (metric.metric === "draw_losses.violation_rate") {
        const limits = limitsText(metric.limits);
        label = element("span", { class: "metric-label" }, overview ? text.overLimit : label,
          limits ? element("small", {}, limits) : "");
      } else if (overview && metric.metric === "cost_power.cost_per_healthy_delivery") label = element("span", {}, text.pricePerRate);
      return element("span", {}, label, format ? "" : units(metric));
    };
    return { key: metric.metric, question: metric.question,
      name, cells: metric.variants.map(cell => ({ of: variants[at(cell.variant)], i: at(cell.variant),
        ...cellOf(metric, cell, { baseline, range, overview, other, format, medians }) })) };
  };
  const totalRow = (key, label, totals) => ({
    key, name: () => label,
    cells: variants.map((one, i) => {
      const found = totals.find(each => each.variant_key === one.variant_key);
      return { of: one, i, value: element("strong", { class: "value", title: found?.total?.exact ? tooltipQuantityText(found.total) : null },
        found?.total?.approx == null ? "–" : [number(found.total.approx, 12), found.total.unit ? ` ${found.total.unit}` : ""].join("")),
        partial: found ? over(found.runs) : "", effect: found?.baseline_ratio?.exact
          ? tip(element("span", { class: "effect unclear" }, factor(found.baseline_ratio.approx)),
            text.effect.ratio(baseline) + " " + tooltipQuantityText(found.baseline_ratio))
          : "", beside: "", dots: "" };
    }),
  });
  const totals = new Map();
  if (overview) {
    for (const [metric, key, label] of [["capex", "equipment.total_cost", text.totalCost], ["power", "equipment.total_power", text.totalPower]]) {
      const found = answer.cost?.[metric]?.variants;
      if (found?.length) totals.set(key, totalRow(key, label, found));
    }
  }
  const byKey = new Map(metrics.map(metric => [metric.metric, metric]));
  const opened = { ...opening, bandwidth: [...opening.bandwidth, ...openingLevels(metrics)] };
  const openingKeys = Object.values(opened).flat();
  const summary = overview && openingKeys.some(key => byKey.has(key));
  const groupOrder = ["bandwidth", "loss", "growth", "price", "latency", "time", "other"];
  const groups = groupOrder.flatMap(id => {
    const ordered = (opened[id] ?? []).flatMap(key => totals.has(key) ? [totals.get(key)]
      : summary && byKey.has(key) ? [metricRow(byKey.get(key))] : []);
    const extra = metrics.filter(metric => described(metric, answer).group === id && (summary
      ? every && !openingKeys.includes(metric.metric) : every || described(metric, answer).first));
    const groups = new Map();
    for (const row of [...ordered, ...extra.map(metricRow)]) {
      const question = overview && row.question !== answer.descriptive?.question ? row.question : null;
      const group = text.groups[id];
      const separate = question && question.toLowerCase() !== group.toLowerCase();
      const label = separate ? `${group} · ${question}` : compactGrowth && (id === "growth" || id === "price") ? null : group;
      if (!groups.has(label)) groups.set(label, []);
      groups.get(label).push(row);
    }
    return [...groups];
  });
  const growth = overview && answer.extra_capacity?.comparisons;
  if (growth) {
    const labels = text.growth.gain;
    const fields = variants.map(one => new Map(growth[one.variant_key]?.map(field => [field.key, field])));
    const rates = new Set(fields.flatMap(one => one.get("added_limit")?.value?.unit ?? []));
    const rate = rates.size === 1 ? [...rates][0] : null;
    const gains = fields.some(one => {
      const gain = one.get("added_limit")?.value?.approx;
      return gain != null && gain !== 0;
    });
    const finance = (gains ? Object.keys(labels) : []).flatMap(key => {
      if (!fields.some(one => one.has(key))) return [];
      return [{ key, name: () => labels[key](rate), cells: variants.map((of, i) => {
        const field = fields[i].get(key), reading = field?.value;
        const unit = key === "capex_per_added_limit" && !rate ? fields[i].get("added_limit")?.value?.unit : null;
        const value = field?.text ?? quantityText(reading, "number", !rate);
        const exact = reading ? tooltipQuantityText(reading) : null;
        const notes = field?.notes.map(noteOf) ?? [];
        return { of, i, value: tip(element("strong", { title: notes.length ? null : exact }, value,
          unit && reading ? ` per ${unit}` : ""), notes.length ? [exact, ...notes].filter(Boolean).join(" · ") : ""),
          partial: field ? over({ used: field.pairs.usable, planned: field.pairs.planned }, text.effect.few) : "",
          effect: "", dots: "", beside: "" };
      }) }];
    });
    if (finance.length) groups.push([null, finance]);
  }
  const offered = !equipmentOnly && (!summary || every) && variants.some(one => one.healthy_load);
  const offeredName = () => tip(element("span", { class: "metric-label" }, text.offered), text.offeredTip);
  const sharedLoad = variants[0]?.healthy_load;
  const shared = offered && overview && sharedLoad && answer.load_comparison?.status === "same_total" &&
    variants.every(one => one.healthy_load?.runs.used === sharedLoad.runs.used &&
      one.healthy_load?.runs.planned === sharedLoad.runs.planned &&
      one.healthy_load?.offered.low.exact === sharedLoad.offered.low.exact &&
      one.healthy_load?.offered.high.exact === sharedLoad.offered.high.exact);

  if (overview && !groups.length && !offered) return null;
  const span = variants.length + 1;
  const table = element("table", { class: `compare ${wide ? "columns" : "stacked"}`, "aria-label": text.comparison });
  if (!equipmentOnly && answer.metrics.length && answer.point_count > 1 && (!overview || every)) table.append(element("caption", { class: overview ? "note study-caption" : "note" }, text.taken.median(answer.point_label)));
  if (wide) {
    table.append(element("thead", {}, element("tr", {}, element("th", { scope: "col" }, axisLabel), ...variants.map((one, i) => element("th", { scope: "col", class: mark(one) }, nameButton(one, i))))),
      ...offered ? [element("tbody", {}, tipRow(element("tr", {}, element("th", { scope: "row" }, offeredName()),
        ...shared ? [element("td", { colspan: variants.length }, offeredOf(sharedLoad))] :
          variants.map(one => element("td", { class: mark(one) }, offeredOf(one.healthy_load))))))] : [],
      ...groups.map(([label, list]) => element("tbody", {}, label ? element("tr", { class: "group" }, element("th", { scope: "rowgroup", colspan: span }, label)) : "",
        ...list.map(({ key, name, cells }) => tipRow(element("tr", { "data-metric": key }, element("th", { scope: "row" }, name()),
          ...cells.map(one => element("td", { class: mark(one.of) }, element("div", {}, one.value, " ", one.effect), one.limit ?? "", one.beside, one.partial, one.dots))))))));
    return table;
  }
  if (shared) table.append(element("tbody", {}, element("tr", {}, element("th", { scope: "row" }, offeredName()),
    element("td", {}, offeredOf(sharedLoad)))));
  table.append(element("tbody", {}, ...variants.map((one, i) => {
    const readingGroups = groups.map(([label, list]) => {
      const readings = list.flatMap(({ key, name, cells }) => {
        const cell = cells.find(value => value.i === i);
        if (!cell) return [];
        return [tipRow(element("div", { "data-metric": key }, element("dt", {}, name()),
          element("dd", {}, element("div", {}, cell.value, " ", cell.effect), cell.limit ?? "", cell.beside, cell.partial, cell.dots)))];
      });
      return element("div", { class: "compact-group" },
        label ? element("h3", {}, label) : "", element("dl", { class: "compact-metrics" }, ...readings));
    });
    return element("tr", { class: mark(one) }, element("th", { scope: "row" }, nameButton(one, i)), element("td", {},
      offered && !shared ? element("dl", { class: "compact-metrics" }, element("div", {}, element("dt", {}, offeredName()), element("dd", {}, offeredOf(one.healthy_load)))) : "",
      ...readingGroups));
  })));
  return table;
}

/** The runs that a comparison leaves out, by the reason and the metrics that it concerns. */
export function leftOut(answer) {
  const words = text.left;
  const found = new Map(), add = (run, reason, metric) => {
    const key = JSON.stringify([run, reason]), one = found.get(key) ?? { run, reason, metrics: [] };
    one.metrics.push(metric);
    found.set(key, one);
  };
  for (const metric of answer.metrics) for (const cell of metric.variants) for (const point of cell.points) if (!point.included) add(point.row, point.reason ?? "–", metric);
  for (const one of answer.variants) for (const row of one.rows) for (const issue of row.issues) if (![...found.values()].some(each => each.run === row.row && each.reason === issue.message)) add(row.row, issue.message, null);
  if (!found.size) return "";
  // A record that cannot be used has a short reason, and the whole one is its explanation.
  const short = new Map(answer.variants.flatMap(one => one.rows).filter(row => !row.revision).flatMap(row => row.issues.map(one => [one.message, words.records[one.rule] ?? (row.status === "refused" ? words.damaged : one.message)])));
  const reasonOf = said => short.has(said) ? tip(element("span", {}, short.get(said)), said) : recordReason(said);
  const lines = new Map(), total = answer.variants.flatMap(one => one.rows).length;
  for (const one of found.values()) {
    const key = JSON.stringify([one.reason, one.metrics.map(each => each?.metric)]);
    if (lines.has(key)) lines.get(key).runs.push(one.run);
    else lines.set(key, { ...one, runs: [one.run] });
  }
  const names = list => list.includes(null) || list.length === answer.metrics.length ? words.all : element("ul", {}, ...list.map(one => element("li", {}, nameOf(one, answer))));
  return element("section", { class: "left" }, element("h2", {}, words.title), element("div", { class: "scroll" }, element("table", { class: "rows" },
    element("thead", {}, element("tr", {}, ...[words.run, words.reason, words.metrics].map(one => element("th", { scope: "col" }, one)))),
    element("tbody", {}, ...[...lines.values()].map(one => element("tr", {}, element("th", { scope: "row" }, one.runs.length === total ? words.all : one.runs.join(", ")), element("td", {}, reasonOf(one.reason)), element("td", {}, names(one.metrics))))))));
}

// The quantities of a question, with the run and coverage they refer to.
const quantities = {
  offered: "Offered traffic", delivered: "Delivered traffic", lost: "Lost traffic", flow: "Maximum flow", scale: "Largest scale",
  lost_volume: "Lost volume", worst_loss: "Worst loss rate", time_with_loss: "Time with loss", convergence: "Convergence time", stable_from: "Stable from",
};
/** The name of a quantity. An answer with one that the page does not know is an error, not a line called "undefined". */
export function quantityName(key) {
  if (!Object.hasOwn(quantities, key)) throw new Error(`No name for the quantity ${key}`);
  return quantities[key];
}
const basis = { healthy: "Healthy", worst: "Worst", first_incomplete: "First incomplete" };
const sentence = said => said ? said[0].toUpperCase() + said.slice(1) : text.cases.unknown;
function readingLabels(key, readings) {
  const values = readings.map(reading => reading.values[key]);
  const clock = key === "stable_from" && values.some(value => value != null)
    ? studyClock(readings.map(reading => reading.horizon), values) : null;
  const labels = clock ? values.map(clock) : readableQuantities(values);
  return values.map((value, i) => value == null ? text.cases.unknown : labels[i]);
}

function coverageOf({ covered, horizon }) {
  const [start, end] = covered, values = [start, end, horizon];
  const clock = studyClock([horizon], values);
  return tip(element("span", {}, ` · ${text.timed.covered(...values.map(clock))}`),
    text.timed.covered(...values.map(momentText)));
}
const seedName = seed => seed && text.seedName(seed.value);
function subject(item, row) {
  const name = [item.study, ...(item.state ?? []).map(([action, name, target]) => `${action} ${typeof target === "string" ? target : name}`),
    basis[item.basis]].filter(Boolean).join(" · ");
  const exact = [row, item.case == null ? null : text.timed.caseRecord(item.case)].filter(Boolean).join(" · ");
  return tip(element("span", {}, name || text.run), exact);
}

export function readingTable(variants, explanation, reading = null) {
  const byQuantity = new Map(), shown = new Map();
  for (const reading of variants.flatMap(variant => variant.rows.flatMap(row => row.readings))) {
    shown.set(reading, {});
    for (const key of Object.keys(reading.values)) {
      if (!byQuantity.has(key)) byQuantity.set(key, []);
      byQuantity.get(key).push(reading);
    }
  }
  for (const [key, readings] of byQuantity) {
    const labels = readingLabels(key, readings);
    readings.forEach((reading, i) => { shown.get(reading)[key] = labels[i]; });
  }
  if (reading?.size) variants = variants.map(variant => ({ ...variant,
    rows: variant.rows.filter(row => row.readings.length || !reading.has(row.row)),
  })).filter(variant => variant.rows.length);
  return variants.map(variant =>
    element("section", { class: "answer-variant" }, element("h3", {}, tip(element("span", {}, variant.label), explanation)),
      ...variant.rows.map(row => element("div", {},
        row.seed ? element("h4", {}, seedName(row.seed)) : "",
        ...row.readings.length ? row.readings.map(reading =>
          element("div", {},
            element("p", { class: "note" }, subject(reading, row.row),
              reading.note ? ` · ${reading.note}` : reading.complete ? "" : reading.covered
                ? coverageOf(reading)
                : " · Answered cases only"),
            element("dl", { class: "facts" }, ...Object.entries(reading.values).flatMap(([key, value]) => [
              element("dt", {}, quantityName(key)), element("dd", {}, key === "convergence" && value == null ? sentence(reading.convergence_reason) : amountTip(value, shown.get(reading)[key])),
            ])),
          )) : [element("p", { class: "note" }, tip(element("span", {}, row.reason ?? text.cases.unknown), row.row))],
      )),
    ));
}

export function pairedReadings(paired, title, other) {
  if (!paired?.length) return "";
  return element("section", { class: "paired-answers" },
    element("h2", {}, text.questionComparison),
    ...paired.map(pair => {
      const readings = [pair.own, pair.other];
      return element("table", { "aria-label": pair.variant },
        element("caption", {}, pair.variant, pair.rounding ? element("div", { class: "note" }, roundingText(pair.rounding)) : ""),
        element("thead", {}, element("tr", {}, element("td", {}),
          element("th", { scope: "col" }, title, pair.seed ? element("small", {}, seedName(pair.seed)) : "",
            element("small", {}, subject(pair.own, pair.row))),
          element("th", { scope: "col" }, other, pair.other_seed ? element("small", {}, seedName(pair.other_seed)) : "",
            element("small", {}, subject(pair.other, pair.other_row))))),
        element("tbody", {}, ...pair.keys.map(key => element("tr", {},
          element("th", { scope: "row" }, quantityName(key)),
          ...readingLabels(key, readings).map((label, i) => element("td", {}, amountTip(readings[i].values[key], label))),
        ))));
    }),
  );
}

/** Summarize the two estimates once, with provenance and exclusions on demand. */
export function networkDifferences(other, ownName, otherName, reading = false, stopped = false) {
  if (!other) return [];
  const words = text.networkDifferences, names = { own: ownName, other: otherName };
  const statusOf = (lines, explanation = "") => element("p", { class: "note", role: "status", "aria-label": words.status,
    "data-comparison": JSON.stringify([lines, explanation]) }, tip(element("span", {}, lines.join(" · ")), explanation || null));
  if (reading) return [statusOf([text.readingOther])];
  const comparison = other.network_comparison ?? {}, pending = comparison.pending && !stopped;
  const kind = name => words.kinds[name] ?? name;
  const count = values => values.map(value => value.join(", ") || "none");
  const entries = other.network_differences ?? [];
  const cells = (other.metrics ?? []).flatMap(metric => (metric.variants ?? []).filter(cell => cell.shown !== false));
  const failures = entries.flatMap(entry => entry.failures?.length === 2 ? [[...entry.failures].sort().reverse().join(" / ")] : []);
  function linesOf(entry) {
    const lines = (entry.network.fields ?? []).map(({ kind: section, status, field, count }) => status === "changed"
      ? words.changed(field, count, kind(section))
      : words.only(count, kind(section), status === "added" ? otherName : ownName));
    if (entry.network.unavailable) lines.push(entry.network.unavailable);
    for (const [side, reason] of Object.entries(entry.network.missing ?? {})) {
      lines.push(`${names[side]} · ${reason}`);
    }
    for (const item of entry.selection) {
      const action = item.count === 1 ? item.action : item.action === "fails" ? "fail" : "are selected";
      lines.push(words.also(item.addresses.join(", "), action, names[item.side], item.count - item.addresses.length));
    }
    if (entry.failures?.length) lines.push(entry.failures.length === 2 ? words.failures(entry.failures.join(" / ")) : entry.failures[0]);
    if (entry.offered_differs) lines.push(words.offered);
    return lines;
  }
  const lines = [
    entries.some(entry => entry.network.total) ? words.differ
      : pending ? words.pending
      : comparison.unavailable ? words.unavailable
      : comparison.pairs && comparison.missing === comparison.pairs ? words.missing : "",
    comparison.unavailable && (pending || entries.some(entry => entry.network.total)) ? words.unavailable : "",
    comparison.missing && comparison.missing < comparison.pairs ? words.partial : "",
    other.scope_reason,
    entries.some(entry => entry.failures?.length) ? words.failures([...new Set(failures)].sort().join(", ")) : "",
    other.offered_differs ? words.offered : "",
  ].filter(Boolean);
  const notes = [
    pending && lines.includes(words.differ) ? words.pending : "",
    ...entries.flatMap(entry => [
      entry.different_samples ? words.samples : "",
      entry.sample_sizes?.length ? words.sampleSizes(...count(entry.sample_sizes)) : "",
      entry.different_seeds.length ? words.seeds(...count(entry.different_seeds)) : "",
    ]),
    ...cells.flatMap(cell => [
      ...(cell.reasons ?? (cell.reason ? [cell.reason] : [])).filter(reason => reason !== words.offered),
      ...(cell.roundings ?? []).map(roundingText),
      ...(cell.offered ?? []).map(one => text.offers(one.row, quantityText(one.own, "number", true), one.other_row, quantityText(one.other, "number", true))),
    ]),
    ...(other.reading_notes ?? []),
  ].filter(Boolean);
  const details = entries.map(entry => ({ entry, lines: linesOf(entry) })).filter(row => row.lines.length);
  if (!lines.length && notes.length) lines.push(words.readings);
  if (!lines.length) return [];
  const explanation = [...new Set(notes)].join("\n");
  return [
    statusOf(lines, explanation),
    details.length ? element("details", {}, element("summary", {}, words.details),
      ...details.map(({ entry, lines }) => element("div", {},
        element("p", {}, words.summary(ownName, entry.own.join(", "), otherName, entry.other.join(", "))),
        element("ul", {}, ...lines.map(line => element("li", {}, line)))))) : "",
  ];
}

/** Keep the live line and the disclosure in place while more pairs finish. */
export function updateNetworkDifferences(root, other, ownName, otherName, reading, stopped) {
  const [line, details] = networkDifferences(other, ownName, otherName, reading, stopped);
  if (!line) { root.replaceChildren(); return; }
  const [oldLine, oldDetails] = root.children;
  if (!oldLine) { root.append(...details ? [line, details] : [line]); return; }
  const wording = line.getAttribute("data-comparison");
  if (oldLine.getAttribute("data-comparison") !== wording) {
    oldLine.setAttribute("data-comparison", wording);
    oldLine.replaceChildren(...line.children);
  }
  if (!oldDetails && details) root.append(details);
  else if (oldDetails && !details) oldDetails.remove();
  else if (details) {
    const [, ...rows] = details.children;
    oldDetails.replaceChildren(oldDetails.children[0], ...rows);
  }
}
