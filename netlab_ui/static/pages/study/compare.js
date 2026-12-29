// The variants side by side in columns or as rows where columns do not fit.
import { button, element } from "../../frame/controls.js";
import { recordReason } from "../../frame/record.js";
import { tip, tipRow } from "../../frame/tips.js";
import { metricName } from "../../metrics/metric.js";
import { roundingText } from "../../metrics/rounding.js";
import { amountFraction, exactInputText, momentText, quantityText, readableReadingFormatter, tooltipQuantityText, tooltipShareText, unitText } from "../../quantity.js";
import { exactShares, greatest, lacking, lackingTip, readingTexts } from "../../metrics/reading.js";
import { amountTip, studyClock } from "./amounts.js";
import { noteOf } from "./growth.js";
import { dots, swatch } from "./marks.js";
import { described, effectText, medianOf, nameOf, number, over, same, variantHeading, written } from "./names.js";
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

function visibleColumns(scroller) {
  if (scroller.scrollWidth <= scroller.clientWidth + 1) return null;
  const [head, ...columns] = scroller.querySelectorAll("thead th");
  if (columns.length < 2) return null;
  const area = scroller.getBoundingClientRect();
  const left = getComputedStyle(head).position === "sticky" ? head.getBoundingClientRect().right : area.left;
  const boxes = columns.map(column => column.getBoundingClientRect());
  const firstWhole = boxes.findIndex(box => box.left >= left - 1 && box.right <= area.right + 1);
  // On a very narrow screen a single column may take more than the whole space.
  const first = firstWhole < 0 ? boxes.findIndex(box => box.right > left + 1) : firstWhole;
  if (first < 0) return null;
  const end = boxes.findIndex((box, i) => i > first && box.right > area.right + 1);
  const last = end < 0 ? boxes.length - 1 : end - 1;
  const next = last < boxes.length - 1;
  return { first, last, total: boxes.length, next, offset: next ? boxes[last + 1].right - area.right : 0 };
}

function updateColumnPage(scroller) {
  const page = scroller.previousElementSibling, range = visibleColumns(scroller);
  page.hidden = !range;
  if (range) {
    const { first, last, total, next } = range;
    const label = text.variantRange(first + 1, last + 1, total, next);
    if (page.textContent !== label) page.textContent = label;
  }
}

/** Update the range after drawing the table and restoring its scroll position. */
export function updateColumnPages(host) {
  for (const scroller of host.querySelectorAll(".study-column-room > .study-overview-table")) updateColumnPage(scroller);
}

export function overviewTable(table, { width, minimum, label, growth = false }) {
  table.style.minInlineSize = `${minimum}px`;
  const scroller = element("div", { class: "scroll study-overview-table", role: "region", "aria-label": label,
    tabindex: minimum > width ? 0 : null, "data-growth-overview": growth ? "" : null }, table);
  const page = button("", () => {
    const range = visibleColumns(scroller);
    if (!range) return;
    scroller.scrollLeft = range.next ? scroller.scrollLeft + range.offset : 0;
  }, { class: "quiet study-column-page", hidden: "", "data-action": "study-column-page" });
  scroller.addEventListener("scroll", () => updateColumnPage(scroller), { passive: true });
  return element("div", { class: "study-column-room" }, page, scroller);
}

const placeOf = point => point.coordinates.map(one => `${one.name} ${one.value}`).join(", ");

const factor = value => `×${value !== 0 && Math.abs(value) < 0.01 ? Number(value.toPrecision(3)) : value.toFixed(2)}`;
const limitsText = limits => (limits ?? []).map(one => one.text).join(" · ");

const signedQuantity = (value, label) => value.approx > 0 ? label.replace(/^(≈ )?/, "$1+") : label;

function changeText(effect, metric, format, unit) {
  const { normalization, estimate } = effect;
  if (!format || normalization !== "difference" || estimate?.approx == null) return effectText(effect, metric.share);
  return signedQuantity(estimate, format([{ value: { ...estimate, unit: estimate.unit ?? unit } }])[0]);
}

/** A difference and its interval use the unit of the row and keep their original precision. */
function differenceLines(label, amounts, format) {
  const readings = amounts.map(value => ({
    value: value.exact ? value : { ...value, exact: amountFraction(value)?.join("/") },
  }));
  const shown = format ? format(readings) : amounts.map(tooltipQuantityText);
  const value = shown.map((one, i) => signedQuantity(amounts[i], one)).join(" to ");
  const exact = readings.map(reading => {
    const quantity = format ? format.convert(reading).value : reading.value;
    const precise = tooltipQuantityText(quantity);
    const written = quantity.exact && precise.startsWith("≈ ")
      ? [exactInputText(quantity).replace(/^-/, "−"), unitText(quantity.unit)].filter(Boolean).join(" ")
      : precise;
    return signedQuantity(quantity, written);
  }).join(" to ");
  return value === exact ? [[label, value]] : [[label, value], [text.effect.exact, exact]];
}

const goodOf = ({ direction }, { better }) => direction && better ? (direction > 0) === (better === "higher") : null;

/** The lines of the tooltip of an effect. */
function effectLines(effect, metric, baseline, format) {
  const words = text.effect, { pairs, direction, estimate, interval } = effect, good = goodOf(effect, metric);
  const difference = effect.normalization === "difference";
  const name = difference ? words.difference(baseline) : words.ratio(baseline);
  const level = `${Number((100 * (1 - (effect.significance ?? 0.05))).toPrecision(6))}%`;
  const intervalLabel = words.interval(level);
  const excluded = new Map();
  for (const { reason } of effect.unusable ?? []) excluded.set(reason, (excluded.get(reason) ?? 0) + 1);
  return [
    ...difference && estimate?.unit ? differenceLines(name, [estimate], format) : [[name, effect.text ?? "–"]],
    ...difference && interval?.[0]?.unit ? differenceLines(intervalLabel, interval, format)
      : effect.interval_text || effect.post_hoc ? [[intervalLabel, effect.interval_text ?? words.none]] : [],
    ...good != null ? [[words.result, good ? words.better : words.worse]] : direction === 0 ? [[words.result, words.unclear]] : [],
    [words.pairs, words.of(pairs.usable, pairs.planned)],
    ...[...excluded].map(([reason, count]) => [words.excluded(count), reason]),
  ];
}

function effectOf(effect, metric, baseline, compact, cell, showSupport, format) {
  if (!effect) return "";
  const words = text.effect, { pairs } = effect, good = goodOf(effect, metric), lines = effectLines(effect, metric, baseline, format);
  const { baseline_ratio: ratio, baseline_ratio_pairs: ratioPairs, baseline_ratio_zeros: ratioZeros } = cell;
  const display = effect.normalization === "difference" ? ratio : effect.estimate;
  const support = compact && ratioPairs ? ratioPairs : pairs;
  const mean = support.usable > 1 && (compact ? display : effect.estimate)?.approx != null &&
    (effect.normalization === "ratio" || compact && effect.normalization === "difference");
  if (compact && ratioPairs) lines.unshift([mean ? words.meanPairs : words.ratioPairs, words.of(support.usable, support.planned)]);
  if (display?.exact) lines.unshift([words.ratio(baseline), tooltipQuantityText(display)]);
  if (mean) {
    const sameSeed = metric.axis !== "seed" && cell.points.some(point => point.coordinates.some(one => one.name === "seed"));
    lines.unshift([words.estimate, words.averageRatio(baseline, sameSeed)]);
  }
  const value = tip(element("span", { class: `effect ${compact || good == null ? "unclear" : good ? "better" : "worse"}` },
    compact ? display?.approx == null ? "–" : factor(display.approx) : changeText(effect, metric, format, cell.median?.unit ?? effect.estimate?.unit),
    mean || showSupport && compact ? "" : support.usable ? over({ used: support.usable, planned: support.planned }, words.few) : ""), null, { lines });
  const zeros = compact && ratioPairs ? ratioZeros : effect.zero_pairs;
  const supportNote = (label, explanation) => tip(element("small", { class: "compare-support" }, label), explanation);
  const notes = [];
  if (mean || compact && showSupport) notes.push(supportNote(text.ratioPairs(support.usable, support.planned, mean), text.ratioPairsTip(baseline)));
  if (zeros?.baseline) notes.push(supportNote(text.zeroBaseline(zeros.baseline, support.planned), text.zeroBaselineTip(metric.metric === "draw_losses.lost_volume_ratio")));
  if (zeros?.both) notes.push(supportNote(text.zeroBoth(zeros.both, support.planned), text.zeroBothTip));
  return notes.length ? element("span", {}, value, ...notes) : value;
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
  const lines = cell.median?.exact ? [[cell.runs.used > 1 ? text.median : "", (metric.share ? tooltipShareText : tooltipQuantityText)(cell.median)]] : [];
  // A difference from the baseline that is too small to be written is only in the tooltip of the value.
  const unwritten = !overview && cell.effect && !cell.comparison_reason && !changeText(cell.effect, metric, format, cell.median?.unit);
  if (unwritten) lines.push(...effectLines(cell.effect, metric, baseline, format));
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
  const median = incompleteMedian ? element("span", {}, value, " ",
    tip(element("small", { class: "compare-support" }, text.few(cell.runs.used, cell.runs.planned)), text.measuredPointsTip)) : value;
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

/** The link to a case or run of a variant, with what tells its record from the others, such as the seed. */
export function caseLink({ case_ref: ref, several_events }, link, variant, axis, label = null, exact = null, inline = false) {
  const words = text.timed;
  const caption = label ?? (several_events ? words.run : words.case);
  if (!ref) return tip(element("span", { title: exact }, caption), exact);
  const run = variant?.rows.find(one => one.revision === ref.record_revision);
  const name = run?.point;
  const href = link(ref, several_events ? { several_events } : null);
  const index = (several_events ? words.runRecord : words.caseRecord)(ref.run_index ?? ref.case_index);
  const title = [exact, variant && variantHeading(axis, variant), name, run?.record ?? run?.row, index].filter(Boolean).join(" · ");
  const target = element(href ? "a" : "span", { href, title }, caption);
  if (exact) tip(target, title, { tapFirst: true });
  return name ? element("span", {}, target, inline ? ` · ${name}` : element("small", {}, name)) : target;
}

export function maximumText(reading, value, largest = true) {
  if (reading.bound === "at_least") return text.timed.atLeast(value);
  return largest ? greatest(value, reading.value.approx) : value;
}

/** The names of the rows that say what the largest loss leaves out. */
export const excusedName = { excused: "largest_excused", excused_volume: "largest_excused_volume" };
/** The most traffic that one case of each variant excuses, with a link to that case, and the largest of each run. */
export function excusedCells({ variants: found }, variants, link, axis) {
  const cells = variants.map(one => found.find(each => each.variant_key === one.variant_key));
  const texts = readableReadingFormatter(cells.map(cell => cell?.value))(cells), range = rangeOf({ variants: cells.filter(Boolean) });
  return cells.map((cell, i) => {
    if (!cell) return { value: "–", linked: "–", where: "", partial: "", dots: "" };
    const { value, points, runs } = cell, partial = over(runs);
    if (!value) {
      const missing = tip(element("span", {}, lacking(cell)), ...lackingTip(cell));
      return { value: missing, linked: missing, where: "", partial, dots: "" };
    }
    const shown = maximumText(cell, texts[i], false), exact = tooltipQuantityText(value), { case_ref: ref } = cell;
    const index = ref.run_index === undefined ? text.timed.caseRecord(ref.case_index) : text.timed.runRecord(ref.run_index);
    return { value: tip(element("strong", { class: "value" }, shown), exact),
      linked: element("strong", {}, value.approx > 0 ? caseLink(cell, link, variants[i], axis, shown, exact) : shown),
      where: value.approx > 0 ? element("small", { class: "metric-limit" }, caseLink(cell, link, variants[i], axis, index, null, true)) : "",
      partial, dots: points.length > 1 ? dots(points, range) : "" };
  });
}

/** The comparison of `answer`. `choose` gets the variant whose name was pressed. */
export function comparison(answer, { wide, chosen, every, choose, overview = false, equipmentOnly = false, compactGrowth = false, axisLabel = text.variant, excused = null, link = null }) {
  const { axis, variants } = answer, at = one => variants.findIndex(each => same(each.variant, one));
  const base = variants.find(one => one.baseline), baseline = base && variantHeading(axis, base);
  const others = new Map((answer.other?.metrics ?? []).map(one => [one.metric, one]));
  const nameButton = (one, i) => {
    const label = variantHeading(axis, one);
    return element("span", { class: "variant" }, swatch(i),
      button(label, () => choose(one), { class: "quiet", title: label, "aria-pressed": String(one === chosen), "data-action": `variant-${written(one.variant)}` }),
      one.baseline ? element("small", {}, text.isBaseline) : "");
  };
  const mark = (one, more = "") => [more, one === chosen ? "chosen" : ""].filter(Boolean).join(" ") || null;
  const units = metric => metric.units.length ? element("small", {}, ` ${metric.units.join(", ")}`) : "";
  const metrics = equipmentOnly ? [] : answer.metrics.filter(has);
  const metricRow = metric => {
    const range = rangeOf(metric), other = others.get(metric.metric) ?? (answer.other && { reason: answer.other.scope_reason });
    const timed = metric.question_type === "loss_over_time" && !metric.share && metric.units.length;
    const reference = (other?.variants ?? []).filter(cell => shownBeside(metric.metric, cell));
    // Quantities of a row share a unit.
    const amounts = timed ? [...metric.variants, ...reference].map(cell => cell.median).filter(one => one?.approx != null) : [];
    const format = timed ? readableReadingFormatter(amounts) : null;
    const labels = format?.(amounts.map(value => ({ value }))) ?? [], medians = new Map(amounts.map((one, i) => [one, labels[i]]));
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
  const excusedRow = () => ({ key: excused.key, question: excused.question, name: () => metricName(excusedName[excused.key]),
    cells: excusedCells(excused, variants, link, axis).map(({ value, where, partial, dots }, i) => ({ of: variants[i], i, value, limit: where, partial, dots, effect: "", beside: "" })) });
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
    const groups = new Map(), spared = id === "loss" && excused ? [excusedRow()] : [];
    for (const row of [...ordered, ...extra.map(metricRow), ...spared]) {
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
      one.healthy_load?.text === sharedLoad.text &&
      one.healthy_load?.offered.low.exact === sharedLoad.offered.low.exact &&
      one.healthy_load?.offered.high.exact === sharedLoad.offered.high.exact);

  if (overview && !groups.length && !offered) return null;
  const span = variants.length + 1;
  const table = element("table", { class: `compare ${wide ? "columns" : "stacked"}`, "aria-label": text.comparison });
  const median = metrics.length && answer.point_count > 1
    ? !overview || every ? text.studyMedian(answer.point_label) : text.median : "";
  if (median && (!overview || !wide)) table.append(element("caption", { class: "note" }, median));
  if (wide) {
    table.append(element("thead", {}, element("tr", {}, element("th", { scope: "col" }, axisLabel,
      overview && median ? element("small", {}, median) : ""), ...variants.map((one, i) => element("th", { scope: "col", class: mark(one) }, nameButton(one, i))))),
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
  const found = new Map(), add = (run, reason, metric, state = null) => {
    const key = JSON.stringify([run, reason]), one = found.get(key) ?? { run, reason, state, metrics: [] };
    one.metrics.push(metric);
    found.set(key, one);
  };
  for (const metric of answer.metrics) for (const cell of metric.variants) for (const point of cell.points) if (!point.included) add(point.row, point.reason ?? "–", metric, point.state);
  for (const one of answer.variants) for (const row of one.rows) for (const issue of row.issues) if (![...found.values()].some(each => each.run === row.row && each.reason === issue.message)) add(row.row, issue.message, null);
  if (!found.size) return "";
  // A record that cannot be used has a short reason, and the whole one is its explanation.
  const short = new Map(answer.variants.flatMap(one => one.rows)
    .flatMap(row => row.issues.filter(one => one.reading).map(one => [one.message, one.reading])));
  const reasonOf = ({ reason, state }) => {
    const reading = short.get(reason);
    const label = state ?? reading?.state;
    return label ? tip(element("span", {}, label), reading?.message ?? reason) : recordReason(reason);
  };
  const lines = new Map(), total = answer.variants.flatMap(one => one.rows).length;
  for (const one of found.values()) {
    const key = JSON.stringify([one.reason, one.metrics.map(each => each?.metric)]);
    if (lines.has(key)) lines.get(key).runs.push(one.run);
    else lines.set(key, { ...one, runs: [one.run] });
  }
  // A run without a label is one that the answer names only by its row.
  const called = new Map(answer.variants.flatMap(one => one.rows.map(row =>
    [row.row, one.label == null ? row.row : [variantHeading(answer.axis, one), row.point].filter(Boolean).join(" · ")])));
  const names = list => list.includes(null) || list.length === answer.metrics.length ? words.all : element("ul", {}, ...list.map(one => element("li", {}, nameOf(one, answer))));
  return element("section", { class: "left" }, element("h2", {}, words.title), element("div", { class: "scroll" }, element("table", { class: "rows" },
    element("thead", {}, element("tr", {}, ...[words.run, words.reason, words.metrics].map(one => element("th", { scope: "col" }, one)))),
    element("tbody", {}, ...[...lines.values()].map(one => element("tr", {}, element("th", { scope: "row", title: one.runs.join(", ") }, one.runs.length === total ? words.all : one.runs.map(run => called.get(run) ?? run).join(", ")), element("td", {}, reasonOf(one)), element("td", {}, names(one.metrics))))))));
}

// The quantities of a question, with the run and coverage they refer to.
const quantities = {
  offered: "Offered traffic", delivered: "Delivered traffic", lost: "Lost traffic", flow: "Maximum flow", scale: "Largest scale",
  lost_volume: "Lost volume", worst_loss: "Worst loss rate", time_with_loss: "Time with loss", convergence: "Convergence time", stable_from: "Stable from",
  excused: "Most traffic excused", excused_volume: "Most volume excused",
};
/** The name of a quantity. An answer with one that the page does not know is an error, not a line called "undefined". */
export function quantityName(key) {
  if (!Object.hasOwn(quantities, key)) throw new Error(`No name for the quantity ${key}`);
  return quantities[key];
}
const basis = { healthy: "Healthy", worst: "Worst", first_incomplete: "First incomplete" };

function readingLabels(key, readings) {
  const values = readings.map(reading => reading.values[key]);
  const clock = key === "stable_from" && values.some(value => value != null)
    ? studyClock(readings.map(reading => reading.horizon), values) : null;
  const labels = clock ? values.map(clock) : readingTexts(
    values.map(value => value && ({ value, bound: value.bound })),
    { format: readableReadingFormatter(values) });
  return values.map((value, i) => value == null ? text.noReading : labels[i]);
}

function coverageOf({ covered, horizon }) {
  const [start, end] = covered, values = [start, end, horizon];
  const clock = studyClock([horizon], values);
  return tip(element("span", {}, ` · ${text.readingCoverage(...values.map(clock))}`),
    text.timed.covered(...values.map(momentText)));
}
function subject(item, row) {
  // With planned work the network is not healthy, and the name of the work stands for it.
  const name = [item.study, item.state_name, !(item.state_name && item.basis === "healthy") && basis[item.basis]].filter(Boolean).join(" · ");
  const exact = [row, item.case == null ? null : text.timed.caseRecord(item.case)].filter(Boolean).join(" · ");
  const excusedCase = item.basis === "most_excused" && item.case != null ? text.timed.caseRecord(item.case) : null;
  return tip(element("span", {}, [name, excusedCase].filter(Boolean).join(" · ") || text.run), [exact, item.note].filter(Boolean).join("\n"));
}

function readingCoverage(reading) {
  if (reading.unbounded_cases)
    return tip(element("span", {}, ` · ${text.noLimitCases(reading.unbounded_cases)}`), reading.note);
  const cases = reading.cases;
  if (reading.complete && (!cases || cases.used === cases.planned)) return "";
  if (reading.covered) return coverageOf(reading);
  if (reading.values.scale !== undefined) return "";
  const label = cases ? text.caseCount(cases.used, cases.planned) : text.partialCases;
  return tip(element("span", {}, ` · ${label}`), text.partialCasesTip);
}

function descriptiveValue(reading, key, value, label) {
  const missing = reading.value_states?.[key];
  if (value == null && missing) return tip(element("span", {}, missing.state), missing.message);
  if (key === "convergence" && reading.convergence_gap) {
    const gap = { value, gap: reading.convergence_gap };
    if (value == null) return tip(element("span", {}, lacking(gap)), ...lackingTip(gap));
    const [said, options] = lackingTip(gap);
    return tip(element("span", {}, label), [tooltipQuantityText(value), said].filter(Boolean).join("\n"), options);
  }
  if (key === "convergence" && reading.convergence_reason)
    return tip(element("span", {}, label), [value?.exact && tooltipQuantityText(value), reading.convergence_reason].filter(Boolean).join("\n"));
  return amountTip(value, label);
}

export function readingTable(variants, explanation, reading = null, axis = null) {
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
    element("section", { class: "answer-variant" }, element("h3", {}, tip(element("span", {}, variantHeading(axis, variant)), explanation)),
      ...variant.rows.map(row => element("div", {},
        row.point ? element("h4", {}, row.point) : "",
        ...row.readings.length ? row.readings.map(reading =>
          element("div", {},
            element("p", { class: "note" }, subject(reading, row.row), readingCoverage(reading)),
            element("dl", { class: "facts" }, ...Object.entries(reading.values).flatMap(([key, value]) => [
              element("dt", {}, quantityName(key)), element("dd", {}, descriptiveValue(reading, key, value, shown.get(reading)[key])),
            ])),
          )) : [element("p", { class: "note" }, tip(element("span", {}, row.reading_state?.state ?? text.noReading),
            [row.row, row.reading_state?.message ?? row.reason].filter(Boolean).join("\n")))],
      )),
    ));
}

export function pairedReadings(paired, title, other, axis) {
  if (!paired?.length) return "";
  return element("section", { class: "paired-answers" },
    element("h2", {}, text.questionComparison),
    ...paired.map(pair => {
      const readings = [pair.own, pair.other];
      const name = [variantHeading(axis, { label: pair.variant }), pair.point].filter(Boolean).join(" · ");
      return element("table", { "aria-label": name },
        element("caption", {}, tip(element("span", {}, name), pair.rounding && roundingText(pair.rounding))),
        element("thead", {}, element("tr", {}, element("td", {}),
          element("th", { scope: "col" }, title,
            element("small", {}, subject(pair.own, pair.row))),
          element("th", { scope: "col" }, other,
            element("small", {}, subject(pair.other, pair.other_row))))),
        element("tbody", {}, ...pair.keys.map(key => element("tr", {},
          element("th", { scope: "row" }, quantityName(key)),
          ...readingLabels(key, readings).map((label, i) => element("td", {}, descriptiveValue(readings[i], key, readings[i].values[key], label))),
        ))));
    }),
  );
}

/** The explanations that belong to Compare with, even when the network is unchanged. */
export function comparisonExplanation(other) {
  const words = text.networkDifferences;
  const count = values => values.map(value => value.join(", ") || "none");
  const cells = (other?.metrics ?? []).flatMap(metric => (metric.variants ?? []).filter(cell => cell.shown !== false));
  const notes = [
    text.versusTip,
    other?.scope_reason,
    ...(other?.network_differences ?? []).flatMap(entry => [
      entry.different_samples ? words.samples : "",
      entry.sample_sizes?.length ? words.sampleSizes(...count(entry.sample_sizes)) : "",
      entry.different_seeds?.length ? words.seeds(...count(entry.different_seeds)) : "",
    ]),
    ...(other?.metrics ?? []).map(metric => metric.reason),
    ...cells.flatMap(cell => [
      ...(cell.reasons ?? (cell.reason ? [cell.reason] : [])).filter(reason => reason !== words.offered),
      ...(cell.roundings ?? []).map(roundingText),
      ...(cell.offered ?? []).map(one => text.offers(one.row, quantityText(one.own, "number", true), one.other_row, quantityText(one.other, "number", true))),
    ]),
    ...(other?.reading_notes ?? []),
  ].filter(Boolean);
  return [...new Set(notes)].join("\n");
}

/** Network changes are counted by the existing model diff, for each compared pair. */
export function networkDifferences(other, ownName, otherName, reading = false, stopped = false) {
  if (!other) return [];
  const words = text.networkDifferences;
  const statusOf = (lines, explanation = "") => element("p", { class: "note", role: "status", "aria-label": words.status,
    "data-comparison": JSON.stringify([lines, explanation]) }, tip(element("span", {}, lines.join(" · ")), explanation || null));
  if (reading) return [statusOf([text.readingOther])];
  const comparison = other.network_comparison ?? {}, pending = comparison.pending && !stopped;
  const kind = name => words.kinds[name] ?? name;
  const entries = other.network_differences ?? [];
  const fieldLabel = ({ kind: section, status, field, count }) => status === "changed"
    ? words.changed(field, count, kind(section))
    : words.only(count, kind(section), status === "added");
  const changed = entries.filter(entry => entry.network.total);
  const fieldLists = changed.map(entry => (entry.network.fields ?? []).map(fieldLabel));
  const sameFields = fieldLists.length && fieldLists.every(fields => fields.join("\n") === fieldLists[0].join("\n"));
  const changedPairs = changed.reduce((count, entry) => count + entry.own.length, 0);
  const fieldNames = new Map();
  for (const entry of changed) for (const item of entry.network.fields ?? []) {
    const name = item.status === "changed" ? item.field || kind(item.kind)
      : words.only(null, kind(item.kind), item.status === "added");
    const label = item.status === "changed" ? name : fieldLabel(item);
    fieldNames.set(name, fieldNames.has(name) && fieldNames.get(name) !== label ? name : label);
  }
  const fields = sameFields && fieldLists[0].length ? fieldLists[0] : [...fieldNames.values()];
  const summary = fields.slice(0, 3);
  if (fields.length > 3) summary.push(words.moreFields(fields.length - 3));
  if (!summary.length && changed.length === 1) summary.push(words.changes(changed[0].network.total));
  if (changedPairs && comparison.pairs > 1) summary.push(words.changedPairs(changedPairs, comparison.pairs));
  const missed = (comparison.unavailable ?? 0) + (comparison.missing ?? 0);

  function linesOf(entry) {
    const lines = (entry.network.fields ?? []).map(field => {
      const label = fieldLabel(field);
      if (field.status === "changed") return label;
      return tip(element("span", {}, label), words.onlyIn(field.status === "added" ? otherName : ownName));
    });
    if (entry.network.reading) {
      const { state, message } = entry.network.reading;
      lines.push(tip(element("span", {}, state), message));
    }
    for (const [side, { state, message }] of Object.entries(entry.network.missing ?? {})) {
      lines.push(tip(element("span", {}, `${side === "own" ? text.thisRun : text.otherRun} · ${state}`), message));
    }
    for (const item of entry.selection) {
      const names = (item.labels ?? item.addresses).slice(0, 3);
      const scope = words.selection(item.count, kind(item.kind), item.action, item.side === "own" ? text.thisRun : text.otherRun);
      const more = item.count > names.length ? words.moreElements(item.count - names.length) : "";
      const preview = names.join(", ");
      lines.push(element("div", { class: "study-selection" }, scope, " · ", preview,
        more ? " · " : "", more ? tip(element("span", {}, more), `${preview} · ${more}`) : ""));
    }
    if (entry.failures?.length) lines.push(tip(element("span", {}, words.failures), entry.failures.join(" / ")));
    if (entry.offered_differs) lines.push(words.offered);
    return lines;
  }
  const lines = [
    ...summary,
    pending && !summary.length ? words.pending : "",
    missed ? words.notCompared(missed, comparison.pairs) : "",
    other.scope_reason ? words.scope : "",
    other.reading_comparison?.state,
    entries.some(entry => entry.failures?.length) ? words.failures
      : entries.some(entry => entry.selection.length) ? words.selections : "",
    other.offered_differs ? words.offered : "",
  ].filter(Boolean);
  const details = entries.map(entry => ({ entry, lines: linesOf(entry) })).filter(row => row.lines.length);
  if (!lines.length) return [];
  return [
    statusOf(lines, [other.reading_comparison?.message, pending && summary.length ? words.pending : ""].filter(Boolean).join("\n")),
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
