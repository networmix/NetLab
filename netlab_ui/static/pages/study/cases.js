// One value of every case: its curve for each variant, a limit on it, and the kinds of failure that go beyond the limit.
import { button, element, input, segmented, select } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { metricName } from "../../metrics/metric.js";
import { absent, axisPercent, exactInputText, numberFormat, quantityReadingTexts, quantityText, readableReadingFormatter, unitText, volumeInUnit } from "../../quantity.js";
import { curves } from "./curve.js";
import { lossCurves, saveLossCurve } from "./loss-curve.js";
import { swatch } from "./marks.js";
import { elementName, over, placeOf, stateTip, variantHeading } from "./names.js";
import { axisSelection } from "./selection.js";
import { text } from "./text.js";

const words = text.cases;
const few = 20;  // The elements of a kind that are shown before a person asks for all.

/** The least width in which the kinds of failure have a column for each variant. */
export const least = variants => 100 + 90 * variants.length;

/** A typed limit as an exact fraction, or null. A percentage is a share of one. */
export function readLimit(said, display) {
  const scale = display === "percent" ? 2 : 0;
  const fraction = /^\s*(\d+)\/(\d+)\s*%?\s*$/.exec(said);
  if (fraction) {
    const denominator = BigInt(fraction[2]);
    return denominator ? `${BigInt(fraction[1])}/${denominator * 10n ** BigInt(scale)}` : null;
  }
  const [, whole, rest = "", exponent = "0"] = /^\s*(\d+)(?:[.,](\d+))?(?:e([+-]?\d+))?\s*%?\s*$/i.exec(said) ?? [];
  if (whole === undefined || Math.abs(Number(exponent)) > 400) return null;
  const power = BigInt(rest.length + scale) - BigInt(exponent), integer = BigInt(whole + rest);
  return power < 0n ? `${integer * 10n ** -power}/1` : `${integer}/${10n ** power}`;
}

const focusOf = ([variant_key, weight_kind, kinds]) => ({ variant_key, weight_kind, kinds });

/**
 * What the page asks for. The address keeps a limit as [operator, exact value, unit], or as "none", and a kind of failure
 * as [key of the variant, kind of weight, its rules].
 */
export const asked = (state, { question, study }) => {
  const { metric, limit, kind, seed } = state;
  return {
    ...kind ? { focus: focusOf(JSON.parse(kind)) } : {},
    selection: { question, ...axisSelection(state), ...study ? { study } : {}, ...seed ? { seed_keys: [seed] } : {} }, ...metric ? { metric } : {},
    ...limit ? { limits: limit === "none" ? [] : [limit].map(one => JSON.parse(one)).map(([op, exact, unit]) => ({ metric, op, exact, unit })) } : {},
  };
};

/** `points` names what a variant takes together, if it has several. */
export function distribution(found, variants, { axis: variantAxis, width, move, table, every, points, record }) {
  const { distribution: shown, limits, metrics, failure_kinds: failures } = found;
  if (!shown?.series.length) return element("p", {}, found.state ? stateTip(found)
    : tip(element("span", {}, words.none), words.noneTip));
  const { display, unit } = shown, limit = limits[shown.limit], at = one => placeOf(variants, one.variant_key);
  const heading = one => variantHeading(variantAxis, variants[at(one)]);
  const bounded = shown.curve === "loss_bounds";
  const number = value => quantityText({ approx: value }, display);
  const tick = display === "percent" ? axisPercent : (value, digits) => `${numberFormat({ maximumSignificantDigits: digits })(value)}${display === "ratio" ? "×" : ""}`;
  const unitKey = one => JSON.stringify(one.points[0]?.value.unit);
  const valuesByUnit = new Map();
  if (bounded) {
    for (const one of shown.series) {
      if (!one.points.length) continue;
      const key = unitKey(one);
      if (!valuesByUnit.has(key)) valuesByUnit.set(key, []);
      for (const point of one.points) valuesByUnit.get(key).push(point.value);
    }
  }
  const axes = new Map([...valuesByUnit].map(([key, values]) => [key, readableReadingFormatter(values)]));
  const axis = axes.get(JSON.stringify(unit));
  const fieldUnit = axis?.convert({ value: { approx: 0, unit } }).value.unit ?? unit;
  const name = unitText(fieldUnit) || (display === "percent" ? "%" : display === "ratio" ? "×" : "");
  const pooled = shown.series.filter(one => one.seed === null), weights = [...new Set(pooled.map(one => one.weight_kind))];

  const known = new Map(metrics.filter(one => one.distribution).map(one => [one.distribution, one.label]));
  const metric = select([...known], shown.metric);
  metric.addEventListener("change", () => move({ metric: metric.value, limit: null, kind: null }));
  const entered = axis && limit ? exactInputText(volumeInUnit(limit, fieldUnit)) : limit?.input ?? "";
  const pastLabel = limit && shown.past.label_template
    ? shown.past.label_template.replace("{amount}", [entered, name].filter(Boolean).join(" "))
    : shown.past.label;
  const box = input({ inputmode: "decimal", size: 8, placeholder: words.noLimit, "aria-label": words.limit, value: entered });
  const problem = element("span", { class: "problem", role: "alert" });
  box.addEventListener("change", () => {
    const exact = readLimit(box.value, display), empty = !box.value.trim();
    problem.textContent = exact || empty ? "" : words.number;
    if (exact || empty) {
      const source = axis && exact ? volumeInUnit({ exact, unit: fieldUnit }, unit).exact : exact;
      move({ metric: shown.metric, kind: null, limit: empty ? "none" : JSON.stringify([shown.curve === "at_or_above" ? "ge" : "le", source, unit]) });
    }
  });
  const picker = (label, control, after = "") => element("label", { class: "picker" }, element("span", {}, label), control, after);

  const scaleValues = new Map(shown.metric === "scale"
    ? found.variants.map(one => [one.variant_key, one.values_by_weight_kind]) : []);
  const scaleMeans = (series, kind) => shown.metric === "scale" ? series.flatMap(one => {
    const coverage = scaleValues.get(one.variant_key)?.[kind]?.scale?.case_coverage ?? [];
    if (!coverage.length) return [];
    const line = ({ used, total, weight_share, value }) => words.scaleMean(
      used ? quantityText(value, "ratio") : null, used, total, quantityText(weight_share, "percent"), kind);
    const label = heading(one);
    if (coverage.length === 1 && !coverage[0].label) {
      return element("p", { class: "note" }, label ? `${label} · ` : "", line(coverage[0]));
    }
    return element("details", {}, tip(element("summary", {}, words.scaleMeans(label)), words.scaleMeansTip),
      element("ul", {}, ...coverage.map(point => element("li", {}, `${point.label} · `, line(point)))));
  }) : [];

  // Counts of draws and chances do not add up, so each has its own curves and its own table.
  const part = kind => {
    const series = pooled.filter(one => one.weight_kind === kind);
    // One seed is the whole curve already.
    const seeds = shown.series.filter(one => one.seed !== null && one.weight_kind === kind);
    const thin = seeds.filter(one => seeds.some(each => each.variant_key === one.variant_key && each.seed !== one.seed));
    const status = (reason, share) => reason ? stateTip(reason, `${reason.state} ${quantityText(share, "percent")}`) : "";
    const note = (one, reason, share) => element("p", { class: "note" }, `${heading(one)} · `, status(reason, share));
    const missing = series.filter(one => one.unmeasured_state).map(one => note(one, one.unmeasured_state, one.unmeasured_share));
    const noTraffic = series.filter(one => one.no_traffic_state).map(one => note(one, one.no_traffic_state, one.no_traffic_share));
    const allNoTraffic = series.every(one => one.no_traffic_share?.exact === "1/1");
    const undecided = pastLabel ? series.filter(one => one.past.unmeasured_state)
      .map(one => note(one, one.past.unmeasured_state, one.past.unmeasured_share)) : [];
    const key = one => element("span", {}, swatch(at(one)), heading(one),
      one.runs.used < one.runs.planned ? tip(over(one.runs), words.measuredRunsTip) : "");
    return element("section", {}, weights.length > 1 ? element("h2", {}, words.kinds[kind]) : "",
      element("p", { class: "keys" }, ...series.map(key)), points ? element("p", { class: "note" }, text.taken.together(points)) : "",
      ...allNoTraffic ? noTraffic : [
      ...scaleMeans(series, kind), ...plot(series, thin), ...missing, ...noTraffic, ...undecided,
        pastLabel ? beyond(kind, series) : "", pastLabel && found.participants?.focus?.weight_kind === kind ? inside(found.participants) : ""]);
  };

  function plot(series, seeds) {
    const line = one => ({ at: at(one), name: heading(one) });
    if (!bounded) {
      const step = one => ({ ...line(one), steps: one.steps.map(([cases, value]) => [cases, value, value, value]) });
      const lines = series.map(step);
      return lines.some(one => one.steps.length) ? [curves(lines, width,
        { title: shown.label, number, tick, limit: limit?.approx, thin: seeds.map(step) })] : [];
    }
    const bounds = one => ({ ...line(one), points: one.points, series: one, seed: one.seed, thin: one.seed !== null });
    const lines = series.filter(one => one.points.length).map(bounds);
    if (!lines.length) return [];
    const thin = seeds.filter(one => one.points.length).map(bounds);
    const groups = new Map();
    for (const one of lines) {
      const key = unitKey(one);
      groups.set(key, [...groups.get(key) ?? [], one]);
    }
    return [element("div", { class: "study-toolbar" }, button(text.studyRows.csv, () => saveLossCurve(record, found.selection, [...lines, ...thin]),
        { disabled: found.progress.running ? "" : null })), ...Array.from(groups, ([key, group]) => lossCurves(group,
      thin.filter(one => unitKey(one) === key), width, JSON.stringify(limit?.unit) === key ? limit.approx : null, axes.get(key)))];
  }

  const shareTexts = shares => quantityReadingTexts(shares.map(value => ({ value, bound: value.bound })), { display: "percent" })
    .map((label, i) => shares[i].state ? stateTip(shares[i]) : shares[i].bound === "at_least" ? `at least ${label}` : label);
  const linked = (share, query, label = shareTexts([share])[0]) => absent(share) ? label : element("a", { href: table(query) }, label);

  const decisionCoverage = ({ past: { runs }, runs: measured }) =>
    runs.used === runs.planned && runs.used !== measured.used
      ? element("small", { class: "few" }, ` ${text.few(runs.used, runs.planned)}`)
      : over(runs);

  const choose = one => move({ kind: JSON.stringify([one.variant_key, one.weight_kind, one.kinds]), objects: null });

  /** The elements that failed in the cases of one kind and one variant. */
  function inside({ focus, label, failure_address, rows, state, message }) {
    const same = failures.filter(one => one.weight_kind === focus.weight_kind && JSON.stringify(one.kinds) === JSON.stringify(focus.kinds)), id = one => one.variant_key;
    const own = pooled.find(one => one.weight_kind === focus.weight_kind && id(one) === id(focus));
    const choice = same.length > 1 ? element("div", { class: "bar-line" }, segmented(text.variant, same.map(one => ({ id: id(one), label: heading(one) })), id(focus), next => choose(same.find(one => id(one) === next)))) : "";
    const visible = rows.slice(0, every ? rows.length : few);
    const labels = visible.map(row => shareTexts([row.shares.past, row.shares.alone, row.past_share]));
    const shares = [[words.failed, null], [pastLabel, (row, i) => linked(row.shares.past, row.table_query, labels[i][0])],
      [metricName("sole"), (row, i) => labels[i][1]], [tip(element("span", { class: "metric-label" }, words.own), words.ownTip), (row, i) => labels[i][2]]];
    return element("section", { class: "inside" }, element("h2", {}, tip(element("span", {}, label ?? words.none), failure_address)), decisionCoverage(own), choice, rows.length ? element("div", { class: "scroll" }, element("table", { class: "rows", "aria-label": words.inside },
      element("thead", {}, element("tr", {}, ...shares.map(([one, value]) => element("th", { scope: "col", class: value ? "number" : null }, one)))),
      element("tbody", {}, ...visible.map((row, i) => element("tr", {}, element("th", { scope: "row" }, ...elementName(row, rows)), ...shares.slice(1).map(([, value]) => element("td", { class: "number" }, value(row, i)))))))) : element("p", {}, state ? stateTip({ state, message })
        : focus.kinds?.length === 0 ? tip(element("span", {}, label ?? words.intact), words.intactTip)
        : tip(element("span", {}, words.nobody), words.nobodyTip)),
      !every && rows.length > few ? element("p", { class: "note" }, `${text.loss.first(few, rows.length)} `, button(text.loss.every, () => move({ objects: "all" }), { class: "quiet", "data-action": "objects" })) : "");
  }

  function beyond(kind, series) {
    const rows = failures.filter(one => one.weight_kind === kind), key = one => JSON.stringify(one.kinds), kinds = new Map(rows.map(one => [key(one), one]));
    const compared = [...[...kinds.keys()].map(id => rows.filter(row => key(row) === id).map(row => row.share)), series.map(one => one.past.share)];
    const captions = new Map(compared.flatMap(shares => shareTexts(shares).map((label, i) => [shares[i], label])));
    const open = id => found.participants?.focus?.weight_kind === kind && key(found.participants.focus) === id;
    // A kind that a variant does not list has none of its cases, unless a value or a cause of some is not recorded.
    const share = (one, id) => {
      const own = rows.filter(row => row.variant_key === one.variant_key), cell = own.find(row => key(row) === id);
      if (one.no_traffic_share?.exact === "1/1") return stateTip(one.no_traffic_state);
      if (cell) return linked(cell.share, cell.table_query, captions.get(cell.share));
      return absent(one.past.share) && one.past.share.reason !== "threshold-undecided" || own.some(row => !row.kinds) ? stateTip(one.past.missing_cause) : "0%";
    };
    const name = one => [swatch(at(one)), heading(one), decisionCoverage(one)];
    const lines = [...[...kinds].map(([id, row]) => ({
      label: tip(button([...new Set(rows.filter(one => key(one) === id).map(one => one.label))].join(", "), () => choose(rows.find(row => key(row) === id)), { class: "quiet", "aria-pressed": String(open(id)), "data-action": `kind-${id}` }), row.failure_address), value: one => share(one, id),
    })), { label: words.all, class: "sum",
      value: one => one.no_traffic_share?.exact === "1/1" ? stateTip(one.no_traffic_state) : linked(one.past.share, one.past.table_query, captions.get(one.past.share)) }];
    const table = element("table", { class: "rows", "aria-label": pastLabel }, element("caption", {}, pastLabel));
    if (least(series) <= width) table.append(element("thead", {}, element("tr", {}, element("th", { scope: "col" }, words.failed), ...series.map(one => element("th", { scope: "col", class: "number" }, ...name(one))))),
      element("tbody", {}, ...lines.map(line => element("tr", { class: line.class }, element("th", { scope: "row" }, line.label), ...series.map(one => element("td", { class: "number" }, line.value(one)))))));
    else table.append(...lines.map(line => element("tbody", { class: line.class }, element("tr", {}, element("th", { scope: "rowgroup", colspan: 2 }, line.label)),
      ...series.map(one => element("tr", {}, element("th", { scope: "row", class: "place" }, ...name(one)), element("td", { class: "number" }, line.value(one)))))));
    return element("div", { class: "scroll" }, table);
  }

  return element("div", {}, element("div", { class: "choices" }, picker(words.metric, metric), picker(words.limit, box, element("span", {}, name)), problem), ...weights.map(part));
}
