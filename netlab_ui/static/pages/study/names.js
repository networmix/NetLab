// The metrics of a comparison: their names, their order on the page and which of them wait behind "More metrics".
import { readTupleKey, tupleKey } from "../../identity.js";
import { element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { metricName } from "../../metrics/metric.js";
import { percent, pointsText, quantityText } from "../../quantity.js";
import { text } from "./text.js";

// [pattern of the reading in a report, group, id of its text, shown at first]
const known = [
  [/^bac\.area$/, "bandwidth", "bac_area", true], [/^bac\.bw_at_(\w+)$/, "bandwidth", "bw_at", true], [/^delivered$/, "bandwidth", null, true],
  [/^draw_losses\.lost_volume_ratio$/, "loss", "lost_volume_ratio", true], [/^draw_losses\.loss_probability$/, "loss", "loss_probability", true],
  [/^draw_losses\.violation_rate$/, "loss", "violation_rate", true], [/^draw_losses\./, "loss", null, false],
  [/^alpha_star$/, "growth", "alpha_star", true],
  [/^latency_stretch\.failure_p(99)$/, "latency", "stretch", true], [/^latency_stretch\./, "latency", null, false],
  [/^cost_power\.cost_per_healthy_delivery$/, "price", "cost", true], [/^cost_power\.power_per_healthy_delivery$/, "price", "power", true],
  [/^cost_power\.cost_per_reliable_delivery$/, "price", "cost_reliable", false], [/^cost_power\.power_per_reliable_delivery$/, "price", "power_reliable", false],
  [/^(time_metrics|campaigns|maintenance|health|finish_by)\./, "time", null, true], [/./, "other", null, true],
];
const reliable = new Set(["cost_reliable", "power_reliable"]);

/** What the page knows about a metric. The share is in its name, or the report has chosen it. */
export function described({ metric }, { reliable_level: level }) {
  const [pattern, group, id, first] = known.find(([one]) => one.test(metric)), found = pattern.exec(metric);
  const share = reliable.has(id) ? level : id && found[1] ? Number(found[1].replace("_", ".")) / 100 : undefined;
  return { group, id, first, share };
}

/** The name of a metric with its explanation. One without a text of its own has the name of `netlab compare`. */
export function nameOf(metric, answer) {
  const { id, share } = described(metric, answer);
  if (id) return metricName(id, { share });
  const name = metric.name ?? metric.units.reduce((label, unit) => label.replace(`, ${unit}`, ""), metric.label);
  const label = name[0].toUpperCase() + name.slice(1);
  return tip(element("span", {}, label), metric.explanation);
}

const signed = value => value < 0 ? "−" : value > 0 ? "+" : "";

const multiple = /^alpha_star$|^latency_stretch\.\w+_p\d+$/;  // A multiple of the traffic, or of the shortest path.

export const number = (value, digits = 3) => Number(value).toLocaleString("en-US", { maximumSignificantDigits: digits });

/** The Overview rounds its medians, with the exact readings in the tooltips. */
export function medianOf(metric, cell, { compact = false } = {}) {
  if (cell.median?.approx == null) return cell.text;
  const ratio = multiple.test(metric.metric);
  if (metric.share) return percent(cell.median);
  return !compact ? quantityText(cell.median, ratio ? "ratio" : "number") : `${number(cell.median.approx)}${ratio ? "×" : ""}`;
}

/** An effect as a factor, or as a signed difference. That of a share is in percentage points, or "" where it is not written. */
export function effectText({ normalization, estimate, text }, share) {
  if (estimate?.approx == null) return text ?? "–";
  if (normalization !== "difference") return `×${Number(estimate.approx.toPrecision(4))}`;
  if (share) return pointsText(estimate);
  const size = Math.abs(estimate.approx);
  return `${signed(estimate.approx)}${size && size < 0.005 ? number(size, 2) : Number(size.toPrecision(3))}`;
}

/** A column names its axis as well as the value. Combined coordinates already carry their names. */
export const variantHeading = (axis, variant) => axis ? `${axis} ${variant.label}` : variant.label;

/**
 * The variant of a row of a table, with its `point`: what the server says beside a number of one run, every coordinate
 * that tells the run from the others, with the seed.
 */
export const variantOf = (axis, row) => [variantHeading(axis, { label: row.variant_label }), row.point].filter(Boolean).join(" · ");

/** The place of the variant that a part of an answer names by its key. Two variants can have one label. */
export const placeOf = (variants, key) => variants.findIndex(one => one.variant_key === key);

export const same = (a, b) => a.type === b.type && a.value === b.value;
/** A value of a study variable as a text of an address, and back. */
export const written = ({ type, value }) => tupleKey([type, value]);
export function readKey(said) {
  const parts = readTupleKey(said);
  if (parts?.length !== 2) return null;
  const [type, value] = parts;
  const valid = {
    null: value === null, bool: typeof value === "boolean", str: typeof value === "string",
    int: typeof value === "string" && /^(0|-?[1-9][0-9]*)$/.test(value), float: Number.isFinite(value),
  };
  return typeof type === "string" && Object.hasOwn(valid, type) && valid[type] ? { type, value } : null;
}

const hues = 8;
/** The color of a variant follows its place in the study. After the last color all are gray. */
export const hue = at => `var(--variant-${at < hues ? at + 1 : "more"})`;

/**
 * Over how many of its planned runs a number stands, where that is not all of them. Every number that several runs give
 * together is shown with this. The answer has the count as `runs` beside the number.
 */
export function over({ used, planned }, words = text.few) {
  return used < planned ? element("small", { class: "few" }, ` ${words(used, planned)}`) : "";
}

/** What a number of several runs of one variant takes together: all of them, or how many of the planned ones. */
export const together = ({ used, planned }, points) => used < planned ? text.few(used, planned) : used > 1 ? text.allOf(points) : "";

/** The API supplies both the visible state and its explanation. */
export function stateTip({ state, message }, label = state) {
  return tip(element("span", {}, label), message);
}

/** The name of a failed element among `rows`. Parallel links have one label, so their addresses tell them apart. */
export function elementName(row, rows) {
  const alike = rows.filter(one => one.label === row.label).length > 1;
  return [row.label, alike && row.address ? element("small", {}, ` ${row.address}`) : "", row.failed_count > 1 ? element("small", {}, ` ×${row.failed_count}`) : ""];
}
