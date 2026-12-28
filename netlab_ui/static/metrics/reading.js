// The words of a reading of which a part can be unknown. NetLab decides what is known: `value`, whether it is a `bound`,
// and the `gaps`. A page only writes that, with the same words everywhere.
import { pointsText, quantityReadingTexts, quantityText, shareDifference, tooltipPointsText, tooltipShareText } from "../quantity.js";
import { metricText } from "./text.js";

const many = (n, one) => `${n.toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;
const words = {
  stopped: "Not reached", not_reached: "Not reached", not_recorded: "Not recorded", not_run: "Not simulated", calculation_failed: "Not calculated",
  no_traffic: "No traffic", no_change: "No route changed", no_delay: "No time elapsed", no_time: "No interval", not_in_interval: "Outside interval", interrupted: "Interrupted",
};
const tips = {
  stopped: "Not reached before the end of the run.", not_reached: "Not reached before the end of the run.", calculation_failed: "The calculation gave no result.", no_traffic: "No traffic was offered.",
  no_time: "There is no time before the next event.", not_in_interval: "This is not in the interval that is shown.", interrupted: "Interrupted by the next event.",
};
/** Why a reading has no value, as a short state, and what `gapTip` adds to it in a tooltip, or null. */
export const gapText = kind => words[kind];
export const gapTip = kind => tips[kind] ?? null;
const nothing = new Set(["no_traffic", "no_change", "no_delay", "no_time", "not_in_interval", "interrupted"]);  // There is nothing to measure, so nothing is unknown.
const short = {
  after: { stopped: n => `${n} not reached`, not_reached: n => `${n} not reached` },
  during: { stopped: n => `${many(n, "run")} ended earlier`, not_reached: n => `${many(n, "run")} ended earlier` },
};
const absent = { no_traffic: n => `${n} without traffic`, no_change: n => `${n} without a route change`, no_delay: n => `${n} without delay`, no_time: n => `${n} without interval`, not_in_interval: n => `${n} outside interval`, interrupted: n => `${n} interrupted` };
const counted = { not_recorded: n => `${n} not recorded`, not_run: n => `${n} not simulated`, calculation_failed: n => `${n} not calculated` };

/** The reading as a number, or null where there is none. */
export const numberOf = reading => reading?.value?.approx ?? null;
/** Whether two shares are both known and so far from each other that a page writes their difference. */
export const apart = (one, other) => numberOf(one) !== null && numberOf(other) !== null && pointsText(shareDifference(one.value, other.value)) !== "";
const bounds = { at_least: "at least ", at_most: "up to " };
/**
 * The lines of a tooltip for two shares beside each other, each with its name: both, and their `difference` where it is
 * allowed. Two bounds have none.
 */
export function exactShares([name, one], [otherName, other], difference = true) {
  if (numberOf(one) === null || numberOf(other) === null) return [];
  const exact = ({ value, bound }) => `${bounds[bound] ?? ""}${tooltipShareText(value)}`;
  return [[name, exact(one)], [otherName, exact(other)],
    ...difference && !bounds[one.bound] && !bounds[other.bound] ? [["Difference", tooltipPointsText(one.value, other.value)]] : []];
}
/** These lines for a loss after convergence and another one at the end of the simulation, which a page writes only if they are `apart`. */
export function exactEnd(after, simulated) {
  const lines = exactShares([metricText("loss_after").name, after], [metricText("loss_simulated").name, simulated]);
  return lines[2]?.[1] === "0 pp" ? [] : lines;
}
const gapsOf = reading => reading.gaps ?? (reading.gap ? [reading.gap] : []);

/** What a run has to record so that the reading is known, as NetLab says it, or null. */
export const needed = reading => gapsOf(reading).find(one => one.kind === "not_recorded" && one.reason)?.reason ?? null;

/** Why a reading has no value. Of several reasons no one stands for all, and `leftOut` tells them. */
export function lacking(reading) {
  const gaps = gapsOf(reading), unknown = gaps.filter(one => !nothing.has(one.kind)), said = new Set((unknown.length ? unknown : gaps).map(one => words[one.kind]));
  return said.size === 1 && !reading.known ? [...said][0] : said.size ? "–" : words.not_run;
}
/** What a gap says beyond its state: the reason that NetLab gives, or what the state means. A stopped run gives a code. */
function whyLacking({ kind, reason }) {
  if (!reason) return gapTip(kind) ?? "";
  if (kind === "stopped") return `${gapTip(kind).slice(0, -1)}: ${reason.replaceAll("_", " ")}.`;
  return `${reason[0].toUpperCase()}${reason.slice(1)}${/[.!?]$/.test(reason) ? "" : "."}`;
}
/**
 * The explanation of a reading with gaps, for `tip(node, ...lackingTip(reading))`: every cause with the number of
 * readings that lack for it. A cause that stands for the whole reading needs no number, because its state is on the page.
 */
export function lackingTip(reading) {
  const causes = new Map();
  for (const gap of reading ? gapsOf(reading) : []) {
    const kind = gap.kind === "stopped" ? "not_reached" : gap.kind, why = whyLacking(gap), key = `${kind} ${why}`, was = causes.get(key);
    causes.set(key, { kind, why, count: (was?.count ?? 0) + (gap.count ?? 1) });
  }
  const all = [...causes.values()];
  if (all.length === 1 && !reading.known && (numberOf(reading) === null || all[0].count === 1)) return [all[0].why, {}];
  return [null, { lines: all.map(({ kind, why, count }) => [(short.after[kind] ?? counted[kind] ?? absent[kind])(count), why]), scroll: all.length > 1 }];
}

/**
 * The greatest of several measured values, as its own row writes it. "Up to" is a word for the others and no bound of an
 * unknown value, so nothing is rounded up for it. A text such as "<0.000001%" already says that the value is not above it.
 */
export const greatest = (shown, value) => value > 0 && !/^[<>]/.test(shown) ? `up to ${shown}` : shown;

/** The text of a reading that is the greatest of several, where `shown` is that of the reading alone. */
export const greatestText = (reading, shown) => numberOf(reading) === null || reading.bound === "at_least" || reading.bound === "at_most" ? shown : greatest(shown, numberOf(reading));

/** A value, `at least` a value if it can be larger, or why there is none. `largest` tells that it is the greatest of several. */
export const readingText = (reading, options) => readingTexts([reading], options)[0];

/**
 * The same for several readings: shares, numbers of a `unit` that `write` writes, or quantities that `format` writes in
 * the unit that it has chosen.
 */
export function readingTexts(readings, { largest = false, write, format, unit } = {}) {
  const converted = readings.map(reading => {
    if (numberOf(reading) === null) return reading;
    return { ...reading, value: { ...reading.value, unit: reading.value.unit ?? unit } };
  });
  const shown = format ? format(converted) : quantityReadingTexts(converted, write ? { showUnit: true, digits: 7,
    writeExact: value => value?.approx == null ? quantityText(value, "number", true) : write(value.approx) } : { display: "percent" });
  return converted.map((reading, i) => {
    const said = !reading ? "–" : numberOf(reading) === null ? lacking(reading)
      : reading.bound === "at_least" ? `at least ${shown[i]}` : reading.bound === "at_most" ? `up to ${shown[i]}` : shown[i];
    return largest ? greatestText(reading, said) : said;
  });
}

/** How many of the readings are unknown, for each reason. `phase` is what they measure: `after` or `during` convergence. */
export function leftOut(reading, phase) {
  const counts = new Map(), gaps = gapsOf(reading), unknown = gaps.filter(one => !nothing.has(one.kind));
  // Where there was nothing to measure, for different reasons, the dash needs all of them.
  if (!unknown.length) return numberOf(reading) === null && gaps.length > 1 ? gaps.map(one => absent[one.kind](one.count)) : [];
  for (const { kind, count } of unknown) {
    const name = kind === "stopped" ? "not_reached" : kind;
    counts.set(name, (counts.get(name) ?? 0) + count);
  }
  return [...counts].map(([kind, count]) => (short[phase][kind] ?? counted[kind])(count));
}
