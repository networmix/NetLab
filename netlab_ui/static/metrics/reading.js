// The words of a reading of which a part can be unknown. NetLab decides what is known: `value`, whether it is a `bound`,
// and the `gaps`. A page only writes that, with the same words everywhere.
import { quantityReadingTexts, quantityText } from "../quantity.js";

const many = (n, one) => `${n.toLocaleString("en-US")} ${one}${n === 1 ? "" : "s"}`;
const unreached = "Not reached before the end of the run";
const words = {
  stopped: unreached, not_reached: unreached, not_recorded: "Not recorded", not_run: "Not simulated",
  calculation_failed: "Calculation gave no result",
  no_traffic: "No traffic offered", no_change: "No route changed", no_delay: "No time elapsed", no_time: "No time before the next event", not_in_interval: "Not in this interval",
  interrupted: "Interrupted by the next event",
};
/** Why a reading has no value, in words. */
export const gapText = kind => words[kind];
const nothing = new Set(["no_traffic", "no_change", "no_delay", "no_time", "not_in_interval", "interrupted"]);  // There is nothing to measure, so nothing is unknown.
const short = {
  after: { stopped: n => `${n} not reached`, not_reached: n => `${n} not reached` },
  during: { stopped: n => `${many(n, "run")} ended earlier`, not_reached: n => `${many(n, "run")} ended earlier` },
};
const absent = { no_traffic: n => `${n} without traffic`, no_change: n => `${n} without a route change`, no_delay: n => `${n} without delay`, no_time: n => `${n} with no time before the next event`, not_in_interval: n => `${n} not in this interval`, interrupted: n => `${n} interrupted by the next event` };
const counted = { not_recorded: n => `${n} not recorded`, not_run: n => `${n} not simulated`, calculation_failed: n => `${many(n, "calculation")} gave no result` };

/** The reading as a number, or null where there is none. */
export const numberOf = reading => reading?.value?.approx ?? null;
/** Whether both readings have a value and these are different, however alike they would read. */
export function unlike(one, other) {
  const [a, b] = [one, other].map(numberOf);
  return a !== null && b !== null && (one.value.exact && other.value.exact ? one.value.exact !== other.value.exact : a !== b);
}
const gapsOf = reading => reading.gaps ?? (reading.gap ? [reading.gap] : []);

/** What a run has to record so that the reading is known, as NetLab says it, or null. */
export const needed = reading => gapsOf(reading).find(one => one.kind === "not_recorded" && one.reason)?.reason ?? null;

/** Why a reading has no value. Of several reasons no one stands for all, and `leftOut` tells them. */
export function lacking(reading) {
  const gaps = gapsOf(reading), unknown = gaps.filter(one => !nothing.has(one.kind)), said = new Set((unknown.length ? unknown : gaps).map(one => words[one.kind]));
  return said.size === 1 && !reading.known ? [...said][0] : said.size ? "–" : words.not_run;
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
 * The same for the readings that a reader compares in one row: shares, numbers of a `unit` that `write` writes, or
 * quantities that `format` writes in the unit that it has chosen.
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

/** The shares that a reader compares in one row, each with its text. */
export const sharesOf = readings => new Map(readingTexts(readings).map((shown, i) => [readings[i], shown]));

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
