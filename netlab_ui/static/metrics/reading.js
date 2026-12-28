// The text of a reading of which a part can be unknown. NetLab decides what is known: `value`, whether it is a `bound`,
// and the `gaps`, each with its short `state` and the `message` that explains it. A page only writes that.
import { pointsText, quantityReadingTexts, quantityText, shareDifference, tooltipPointsText, tooltipShareText } from "../quantity.js";
import { metricText } from "./text.js";

const nothing = new Set(["no_traffic", "no_change", "no_delay", "no_time", "not_in_interval", "interrupted"]);  // There is nothing to measure, so nothing is unknown.
/** How many readings have a state. */
export const counted = (count, state) => `${count.toLocaleString("en-US")} ${state[0].toLowerCase()}${state.slice(1)}`;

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

/** Why a reading has no value. Of several states no one stands for all, and `leftOut` tells them. */
export function lacking(reading) {
  const gaps = gapsOf(reading), unknown = gaps.filter(one => !nothing.has(one.kind)), said = new Set((unknown.length ? unknown : gaps).map(one => one.state));
  return said.size === 1 && !reading.known ? [...said][0] : "–";
}
/** The gaps with the same `key`, each once with its number of readings. */
function together(gaps, key) {
  const found = new Map();
  for (const gap of gaps) {
    const id = key(gap), count = (found.get(id)?.count ?? 0) + (gap.count ?? 1);
    found.set(id, { ...gap, count });
  }
  return [...found.values()];
}
/**
 * The explanation of a reading with gaps, for `tip(node, ...lackingTip(reading))`: every cause with the number of
 * readings that lack for it. A cause that stands for the whole reading needs no number, because its state is on the page.
 */
export function lackingTip(reading) {
  const causes = together(reading ? gapsOf(reading) : [], ({ state, message }) => `${state} ${message}`);
  if (causes.length === 1 && !reading.known && (numberOf(reading) === null || causes[0].count === 1)) return [causes[0].message, {}];
  return [null, { lines: causes.map(({ state, message, count }) => [counted(count, state), message]), scroll: causes.length > 1 }];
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

/** How many of the readings are unknown, for each state. */
export function leftOut(reading) {
  const gaps = gapsOf(reading), unknown = gaps.filter(one => !nothing.has(one.kind));
  // Where there was nothing to measure, for different reasons, the dash needs all of them.
  const told = unknown.length ? unknown : numberOf(reading) === null && gaps.length > 1 ? gaps : [];
  return together(told, one => one.state).map(({ state, count }) => counted(count, state));
}
