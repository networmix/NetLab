// Text of the numbers an answer carries. Unit conversions here are for display only.

import displayUnits from "../../netlab/quantity.json" with { type: "json" };

/** Format numbers for display, keeping the caller's precision and rounding. */
export function numberFormat(options) {
  const format = new Intl.NumberFormat("en-US", options);
  return value => format.format(value).replace("-", "\u2212");
}

const shortDigits = 4;
const whole = numberFormat({ maximumFractionDigits: 0 });
const short = numberFormat({ minimumSignificantDigits: shortDigits, maximumSignificantDigits: shortDigits });
const sharePlaces = 6;  // A smaller part of a percent than its last place is not told apart, as in a tooltip.
const volumeDigits = 9999.5;  // From here on a volume would read as 10,000 and gets the next unit.
const trafficUnits = ["b", "kb", "Mb", "Gb", "Tb", "Pb", "Eb"];

export const absent = value => value == null || typeof value === "object" && !Object.hasOwn(value, "exact") && !Object.hasOwn(value, "approx");

// The numerator and denominator of an exact amount, or null.
function fraction({ exact }) {
  const match = /^(-?\d+)\/(\d+)$/.exec(exact ?? "");
  return match && [BigInt(match[1]), BigInt(match[2])];
}

/** Compare the changes of two pairs of quantities in the same unit. */
export function sameDifference(before, after, otherBefore, otherAfter) {
  const [a, b] = fraction(before), [c, d] = fraction(after);
  const [e, f] = fraction(otherBefore), [g, h] = fraction(otherAfter);
  return (c * b - a * d) * f * h === (g * f - e * h) * b * d;
}

/**
 * A share as a percentage, written alike on every page, alone or beside another one: with one decimal place, or with two
 * digits of what separates it from nothing or all where that is less than 0.1%. A bound is rounded outward.
 */
export function percent(share, bound) {
  const [top, bottom] = percentFraction(asQuantity(share)) ?? [];
  if (bottom == null) return "–";
  const places = percentPlaces(top, bottom);
  return directed(bound) ? percentOf(top, bottom, roundAtPlaces(top, bottom, places, bound))
    : percentOf(top, bottom, roundAtPlaces(top, bottom, Math.min(places, sharePlaces)));
}

/**
 * The difference of two shares in percentage points, with its sign and one decimal place. Below 0.05 it is "", because
 * the two are the same to a reader. The tooltip has the exact ones.
 */
export function pointsText(difference) {
  const [top, bottom] = percentFraction(asQuantity(difference)) ?? [0n, 1n], rounded = roundAtPlaces(top, bottom, 1);
  return rounded.number ? `${top > 0n ? "+" : ""}${decimalText(rounded, 1)} pp` : "";
}

/** One share less another, or null where one is not known. */
export function shareDifference(one, other) {
  const [a, b] = percentFraction(asQuantity(one)) ?? [], [c, d] = percentFraction(asQuantity(other)) ?? [];
  return b && d ? { exact: `${a * d - c * b}/${100n * b * d}` } : null;
}

/** The mark of an axis at a round share. The marks are read as a scale, so 25% has no decimal place. */
export const axisPercent = (share, digits = 6) => `${Number((100 * share).toPrecision(digits))}%`;

/** A share for a tooltip, as a percentage. */
export const tooltipShareText = share => `${tooltipNumber(...percentFraction(asQuantity(share))).text}%`;

/** One share less another for a tooltip, with no fewer decimal places than either of them has there. */
export function tooltipPointsText(one, other) {
  const places = [one, other].map(share => tooltipNumber(...percentFraction(asQuantity(share))).places);
  const [top, bottom] = percentFraction(shareDifference(one, other)), { text } = tooltipNumber(top, bottom, Math.max(...places));
  return `${top > 0n ? text.replace(/^(≈ )?/, "$1+") : text} pp`;
}

// A rate times a time is a volume: Gb/s and ms give Mb.
export function unitText(unit) {
  if (!Array.isArray(unit)) return unit ?? "";
  const [rate, time] = unit, volume = rate.replace(/\/s$/, "");
  return time === "s" ? volume : displayUnits.millisecondVolume[volume] ?? `${rate} × ${time}`;
}

export function quantityText(quantity, display = "number", showUnit = false) {
  if (absent(quantity)) return "–";
  if (display === "percent") return percent(quantity);
  const { exact, approx, unit } = quantity;
  const number = value => (Math.abs(value) >= 1000 || Number.isInteger(value) ? whole : short)(value);
  let text;
  if (approx == null) text = exact.endsWith("/1") ? whole(BigInt(exact.slice(0, -2))) : exact;
  // The scale of a search has a text that never reads as the next probe.
  else if (display === "ratio") text = `${quantity.text ?? number(approx)}×`;
  else text = number(approx);
  return showUnit && unit ? `${text} ${unitText(unit)}` : text;
}

// Some readings carry only a JSON number. Keep its decimal value for formatting.
export function amountFraction(quantity) {
  const exact = fraction(quantity);
  if (exact) return exact;
  const found = /^(-?\d+)(?:\.(\d+))?(?:e([+-]?\d+))?$/.exec(String(quantity.approx));
  if (!found) return null;
  const [, whole, decimal = "", exponent = "0"] = found;
  const places = decimal.length - Number(exponent);
  return [BigInt(whole + decimal) * 10n ** BigInt(Math.max(-places, 0)), 10n ** BigInt(Math.max(places, 0))];
}

/** The percentage of a share as a fraction, or undefined. */
function percentFraction(share) {
  const [top, bottom] = absent(share) ? [] : amountFraction(share) ?? [];
  return bottom && [100n * top, bottom];
}

/** The decimal places of a percentage: one, or two digits of the rest to nothing or all below 0.1%. */
function percentPlaces(top, bottom) {
  const [part, rest] = [top, 100n * bottom - top].map(one => one < 0n ? -one : one), least = part < rest ? part : rest;
  return least === 0n || 10n * least >= bottom ? 1 : 1 - decimalExponent(least, bottom);
}

const directed = bound => bound === "at_least" || bound === "at_most";
const asQuantity = value => typeof value === "number" ? { approx: value } : value;
const compareBounds = ({ top: a, bottom: b }, { top: c, bottom: d }) => {
  const difference = a * d - c * b;
  return difference < 0n ? -1 : difference > 0n ? 1 : 0;
};

/** Display the number of a reading, with outward rounding when it carries a bound. */
export const quantityReadingText = (reading, options) => quantityReadingTexts([reading], options)[0];

/**
 * Comparable bounds share the fewest extra decimal places that keep their exact order. A percentage is written as it is
 * alone.
 */
export function quantityReadingTexts(readings, { display = "number", showUnit = false, digits, minPlaces = -Infinity, writeExact, compareExact = false } = {}) {
  if (display === "percent") return readings.map(reading => percent(reading?.value, reading?.bound));
  const texts = [], groups = new Map();
  for (const [index, reading] of readings.entries()) {
    const { value, bound } = reading ?? {};
    const quantity = asQuantity(value);
    const amount = !absent(quantity) && (compareExact || directed(bound)) && amountFraction(quantity);
    if (!amount) {
      texts[index] = writeExact ? writeExact(quantity) : quantityText(quantity, display, showUnit);
      continue;
    }
    const [top, bottom] = amount, exponent = decimalExponent(top, bottom), unit = unitText(quantity.unit);
    const places = digits == null ? Math.max(0, shortDigits - 1 - exponent) : Math.max(minPlaces, digits - 1 - exponent);
    if (!groups.has(unit)) groups.set(unit, []);
    groups.get(unit).push({ index, bound: directed(bound) ? bound : undefined, top, bottom, places });
  }
  for (const [unit, group] of groups) {
    // At an equal value, the upper bound sorts after the lower bound. Compare
    // the closest displayed pair at every change of exact value.
    const rank = { at_least: 0, undefined: 1, at_most: 2 };
    group.sort((a, b) => compareBounds(a, b) || rank[a.bound] - rank[b.bound]);
    if (!compareExact) {
      let places = group.reduce((most, one) => Math.max(most, one.places), -Infinity);
      let rounded;
      do {
        rounded = group.map(one => roundedValueAt(one, places));
        places += 1;
      } while (group.some((one, i) => i && compareBounds(group[i - 1], one) !== 0 && rounded[i - 1].number >= rounded[i].number));
      group.forEach((one, i) => write(one, rounded[i]));
      continue;
    }
    const places = distinctPlaces(group);
    group.forEach((one, i) => write(one, roundedValueAt(one, places[i])));

    function write({ index }, rounded) {
      const number = decimalText(rounded);
      texts[index] = showUnit && unit ? `${number} ${unit}` : number;
    }
  }
  return texts;
}

/** A rounded percentage never claims nothing or all when the share does not. */
function percentOf(top, bottom, rounded) {
  const all = 100n * bottom;
  if (top === 0n || top === all) return top ? "100%" : "0%";
  if (rounded.number === 0n) return top > 0n ? `<0.${"1".padStart(sharePlaces, "0")}%` : "0%";
  if (rounded.number === 100n * rounded.scale) return top > all ? ">100%" : `>99.${"9".repeat(sharePlaces)}%`;
  return `${decimalText(rounded, 1)}%`;
}

const roundedValueAt = ({ top, bottom, bound }, places) => roundAtPlaces(top, bottom, places, bound);

function distinctPlaces(group) {
  // Give equal amounts the same precision, including their lower and upper bounds.
  const ranges = [];
  for (const [i, one] of group.entries()) {
    const previous = ranges.at(-1);
    if (previous && compareBounds(previous.low, one) === 0) {
      previous.high = one;
      previous.end = i + 1;
    } else ranges.push({ begin: i, end: i + 1, low: one, high: one, places: one.places });
  }
  const overlap = (before, after) => {
    const high = roundedValueAt(before.high, before.places), low = roundedValueAt(after.low, after.places);
    return high.number * low.scale >= low.number * high.scale;
  };
  for (let i = 1; i < ranges.length;) {
    if (!overlap(ranges[i - 1], ranges[i])) {
      i += 1;
      continue;
    }
    let end = i, places = Math.max(ranges[i - 1].places, ranges[i].places);
    while (end + 1 < ranges.length && overlap(ranges[end], ranges[end + 1])) {
      end += 1;
      places = Math.max(places, ranges[end].places);
    }
    // Increase the precision together for every reading in the overlap.
    for (let j = i - 1; j <= end; j += 1) ranges[j].places = places + 1;
    i = Math.max(1, i - 1);
  }
  const places = Array(group.length);
  for (const range of ranges) places.fill(range.places, range.begin, range.end);
  return places;
}

/**
 * Display comparable quantities together in a shared unit, chosen by the largest of them: a volume keeps the unit of the
 * model up to four digits before the point, and other quantities have up to three.
 * Keep the original quantities for fields, addresses and export.
 */
export function readableQuantities(quantities) {
  return readableReadingFormatter(quantities)(quantities.map(value => ({ value })));
}

/** Format groups of readings in the unit chosen from comparable quantities. `convert` uses that unit without rounding. */
export function readableReadingFormatter(quantities) {
  const amounts = quantities.filter(quantity => !absent(quantity));
  const original = Object.assign(readings => quantityReadingTexts(readings, { showUnit: true }), { convert: reading => reading });
  if (!amounts.length || amounts.some(({ approx }) => !Number.isFinite(approx))) return original;

  const unit = unitText(amounts[0].unit) ?? "";
  const rate = unit.endsWith("/s");
  const traffic = trafficUnits.indexOf(rate ? unit.slice(0, -2) : unit);
  const family = traffic >= 0 ? trafficUnits.map(one => rate ? `${one}/s` : one) : ["ms", "s"];
  const indices = amounts.map(amount => family.indexOf(unitText(amount.unit)));
  if (indices.some(index => index < 0)) return original;

  const base = Math.max(...indices);
  const inBase = (amount, index) => amount.approx * 1000 ** (index - base);
  let largest = 0, smallest = Infinity;
  for (const [i, amount] of amounts.entries()) {
    const size = Math.abs(inBase(amount, indices[i]));
    largest = Math.max(largest, size);
    if (size > 0) smallest = Math.min(smallest, size);
  }
  if (traffic >= 0 && !rate) {
    // The rate of a model names the unit of its volumes, whatever its times are in: Gb for Gb/s and ms.
    let own = Math.max(...amounts.map(({ unit }) => trafficUnits.indexOf(Array.isArray(unit) ? unit[0].replace(/\/s$/, "") : unit)));
    while (own < family.length - 1 && largest / 1000 ** (own - base) >= volumeDigits) own += 1;
    return inUnit(own);
  }
  let step = largest === 0 ? 0 : Math.floor(Math.log10(largest) / 3);
  // At three significant digits, 999.5 is already displayed as 1000.
  if (largest / 1000 ** step >= 999.5) step += 1;
  // The smallest nonzero value should still read as at least 0.1 in the shared unit.
  const readableStep = Math.floor((Math.log10(smallest) + 1) / 3);
  return inUnit(Math.max(0, Math.min(base + Math.min(step, readableStep), family.length - 1)));

  function inUnit(index) {
    const convert = reading => {
      const amount = reading?.value;
      if (absent(amount) || !Number.isFinite(amount.approx)) return reading;
      const source = family.indexOf(unitText(amount.unit));
      return source < 0 ? reading : scaleReading(reading, 3 * (source - index), family[index]);
    };
    return Object.assign(readings => quantityReadingTexts(readings.map(convert), { showUnit: true, digits: 3, minPlaces: 0, compareExact: true }), { convert });
  }
}

/** A decimal unit conversion applies to the estimate and the exact reading alike. */
export function scaleReading(reading, power, unit) {
  if (absent(reading?.value)) return reading;
  const { value } = reading, [top, bottom] = (directed(reading.bound) ? amountFraction(value) : fraction(value)) ?? [];
  const exact = top == null ? value.exact : `${top * 10n ** BigInt(Math.max(0, power))}/${bottom * 10n ** BigInt(Math.max(0, -power))}`;
  return { ...reading, value: { ...value, approx: value.approx == null ? value.approx : value.approx * 10 ** power, exact, unit } };
}

/** Convert a volume without losing its exact value. */
export function volumeInUnit(value, unit) {
  const from = trafficUnits.indexOf(unitText(value.unit)), to = trafficUnits.indexOf(unitText(unit));
  return from < 0 || to < 0 ? value : scaleReading({ value }, 3 * (from - to), unit).value;
}

/** Decimal text for editing, or a fraction when the decimal would repeat. */
export function exactInputText(quantity) {
  const [top, bottom] = fraction(quantity);
  let two = 0, five = 0, rest = bottom;
  while (rest % 2n === 0n) {
    two += 1;
    rest /= 2n;
  }
  while (rest % 5n === 0n) {
    five += 1;
    rest /= 5n;
  }
  if (top % rest !== 0n) {
    let divisor = top < 0n ? -top : top, remainder = bottom;
    while (remainder) [divisor, remainder] = [remainder, divisor % remainder];
    return `${top / divisor}/${bottom / divisor}`;
  }
  return decimalText(roundAtPlaces(top, bottom, Math.max(two, five))).replaceAll(",", "").replace("−", "-");
}

function decimalExponent(above, below) {
  above = above < 0n ? -above : above;
  if (above === 0n) return 0;
  let exponent = `${above}`.length - `${below}`.length;
  if (exponent < 0 ? above * 10n ** BigInt(-exponent) < below : above < below * 10n ** BigInt(exponent)) exponent -= 1;
  return exponent;
}

function roundAtPlaces(above, below, places, bound) {
  const scale = 10n ** BigInt(Math.max(0, places)), step = 10n ** BigInt(Math.max(0, -places));
  const numerator = above * scale;
  below *= step;
  let number = numerator / below;
  const remainder = numerator % below;
  const sign = remainder < 0n ? -1n : 1n;
  if (bound === "at_least" && remainder < 0n || bound === "at_most" && remainder > 0n ||
      !bound && 2n * sign * remainder >= below) number += sign;
  return { number: number * step, scale, places: Math.max(0, places) };
}

// An exact amount with some significant digits, never rounded inside its whole part.
function roundedValue([above, below], digits) {
  return roundAtPlaces(above, below, above ? Math.max(0, digits - 1 - decimalExponent(above, below)) : 0);
}

function decimalText({ number, scale, places }, minimum = 0) {
  const positive = number < 0n ? -number : number;
  const rest = places ? `${positive % scale}`.padStart(places, "0").replace(/0+$/, "").padEnd(minimum, "0") : "";
  return `${number < 0n ? "−" : ""}${whole(positive / scale)}${rest && `.${rest}`}`;
}

/** The exact source reading for fields and other uses that require a fraction. */
export function exactText(quantity, showUnit = true) {
  if (quantity == null) return "Unavailable";
  const { exact, unit } = quantity;
  const amount = exact.endsWith("/1") ? exact.slice(0, -2) : exact;
  const units = unitText(unit);
  return showUnit && units ? `${amount} ${units}` : amount;
}

const tooltipPlaces = 6, wholePlaces = 10;
/**
 * A number for a tooltip: a decimal that ends within ten places is whole. Any other is "≈" with at least six places and
 * two digits, and with more of them, up to ten places, where the last ones would be zeros and hide the rest.
 */
function tooltipNumber(top, bottom, least = tooltipPlaces) {
  const whole = roundAtPlaces(top, bottom, wholePlaces), exact = top * whole.scale === whole.number * bottom;
  let places = Math.max(least, 1 - decimalExponent(top, bottom)), rounded = exact ? whole : roundAtPlaces(top, bottom, places);
  while (!exact && rounded.number % 10n === 0n && places < wholePlaces) {
    places += 1;
    rounded = roundAtPlaces(top, bottom, places);
  }
  const text = decimalText(rounded, exact ? 0 : tooltipPlaces);
  return { text: exact ? text : `≈ ${text}`, places: text.split(".")[1]?.length ?? 0 };
}

/** A reading for a tooltip, in its source unit. */
export function tooltipQuantityText(quantity) {
  if (quantity == null) return "Unavailable";
  const amount = amountFraction(quantity), unit = unitText(quantity.unit);
  if (!amount) return quantityText(quantity, "number", true);
  const { text } = tooltipNumber(...amount);
  return unit ? `${text} ${unit}` : text;
}

/** A moment for a tooltip, which can stand close to another: its exact decimals, or where these are too many the fraction. */
export function momentText(quantity) {
  const amount = quantity?.exact && amountFraction(quantity);
  if (!amount) return tooltipQuantityText(quantity);
  const rounded = roundAtPlaces(...amount, 12);
  if (amount[0] * rounded.scale !== rounded.number * amount[1]) return `${tooltipQuantityText(quantity)} (${exactText(quantity)})`;
  return [decimalText(rounded), unitText(quantity.unit)].filter(Boolean).join(" ");
}

// Numbers of one unit that a reader compares: where different ones read alike, they get as many digits as it takes to
// tell them apart. The others keep their text, and no two change their order.
function distinct(quantities, write) {
  const texts = quantities.map(quantity => write(quantity));
  if (!quantities.every(quantity => !absent(quantity) && fraction(quantity))) return texts;
  const alike = new Map();
  for (const [i, text] of texts.entries()) {
    const read = text.replace(/\.0+(?=\D|$)|(\.\d*?)0+(?=\D|$)/, "$1");
    alike.set(read, [...alike.get(read) ?? [], i]);
  }
  for (const group of alike.values()) {
    const values = new Set(group.map(i => quantities[i].exact)).size;
    if (values === 1) continue;
    let digits = 4, shown;
    do {
      digits += 1;
      shown = group.map(i => write(quantities[i], digits));
    } while (new Set(shown).size < values);
    for (const [k, i] of group.entries()) texts[i] = shown[k];
  }
  return texts;
}
export const distinctTexts = (...quantities) => distinct(quantities, (quantity, digits) => digits ? decimalText(roundedValue(fraction(quantity), digits)) : quantityText(quantity));
export const timeTexts = (times, { composite = false } = {}) => distinct(times, (at, digits) => timeText(at, digits, composite));

// Whether a time is written in days, hours, minutes and seconds.
export const isLong = ({ approx, unit }) => approx >= displayUnits.longTime[unit];

// A time as "3 d 1 h 30 min" from ten minutes on, or in its own unit, as in the text of an answer.
export function timeText(quantity, digits, composite = false) {
  if (absent(quantity)) return quantityText(quantity);
  const { approx, unit } = quantity;
  if (!composite && !isLong(quantity)) {
    const limit = displayUnits.longTime[unit];
    if (digits) {
      const rounded = roundedValue(fraction(quantity), digits);
      return limit && rounded.number >= BigInt(limit) * rounded.scale ? "10 min" : `${decimalText(rounded)} ${unit}`;
    }
    // The usual display rounds to whole milliseconds or four significant digits in seconds.
    const step = limit >= 1000 ? 1 : 10 ** (Math.floor(Math.log10(limit)) + 1 - shortDigits);
    return approx >= limit - step / 2 ? "10 min" : `${quantityText(quantity)} ${unit}`;
  }
  const [above, below] = fraction(quantity), minute = 60n * below * (unit === "ms" ? 1000n : 1n);
  const seconds = roundedValue([60n * (above % minute), minute], digits ?? shortDigits);
  const carry = seconds.number === 60n * seconds.scale;
  const minutes = above / minute + (carry ? 1n : 0n);
  const parts = [[minutes / 1440n, "d"], [minutes / 60n % 24n, "h"], [minutes % 60n, "min"]]
    .flatMap(([count, unit]) => count ? [`${whole(count)} ${unit}`] : []);
  if (!carry && seconds.number) parts.push(`${decimalText(seconds)} s`);
  return parts.join(" ") || "0 s";
}

const minuteSteps = [60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400];  // The round steps of an axis from a minute to a day, in seconds.
const roundStep = least => { const power = 10 ** Math.floor(Math.log10(least)); return [1, 2, 5, 10].map(one => one * power).find(one => one >= least * (1 - 1e-9)); };

/**
 * How the times of one run are written wherever they stand: on its axis, at its events and as its duration.
 * The unit is chosen once, from the time `length` that the run covers: ms below 10 s, s below 10 min. There a text has up
 * to as many decimal places as it takes to tell the different `moments` apart, and at least three. From 10 min on `unit`
 * is null, a moment reads "24 d 22:31:47" or "3:05:12", and `duration` gives "1 h 30 min 0.123 s". A moment then has whole
 * seconds, as on a clock that has not yet gone on, and decimals only where it would read as another one of `beside`, the
 * moments that a reader sees next to each other, or as the start. The exact time belongs into its tooltip.
 * The time since an event is not written here.
 */
export function runClock(length, moments = [], beside = moments) {
  const timed = length.unit === "s" || length.unit === "ms", total = length.approx * (length.unit === "s" ? 1000 : 1);
  const long = timed && total >= displayUnits.longTime.ms, unit = !timed ? length.unit : long ? null : total < 10000 ? "ms" : "s";
  const [times, over] = !timed || (unit ?? "s") === length.unit ? [1n, 1n] : unit === "ms" ? [1000n, 1n] : [1n, 1000n];
  const inUnit = at => { const [top, bottom] = amountFraction(at); return { top: top * times, bottom: bottom * over, exact: Boolean(at.exact) }; };
  const known = [{ top: 0n, bottom: 1n }, ...moments.map(inUnit)].sort(compareBounds);
  let places = Math.max(3, 3 - Math.floor(Math.log10(length.approx * Number(times) / Number(over) || 1)));
  const alike = () => {
    const shown = known.map(one => roundAtPlaces(one.top, one.bottom, places).number);
    return shown.some((one, i) => i && one === shown[i - 1] && compareBounds(known[i - 1], known[i]) !== 0);
  };
  while (alike()) places += 1;
  const floor = ({ top, bottom }, digits) => { const scale = 10n ** BigInt(digits); return { number: top * scale / bottom, scale, places: digits }; };
  function onClock({ number, scale, places: digits }) {
    const all = number / scale, rest = number % scale, days = all / 86400n, two = count => `${count}`.padStart(2, "0"), hours = all / 3600n % 24n;
    return `${days ? `${whole(days)} d ${two(hours)}` : hours}:${two(all / 60n % 60n)}:${two(all % 60n)}${rest ? `.${`${rest}`.padStart(digits, "0")}` : ""}`;
  }
  // A number that a drawing has read back stands for the exact time next to it.
  const same = (one, other) => one.exact && other.exact ? compareBounds(one, other) === 0 : roundAtPlaces(one.top, one.bottom, places).number === roundAtPlaces(other.top, other.bottom, places).number;
  const neighbours = [{ top: 0n, bottom: 1n, exact: true }, ...beside.map(inUnit)];
  /** A moment of a long run. `others` stand next to it, besides those that the clock knows. */
  function moment(at, others) {
    const mine = inUnit(at), second = floor(mine, 0);
    const alike = [...neighbours, ...others.map(inUnit)].filter(one => floor(one, 0).number === second.number && !same(one, mine));
    let digits = alike.length ? 3 : 0;
    while (alike.some(one => floor(one, digits).number === floor(mine, digits).number)) digits += 1;
    return onClock(floor(mine, digits));
  }
  function write(at, digits, named = true) {
    const { top, bottom } = inUnit(at), rounded = roundAtPlaces(top, bottom, digits);
    if (!long) return [decimalText(rounded), named && unit].filter(Boolean).join(" ");
    const minute = 60n * rounded.scale, minutes = rounded.number / minute, rest = rounded.number % minute;
    const parts = [[minutes / 1440n, "d"], [minutes / 60n % 24n, "h"], [minutes % 60n, "min"]].flatMap(([count, name]) => count ? [`${whole(count)} ${name}`] : []);
    return [...parts.length ? parts : ["0 min"], ...rest ? [`${decimalText({ ...rounded, number: rest })} s`] : []].join(" ");
  }
  const axisTime = at => { const { top, bottom } = inUnit({ approx: at }); return [top, bottom]; };
  /** The marks of an axis, at most `most` round steps apart, between two numbers in the unit of the answer. The axis names the unit. */
  function ticks(start, end, most) {
    if (!(end > start)) return [];
    const size = Number(over) / Number(times), least = (end - start) / size / most;
    const step = !long || least <= 30 ? roundStep(least) : least <= 86400 ? minuteSteps.find(one => one >= least * (1 - 1e-9)) : 86400 * roundStep(least / 86400);
    const digits = Math.max(places, -Math.floor(Math.log10(step))), found = [];
    for (let i = Math.ceil(start / size / step - 1e-9); i * step * size <= end * (1 + 1e-12); i += 1) {
      const at = Number((i * step * size).toPrecision(12));
      found.push({ at, text: long && step < 60 ? onClock(roundAtPlaces(...axisTime(at), step < 1 ? digits : 0)) : write({ approx: at }, digits, false) });
    }
    return found;
  }
  const duration = at => absent(at) ? "–" : write(at, places);
  return { unit, text: long ? (at, others = []) => absent(at) ? "–" : moment(at, others) : at => duration(at), duration, ticks };
}

export const atLeastMinute = ({ approx, unit }) => approx >= (unit === "ms" ? 60000 : 60);

// A dimension is a name, a number or the parts of a compound variant.
export function nameText(value) {
  if (value == null) return "–";
  if (Array.isArray(value)) return value.map(nameText).join(", ");
  if (typeof value === "object") return Object.entries(value).map(([key, item]) => `${key} ${nameText(item)}`).join(" · ");
  return String(value);
}
