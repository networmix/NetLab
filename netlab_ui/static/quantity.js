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
const hundredths = numberFormat({ minimumFractionDigits: 2, maximumFractionDigits: 2 });
const readable = numberFormat({ maximumSignificantDigits: 3 });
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

function percent(quantity) {
  const share = 100 * quantity.approx;
  const [above, below] = fraction(quantity) ?? [share, 100];
  // A rounded share never claims all or nothing when the exact one does not.
  if (above === below) return "100%";
  if (share >= 99.995 && share < 100.005) return above < below ? ">99.99%" : ">100%";
  if (above > 0 && share < 0.005) return "<0.01%";
  return share === 0 ? "0%" : `${hundredths(share)}%`;
}

// A rate times a time is a volume: Gb/s and ms give Mb.
export function unitText(unit) {
  if (!Array.isArray(unit)) return unit ?? "";
  const [rate, time] = unit, volume = rate.replace(/\/s$/, "");
  return time === "s" ? volume : displayUnits.millisecondVolume[volume];
}

export function quantityText(quantity, display = "number", showUnit = false) {
  if (absent(quantity)) return "–";
  const { exact, approx, unit } = quantity;
  const number = value => (Math.abs(value) >= 1000 || Number.isInteger(value) ? whole : short)(value);
  let text;
  if (approx == null) text = exact.endsWith("/1") ? whole(BigInt(exact.slice(0, -2))) : exact;
  else if (display === "percent") text = percent(quantity);
  // The scale of a search has a text that never reads as the next probe.
  else if (display === "ratio") text = `${quantity.text ?? number(approx)}×`;
  else text = number(approx);
  return showUnit && unit ? `${text} ${unitText(unit)}` : text;
}

/**
 * Display one or more measured quantities in a shared readable unit. Pass only
 * comparable quantities together. Keep the originals for exactText and export.
 */
export function readableQuantities(quantities) {
  return quantities.map(readableQuantityFormatter(quantities));
}

/** Reuse the unit selected for a set of comparable readings on later readings. */
export function readableQuantityFormatter(quantities) {
  const amounts = quantities.filter(quantity => !absent(quantity));
  const original = quantity => quantityText(quantity, "number", true);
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
  let step = largest === 0 ? 0 : Math.floor(Math.log10(largest) / 3);
  // At three significant digits, 999.5 is already displayed as 1000.
  if (largest / 1000 ** step >= 999.5) step += 1;
  // The smallest nonzero value should still read as at least 0.1 in the shared unit.
  const readableStep = Math.floor((Math.log10(smallest) + 1) / 3);
  const index = Math.max(0, Math.min(base + Math.min(step, readableStep), family.length - 1));
  return amount => {
    if (absent(amount)) return "–";
    const source = family.indexOf(unitText(amount.unit));
    if (source < 0 || !Number.isFinite(amount.approx)) return original(amount);
    const scale = 1000 ** (source - index);
    const scaled = amount.approx * scale;
    return `${(Math.abs(scaled) >= 1000 ? whole : readable)(scaled)} ${family[index]}`;
  };
}

// An exact amount with some significant digits, never rounded inside its whole part.
function roundedValue([above, below], digits) {
  let exponent = `${above}`.length - `${below}`.length;
  if (exponent < 0 ? above * 10n ** BigInt(-exponent) < below : above < below * 10n ** BigInt(exponent)) exponent -= 1;
  const places = above ? Math.max(0, digits - 1 - exponent) : 0, scale = 10n ** BigInt(places);
  const number = (2n * above * scale + below) / (2n * below);
  return { number, scale, places };
}

function decimalText({ number, scale, places }) {
  const rest = places ? `${number % scale}`.padStart(places, "0").replace(/0+$/, "") : "";
  return `${whole(number / scale)}${rest && `.${rest}`}`;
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

export const atLeastMinute = ({ approx, unit }) => approx >= (unit === "ms" ? 60000 : 60);

// A dimension is a name, a number or the parts of a compound variant.
export function nameText(value) {
  if (value == null) return "–";
  if (Array.isArray(value)) return value.map(nameText).join(", ");
  if (typeof value === "object") return Object.entries(value).map(([key, item]) => `${key} ${nameText(item)}`).join(" · ");
  return String(value);
}
