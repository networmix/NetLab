// How numbers of NetLab's answers are written on the pages of the results.
import { numberFormat, readableQuantities, unitText } from "../quantity.js";

const amountText = numberFormat({ maximumSignificantDigits: 4 });
const timeText = numberFormat({ maximumSignificantDigits: 7 });
const timeCeiling = numberFormat({ maximumSignificantDigits: 7, roundingMode: "ceil" });

/** A share as a percentage. What is lost never reads as nothing, and what is left never as everything. */
export function percent(share) {
  if (share <= 0) return "0%";
  if (share >= 1) return "100%";
  return share < 0.001 ? "<0.1%" : share > 0.999 ? ">99.9%" : `${(share * 100).toFixed(1)}%`;
}

export const amount = (value, unit) => unit ? `${amountText(value)} ${unit}` : amountText(value);
/** A time of a run. It keeps more digits, because close steps have to differ. */
export const time = (value, unit) => unit ? `${timeText(value)} ${unit}` : timeText(value);

/** A time that another one does not exceed: it is rounded up, so that the text keeps the promise. */
export const timeAtMost = (value, unit) => [timeCeiling(value), unit].filter(Boolean).join(" ");

/** A rate that lasts a time, in a unit of its size: 133300 of Gb/s and ms are 133 Gb. */
export function volume(value, rate, unit) {
  const over = [rate, unit];
  return rate?.endsWith("/s") && ["s", "ms"].includes(unit) && unitText(over) ? readableQuantities([{ approx: value, unit: over }])[0] : volumeExactly(value, rate, unit);
}
/** The same with all its digits, for a tooltip. */
export const volumeExactly = (value, rate, unit) => `${exactNumber(value)} ${rate?.endsWith("/s") && unit === "s" ? rate.slice(0, -2) : [rate, unit].filter(Boolean).join(" × ")}`.trim();

/** Round numbers from 0 to at least `end`, at most `most` steps apart. */
export function ticks(end, most) {
  if (!(end > 0)) return [0];
  const raw = end / most, power = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(one => one * power).find(one => one >= raw * (1 - 1e-9));
  return Array.from({ length: Math.ceil(end / step - 1e-9) + 1 }, (_, i) => Number((i * step).toPrecision(12)));
}

/** An exact time such as 1/3 as a number. */
export function exactNumber(exact) {
  const [top, under = "1"] = String(exact).split("/");
  const approximateTop = Number(top), approximateUnder = Number(under);
  if (Number.isFinite(approximateTop) && Number.isFinite(approximateUnder)) {
    return approximateTop / approximateUnder;
  }
  if (!/^[+-]?\d+$/.test(top) || !/^\d+$/.test(under)) return approximateTop / approximateUnder;

  const signed = BigInt(top), denominator = BigInt(under);
  if (denominator === 0n) return approximateTop / approximateUnder;
  const negative = signed < 0n, numerator = negative ? -signed : signed;
  if (numerator === 0n) return approximateTop / approximateUnder;

  let exponent = numerator.toString(2).length - denominator.toString(2).length;
  if (exponent > 1024) return negative ? -Infinity : Infinity;
  if (exponent < -1075) return negative ? -0 : 0;
  if (numerator << BigInt(Math.max(-exponent, 0)) < denominator << BigInt(Math.max(exponent, 0))) {
    exponent--;
  }
  if (exponent > 1023) return negative ? -Infinity : Infinity;

  // Round the ratio to a binary64 significand, including subnormals.
  const shift = Math.max(exponent - 52, -1074);
  const scaledTop = numerator << BigInt(Math.max(-shift, 0));
  const scaledUnder = denominator << BigInt(Math.max(shift, 0));
  let significand = scaledTop / scaledUnder;
  const twiceRemainder = 2n * (scaledTop % scaledUnder);
  if (twiceRemainder > scaledUnder || (twiceRemainder === scaledUnder && significand % 2n === 1n)) {
    significand++;
  }
  const value = Number(significand) * 2 ** shift;
  return negative ? -value : value;
}
