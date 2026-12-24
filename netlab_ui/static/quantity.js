// Text of the numbers an answer carries. The answer decides the number, its unit and how it is shown;
// this module only rounds and groups digits.

const grouped = options => {
  const format = new Intl.NumberFormat("en-US", options);
  return value => format.format(value).replaceAll(",", "\u202f").replace("-", "\u2212");
};
const whole = grouped({ maximumFractionDigits: 0 });
const short = grouped({ minimumSignificantDigits: 4, maximumSignificantDigits: 4 });
const hundredths = grouped({ minimumFractionDigits: 2, maximumFractionDigits: 2 });

export const absent = value => value == null || typeof value === "object" && !Object.hasOwn(value, "exact") && !Object.hasOwn(value, "approx");

// The numerator and denominator of an exact amount, or null.
function fraction({ exact }) {
  const match = /^(-?\d+)\/(\d+)$/.exec(exact ?? "");
  return match && [BigInt(match[1]), BigInt(match[2])];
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

const smaller = { Tb: "Gb", Gb: "Mb", Mb: "kb", kb: "b" };

// A rate times a time is a volume: Gb/s and ms give Mb.
export function unitText(unit) {
  if (!Array.isArray(unit)) return unit ?? "";
  const [rate, time] = unit, volume = rate.replace(/\/s$/, "");
  return time === "s" ? volume : smaller[volume];
}

export function quantityText(quantity, display = "number", showUnit = false) {
  if (absent(quantity)) return "–";
  const { exact, approx, unit } = quantity;
  const number = value => (Math.abs(value) >= 1000 || Number.isInteger(value) ? whole : short)(value);
  let text;
  if (approx == null) text = exact.endsWith("/1") ? exact.slice(0, -2) : exact;
  else if (display === "percent") text = percent(quantity);
  else if (display === "ratio") text = `${number(approx)}×`;
  else text = number(approx);
  return showUnit && unit ? `${text} ${unitText(unit)}` : text;
}

// Whether a time is written in days, hours, minutes and seconds.
export const isLong = ({ approx, unit }) => approx >= (unit === "ms" ? 600_000 : 600);

// A time as "3 d 1 h 30 min" from ten minutes on, or in its own unit, as in the text of an answer.
export function timeText(quantity) {
  if (absent(quantity) || !isLong(quantity)) return quantityText(quantity, "number", true);
  const [above, below] = fraction(quantity), scale = below * (quantity.unit === "ms" ? 1000n : 1n);
  const parts = [];
  let left = above;
  for (const [name, size] of [["d", 86400n], ["h", 3600n], ["min", 60n]]) {
    const count = left / (size * scale);
    left -= count * size * scale;
    if (count) parts.push(`${count} ${name}`);
  }
  if (left) parts.push(`${Number((Number(left) / Number(scale)).toPrecision(4))} s`);
  return parts.join(" ");
}

// Two different amounts of one unit, with as many decimals as it takes to tell them apart.
export function distinctTexts(...quantities) {
  const texts = quantities.map(quantity => quantityText(quantity));
  const [a, b] = quantities.map(fraction);
  if (texts[0] !== texts[1] || !a || !b || a[0] * b[1] === b[0] * a[1]) return texts;
  for (let digits = 0; ; digits += 1) {
    const shown = [a, b].map(([above, below]) => {
      const scale = 10n ** BigInt(digits);
      const rounded = (2n * above * scale + below) / (2n * below);
      const rest = digits ? `${rounded % scale}`.padStart(digits, "0").replace(/0+$/, "") : "";
      return `${whole(rounded / scale)}${rest && `.${rest}`}`;
    });
    if (shown[0] !== shown[1]) return shown;
  }
}

// A dimension is a name, a number or the parts of a compound variant.
export function nameText(value) {
  if (value == null) return "–";
  if (Array.isArray(value)) return value.map(nameText).join(", ");
  if (typeof value === "object") return Object.entries(value).map(([key, item]) => `${key} ${nameText(item)}`).join(" · ");
  return String(value);
}

// The exact fraction of a decimal the person set.
export function exactDecimal(text) {
  const match = /^([+-]?)(\d*)(?:\.(\d*))?$/.exec(text.trim());
  if (!match || !(match[2] || match[3])) return null;
  const digits = (match[2] + (match[3] ?? "")).replace(/^0+(?=\d)/, "");
  return `${match[1] === "-" ? "-" : ""}${digits}/1${"0".repeat((match[3] ?? "").length)}`;
}
