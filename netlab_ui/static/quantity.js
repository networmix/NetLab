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

function percent(value) {
  const share = 100 * value;
  // A rounded share never claims all or nothing when the exact one does not.
  if (share < 100 && share >= 99.995) return ">99.99%";
  if (share > 0 && share < 0.005) return "<0.01%";
  return share === 0 || share === 100 ? `${share}%` : `${hundredths(share)}%`;
}

export function unitText(unit) {
  return Array.isArray(unit) ? unit.join(" × ") : unit ?? "";
}

export function quantityText(quantity, display = "number", showUnit = false) {
  if (absent(quantity)) return "–";
  const { exact, approx, unit } = quantity;
  const number = value => (Math.abs(value) >= 1000 || Number.isInteger(value) ? whole : short)(value);
  let text;
  if (approx == null) text = exact.endsWith("/1") ? exact.slice(0, -2) : exact;
  else if (display === "percent") text = percent(approx);
  else if (display === "ratio") text = `${number(approx)}×`;
  else text = number(approx);
  return showUnit && unit ? `${text} ${unitText(unit)}` : text;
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
