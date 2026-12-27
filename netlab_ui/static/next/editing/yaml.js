// How a value is written in the YAML of a model.

const plain = /^[A-Za-z_$][\w$./-]*$/;
const reserved = /^(true|false|null|yes|no|on|off)$/i;

/** A name or another text, in quotes if YAML needs them. */
export function written(name) {
  if (plain.test(name) && !reserved.test(name)) return name;
  return /[\n\t\\]/.test(name) ? JSON.stringify(name) : `'${name.replace(/'/g, "''")}'`;
}

/** A number as a decimal. YAML 1.1 and 1.2 disagree about exponents, so NetLab-Model refuses some of them. */
export function number(value) {
  const text = String(Number(value) || 0), match = /^(-?)(\d+)(?:\.(\d+))?e([+-]\d+)$/.exec(text);
  if (!match) return text;
  const [, sign, whole, part = "", power] = match, digits = whole + part, point = whole.length + Number(power);
  if (point <= 0) return `${sign}0.${"0".repeat(-point)}${digits}`;
  if (point >= digits.length) return `${sign}${digits.padEnd(point, "0")}`;
  return `${sign}${digits.slice(0, point)}.${digits.slice(point)}`;
}

/** Tells whether two values given as plain data are the same. */
export function equal(a, b) {
  if (a === b) return true;
  if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b)) return false;
  const names = Object.keys(a);
  return names.length === Object.keys(b).length && names.every(name => name in b && equal(a[name], b[name]));
}

/** A value on one line. */
export function flow(value) {
  if (Array.isArray(value)) return `[${value.map(flow).join(", ")}]`;
  if (value && typeof value === "object") {
    return `{${Object.entries(value).map(([key, one]) => `${written(key)}: ${flow(one)}`).join(", ")}}`;
  }
  if (typeof value === "number") return number(value);
  return typeof value === "string" ? written(value) : String(value);
}

/**
 * What follows the colon of a key that stands in column `column`: one line for a short value,
 * and a line for each part of a long one.
 */
export function block(value, column) {
  const short = flow(value), pad = " ".repeat(column + 2);
  const nested = value && typeof value === "object";
  if (!nested || short.length + column < 90 || !Object.keys(value).length) return ` ${short}`;
  if (!Array.isArray(value)) {
    return Object.entries(value).map(([key, one]) => `\n${pad}${written(key)}:${block(one, column + 2)}`).join("");
  }
  if (value.every(one => !one || typeof one !== "object")) {
    const lines = [""];
    for (const one of value.map(flow)) {
      if (lines.at(-1).length + one.length > 96) lines.push("");
      lines[lines.length - 1] += `${lines.at(-1) ? " " : ""}${one},`;
    }
    return ` [${lines.join(`\n${pad}`).slice(0, -1)}]`;
  }
  return value.map(one => `\n${pad}- ${item(one, column + 4)}`).join("");
}

/** An entry of a list after its dash. Its keys stand in column `column`. */
export function item(value, column) {
  const short = flow(value);
  const parts = value && typeof value === "object" && !Array.isArray(value) ? Object.entries(value) : [];
  const [key, only] = parts[0] ?? [];
  if (parts.length === 1 && only && typeof only === "object" && !Array.isArray(only)) {
    return `${written(key)}:${block(only, column)}`;
  }
  if (!parts.length || short.length + column < 90) return short;
  return parts.map(([name, one]) => `${written(name)}:${block(one, column)}`).join(`\n${" ".repeat(column)}`);
}
