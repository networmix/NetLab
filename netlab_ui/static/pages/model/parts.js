// What the forms and the cards of the model page have in common.
import { parseDocument } from "../../editor-deps.js";
import { number } from "../../editing/yaml.js";
import { tupleKey } from "../../identity.js";
import { element, select } from "../../frame/controls.js";
import { text } from "./text.js";

/** A name as a person typed it, without the signs that mean something in an address. */
export const clean = name => name.trim().replace(/[/.[\]$*~,\s]+/g, "-").replace(/^-+|-+$/g, "");
function decimal(value) {
  const said = value.trim();
  return /^[1-9]\d{0,2}(,\d{3})+(\.\d+)?$/.test(said) ? said.replaceAll(",", "") : said.replace(",", ".");
}

/** Tells whether the file would get the whole number that a text stands for, in any notation that `BigInt` reads. Of the others, such as 1e16, none is taken from where whole numbers get rounded. */
function kept(said) {
  const value = Number(said);
  try { return BigInt(said) === BigInt(number(value)); } catch { return Number.isInteger(value) ? Number.isSafeInteger(value) : true; }
}
/** Tells whether the page would round a whole number in a typed value, or in a list or a map there. */
export function rounds(value) {
  let found = !kept(decimal(value));
  const see = (_, one) => { found ||= typeof one === "bigint" ? !kept(String(one)) : Number.isInteger(one) && !Number.isSafeInteger(one); return one; };
  for (const said of [value, `[${value}]`]) {
    const tree = parseDocument(said, { intAsBigInt: true });
    try { if (!tree.errors.length) tree.toJS({ reviver: see }); } catch { /* An alias without an anchor has no value. */ }
  }
  return found;
}
/** Why a typed value was refused: `otherwise`, unless the page cannot hold one of its numbers. */
export const refusal = (value, otherwise) => rounds(value) ? text.needYaml : otherwise;

/** A number as a person typed it, such as 12800, 12,800 or 1,5. An empty field is no number, nor is one that the page would round. */
export function amount(value) {
  const said = decimal(value), read = Number(said);
  return !said ? undefined : Number.isFinite(read) && kept(said) ? read : Number.NaN;
}

/** Move the decimal point before parsing the number in the model's unit. */
export function scaledAmount(value, places) {
  const match = /^([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:e([+-]?\d+))?$/i.exec(decimal(value));
  if (!match || rounds(value)) return undefined;
  const scaled = Number(`${match[1]}e${Number(match[2] ?? 0) + places}`);
  return Math.abs(scaled) <= Number.MAX_SAFE_INTEGER ? scaled : undefined;
}

export const unitChoices = { rate: ["Gb/s", "Mb/s", "kb/s", "Tb/s"], time: ["ms", "s"], length: ["km", "m"] };
/** Tells whether nothing in the model has this unit yet. Later a unit would give the present numbers another meaning. */
export function unused(view, what) {
  if (view.stated[what]) return false;
  if (what === "length") return view.cables.every(cable => cable.length === null);
  if (what === "rate") return !view.links.length && !view.demands.length;
  return view.questions.every(one => one.type !== "loss_over_time") && view.links.every(link => link.delay === null) && Object.values(view.times).every(one => !one.stated.length);
}
/** What stands behind a field: the unit, or a choice of it for the first number that has one. */
export const unitOf = (view, what) => unused(view, what) ? select(unitChoices[what].map(one => [one, one]), unitChoices[what][0]) : element("span", {}, view.units[what]);
/** The unit that a person chose behind a field, or undefined when the model has one. */
export const chosenUnit = node => node.tagName === "SELECT" ? node.value : undefined;

/** The links that one line of the file describes stand together: [{ path, links }]. */
export function recordsOf(links) {
  const found = new Map();
  for (const link of links) {
    const key = link.path?.[0] === "network" ? tupleKey(["path", ...link.path]) : tupleKey(["row", link.id, link.line]);
    if (!found.has(key)) found.set(key, { path: link.path, links: [] });
    found.get(key).links.push(link);
  }
  return [...found.values()];
}
