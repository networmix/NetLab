// What the forms and the cards of the model page have in common.
import { element, select } from "../../frame/controls.js";
import { kilometres } from "../../editing/levels.js";

/** A name as a person typed it, without the signs that mean something in an address. */
export const clean = name => name.trim().replace(/[/.[\]$*~,\s]+/g, "-").replace(/^-+|-+$/g, "");
/** A number as a person typed it. An empty field is no number. */
export const amount = value => value.trim() === "" ? undefined : Number(value.replace(",", "."));

/** How long one kilometre is in a unit of a model. */
export const perKilometre = { km: 1, m: 1000 };
export const span = (a, b) => a.spot && b.spot ? kilometres(a.spot, b.spot) : null;

const choices = { rate: ["Gb/s", "Mb/s", "kb/s", "Tb/s"], time: ["ms", "s"] };
/** Tells whether nothing in the model has this unit yet. Later a unit would give the present numbers another meaning. */
export function unused(view, what) {
  if (view.stated[what]) return false;
  if (what === "rate") return !view.links.length && !view.demands.length;
  return view.questions.length === 0 && view.links.every(link => link.delay === null) && Object.values(view.times).every(one => !one.stated.length);
}
/** What stands behind a field: the unit, or a choice of it for the first number that has one. */
export const unitOf = (view, what) => unused(view, what) ? select(choices[what].map(one => [one, one]), choices[what][0]) : element("span", {}, view.units[what]);
/** The unit that a person chose behind a field, or undefined when the model has one. */
export const chosenUnit = node => node.tagName === "SELECT" ? node.value : undefined;

/** The links that one line of the file describes stand together: [{ path, links }]. */
export function recordsOf(links) {
  const found = new Map();
  for (const link of links) {
    const key = link.path?.[0] === "network" ? link.path.join("|") : `${link.id}|${link.line}`;
    if (!found.has(key)) found.set(key, { path: link.path, links: [] });
    found.get(key).links.push(link);
  }
  return [...found.values()];
}
