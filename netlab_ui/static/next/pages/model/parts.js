// What the forms and the cards of the model page have in common.
import { element, select } from "../../frame/controls.js";
import { kilometres } from "../../editing/levels.js";

/** A name as a person typed it, without the signs that mean something in an address. */
export const clean = name => name.trim().replace(/[/.[\]$*~,\s]+/g, "-").replace(/^-+|-+$/g, "");
/** A number as a person typed it, such as 12800, 12,800 or 1,5. An empty field is no number. */
export function amount(value) {
  const said = value.trim();
  if (!said) return undefined;
  return Number(/^[1-9]\d{0,2}(,\d{3})+(\.\d+)?$/.test(said) ? said.replaceAll(",", "") : said.replace(",", "."));
}

/** How long one kilometre is in a unit of a model. */
export const perKilometre = { km: 1, m: 1000 };
export const span = (a, b) => a.spot && b.spot ? kilometres(a.spot, b.spot) : null;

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
    const key = link.path?.[0] === "network" ? link.path.join("|") : `${link.id}|${link.line}`;
    if (!found.has(key)) found.set(key, { path: link.path, links: [] });
    found.get(key).links.push(link);
  }
  return [...found.values()];
}
