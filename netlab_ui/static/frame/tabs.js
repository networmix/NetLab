// The tabs of a page and the way up. Both are links, so each tab and each level has an address.
import { element } from "./controls.js";

const usualTab = list => list.find(one => one.usual) ?? list[0];
/** The tab that an address names, or else the one that opens first: the `usual` one, or the first of the list. */
export const chosenTab = (list, state, key = "tab") => (list.find(one => one.id === state[key]) ?? usualTab(list)).id;

/** Tabs of the page `page`: [{ id, label, usual }]. The one that opens first needs no name in the address. */
export function tabs(app, page, list, { key = "tab", label = null } = {}) {
  const chosen = chosenTab(list, app.state, key);
  return element("nav", { class: "parts", "aria-label": label }, ...list.map(one => element("a", {
    href: app.href(page, { ...app.state, [key]: one === usualTab(list) ? null : one.id }), "aria-current": one.id === chosen ? "true" : null,
  }, one.label)));
}

/** A link to the level above: { page, state }, as the page gives it for Escape. */
export const upLink = (app, { page, state }, label) => element("a", { class: "up", href: app.href(page, state) }, `‹ ${label}`);

/** A state without some of its names. */
export const without = (state, ...names) => Object.fromEntries(Object.entries(state).filter(([name]) => !names.includes(name)));
