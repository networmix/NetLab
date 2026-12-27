// The tabs of a page and the way up. Both are links, so each tab and each level has an address.
import { element } from "./controls.js";

/** The tab that an address names, or the first one. */
export const chosenTab = (list, state, key = "tab") => (list.find(one => one.id === state[key]) ?? list[0]).id;

/** Tabs of the page `page`: [{ id, label }]. The first one needs no name in the address. */
export function tabs(app, page, list, { key = "tab", label = null } = {}) {
  const chosen = chosenTab(list, app.state, key);
  return element("nav", { class: "parts", "aria-label": label }, ...list.map((one, i) => element("a", {
    href: app.href(page, { ...app.state, [key]: i ? one.id : null }), "aria-current": one.id === chosen ? "true" : null,
  }, one.label)));
}

/** A link to the level above: { page, state }, as the page gives it for Escape. */
export const upLink = (app, { page, state }, label) => element("a", { class: "up", href: app.href(page, state) }, `‹ ${label}`);

/** A state without some of its names. */
export const without = (state, ...names) => Object.fromEntries(Object.entries(state).filter(([name]) => !names.includes(name)));
