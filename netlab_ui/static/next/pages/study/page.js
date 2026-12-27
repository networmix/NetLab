// A study: its variants side by side. Address: record, question, tab, variant, versus (the record beside it).
import { element } from "../../frame/controls.js";
import { openRecord } from "../../frame/record.js";
import { tabs, upLink, without } from "../../frame/tabs.js";
import { text } from "./text.js";

const list = Object.entries(text.tabs).map(([id, label]) => ({ id, label }));

/** One level up: from a variant to the study, and from the study to the results. */
export const up = state => state.variant ? { page: "study", state: without(state, "variant") }
  : { page: "results", state: without(state, "tab", "versus") };

export function mount(host, app) {
  async function show(state, visit) {
    host.replaceChildren(upLink(app, up(without(state, "variant")), text.back),
      element("h1", {}, state.record ?? text.none), tabs(app, "study", list, { label: text.parts }));
    if (!await visit(openRecord(app, host, state.record, visit)) || !state.record) return;
    const { missing_publications: paths } = await visit.request("/screens/study", { selection: {} });
    if (paths?.length) host.append(element("details", { class: "note" },
      element("summary", {}, text.missingPublications(paths.length)),
      element("p", {}, text.lookedBeside),
      element("ul", {}, ...paths.map(path => element("li", {}, element("code", {}, path))))));
  }
  return { show, up };
}
