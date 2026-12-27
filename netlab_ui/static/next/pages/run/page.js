// A run over time. Address: record, question, run, tab, from and to (the part of the time axis).
import { element } from "../../frame/controls.js";
import { openRecord } from "../../frame/record.js";
import { tabs, upLink, without } from "../../frame/tabs.js";
import { text } from "./text.js";

const list = Object.entries(text.tabs).map(([id, label]) => ({ id, label }));

/** One level up: from a part of the time to the whole run, and from the run to the results. */
export const up = state => state.from || state.to ? { page: "run", state: without(state, "from", "to") }
  : { page: "results", state: without(state, "run", "tab") };

export function mount(host, app) {
  async function show(state, visit) {
    host.replaceChildren(upLink(app, up(without(state, "from", "to")), text.back),
      element("h1", {}, state.run ? text.title(state.run) : text.none), tabs(app, "run", list, { label: text.parts }));
    await visit(openRecord(app, host, state.record, visit));
  }
  return { show, up };
}
