// One case of a record, and a moment of it. Address: record, question, case, at (the moment), tab, node.
import { element } from "../../frame/controls.js";
import { openRecord } from "../../frame/record.js";
import { tabs, upLink, without } from "../../frame/tabs.js";
import { text } from "./text.js";

const list = Object.entries(text.tabs).map(([id, label]) => ({ id, label }));

/** One level up: from a node to the case, and from the case to the results. */
export const up = state => state.node ? { page: "case", state: without(state, "node") }
  : { page: "results", state: without(state, "case", "at", "tab") };

export function mount(host, app) {
  async function show(state, visit) {
    host.replaceChildren(upLink(app, up(without(state, "node")), text.back),
      element("h1", {}, state.case ? text.title(state.case) : text.none), tabs(app, "case", list, { label: text.parts }));
    await visit(openRecord(app, host, state.record, visit));
  }
  return { show, up };
}
