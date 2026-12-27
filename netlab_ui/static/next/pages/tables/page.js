// The tables of a study. Address: record, table, group, filter.
import { element } from "../../frame/controls.js";
import { openRecord } from "../../frame/record.js";
import { upLink, without } from "../../frame/tabs.js";
import { text } from "./text.js";

export const up = state => ({ page: "results", state: without(state, "table", "group", "filter") });

export function mount(host, app) {
  async function show(state, visit) {
    host.replaceChildren(upLink(app, up(state), text.back), element("h1", {}, state.record ?? text.none));
    await visit(openRecord(app, host, state.record, visit));
  }
  return { show, up };
}
