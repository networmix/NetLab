// The tables of a study. Address: record, table, group, filter.
import { element } from "../../frame/controls.js";
import { upLink, without } from "../../frame/tabs.js";
import { text } from "./text.js";

export const up = state => ({ page: "results", state: without(state, "table", "group", "filter") });

export function mount(host, app) {
  function show(state) {
    host.replaceChildren(upLink(app, up(state), text.back), element("h1", {}, state.record ?? text.none));
  }
  return { show, up };
}
