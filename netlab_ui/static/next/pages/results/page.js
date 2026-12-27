// The results of the project: its runs.
import { element } from "../../frame/controls.js";
import { text as shared } from "../../frame/text.js";
import { text } from "./text.js";

export function mount(host, app) {
  const { files } = app;
  let opened = null;

  async function show({ record }) {
    if (record && record !== opened) {
      const found = await files.find(record);
      if (!found) { host.replaceChildren(element("p", { class: "empty" }, shared.missing.file(record))); return; }
      await files.open(found.id);
      opened = record;
    }
    const { rows } = files.project;
    host.replaceChildren(rows.length ? element("table", { class: "rows" },
      element("thead", {}, element("tr", {}, element("th", {}, text.run), element("th", {}, text.status))),
      element("tbody", {}, ...rows.map(row => element("tr", {}, element("td", {}, row.name), element("td", {}, row.status)))))
      : element("p", { class: "empty" }, text.none));
  }
  return { show };
}
