// The results of the project: its runs.
import { element } from "../../frame/controls.js";
import { openRecord } from "../../frame/record.js";
import { text } from "./text.js";

export function mount(host, app) {
  const { files } = app;

  async function show({ record }, visit) {
    host.replaceChildren();
    if (!await visit(openRecord(app, host, record, visit))) return;
    const { rows } = files.project;
    host.replaceChildren(rows.length ? element("table", { class: "rows" },
      element("thead", {}, element("tr", {}, element("th", {}, text.run), element("th", {}, text.status))),
      element("tbody", {}, ...rows.map(row => element("tr", {},
        element("td", {}, row.time_record ? element("a", { href: app.href("run", { record: row.time_record }) }, row.name) : row.name),
        element("td", {}, row.status)))))
      : element("p", { class: "empty" }, text.none));
    if (files.project.inventory.some(file => file.name === record && file.kind === "plan")) {
      host.prepend(element("nav", { class: "parts" },
        element("a", { href: app.href("study", { record }) }, text.study),
        element("a", { href: app.href("tables", { record }) }, text.tables)));
    }
  }
  return { show };
}
