// The results of the project: its runs.
import { element } from "../../frame/controls.js";
import { openRecord } from "../../frame/record.js";
import { holds, isStudy } from "../study/running.js";
import { text } from "./text.js";

export function mount(host, app) {
  const { files } = app;

  async function show({ record }, visit) {
    host.replaceChildren();
    if (!await visit(openRecord(app, host, record, visit))) return;
    const { rows, inventory, job } = files.project;
    host.replaceChildren(rows.length ? element("table", { class: "rows" },
      element("thead", {}, element("tr", {}, element("th", {}, text.run), element("th", {}, text.status))),
      element("tbody", {}, ...rows.map(row => element("tr", {},
        element("td", {}, row.time_record ? element("a", { href: app.href("run", { record: row.time_record }) }, row.name) : row.name),
        element("td", {}, row.status)))))
      : element("p", { class: "empty" }, text.none));
    if (inventory.some(file => file.name === record && file.kind === "plan")) {
      host.prepend(element("nav", { class: "parts" },
        element("a", { href: app.href("study", { record }) }, text.study),
        element("a", { href: app.href("tables", { record }) }, text.tables)));
    } else if (record ? holds(job, record) : isStudy(job)) {
      // The study is still computed, and has no plan yet.
      host.prepend(element("nav", { class: "parts" }, element("a", { href: app.href("study", { record }) }, text.study)));
    }
  }
  return { show };
}
