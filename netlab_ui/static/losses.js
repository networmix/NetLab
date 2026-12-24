// How often and how much the draws of each variant lose: for all demands or one priority, and past each limit of the
// question that covers them. The answer counts the draws and writes every number and word.
import { dataTable } from "./data-table.js";
import { chooser, element } from "./dom.js";

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

export function lossesBlock({ draw_losses: answer, axis_label: axis }, chosen, { onChoose }) {
  if (!answer) return "";
  const { label, notes, priorities, rows } = answer;
  const at = Math.max(0, priorities.findIndex(item => same(item, chosen ?? null)));
  const limits = answer.limits.filter(item => item.priorities.includes(priorities[at])).map(({ text }) => text);
  const cellsOf = row => row.classes?.find(item => same(item.priority, priorities[at]))?.cells;
  const columns = [{ key: "variant", label: axis ?? "Variant", kind: "dimension" },
    ...answer.columns.filter(({ key }) => rows.some(row => cellsOf(row)?.[key])).map(column => ({ ...column, kind: "metric" })),
    ...limits.map((text, index) => ({ key: `limit:${index}`, label: text, note: "draws past this limit", kind: "metric" }))];
  return element("section", { class: "losses", "aria-label": label }, element("h2", {}, label),
    element("p", { class: "screen-note" }, notes.join(" · ")),
    priorities.length > 1 ? element("div", { class: "screen-controls" }, chooser("Traffic", "losses:priority",
      priorities.map((item, index) => [index, item === null ? "All demands" : `Priority ${item}`]), at, index => onChoose(priorities[index]))) : "",
    dataTable({ label, columns, className: "losses-table", rows: rows.map((row, id) => ({ id, variant: row.label, row })),
      cell({ row }, { key }) {
        if (key === "variant") return { note: row.reason };
        const cell = key.startsWith("limit:") ? row.limits?.[limits[key.slice(6)]] : cellsOf(row)?.[key];
        return cell ? { text: cell.text, note: cell.note ?? undefined } : { text: "–" };
      } }));
}
