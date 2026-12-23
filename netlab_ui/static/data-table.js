// The one table of the screens. It draws the columns and rows of an answer; sorting and filtering are
// requests, so a caller gets the person's choice and draws the next answer.
import { element } from "./dom.js";
import { absent, nameText, quantityText, unitText } from "./quantity.js";

const orders = { asc: "ascending", desc: "descending" };

export function cellText(value, column) {
  return column.kind === "metric" ? quantityText(value, column.display) : nameText(value);
}

// cell(row, column, index) may add { href, bar, note, current, control } to the text of a cell:
// a link to follow, the length of a bar from 0 to 1, a second line, the selected cell, or a control in its place.
export function dataTable({ label, columns, rows, sort, onSort, filters, onFilter, cell, className = "", footer }) {
  function heading(column) {
    const order = sort?.key === column.key ? sort.order : undefined;
    const unit = unitText(column.unit);
    const content = [
      element("span", {}, column.label, order ? element("span", { "aria-hidden": "true" }, order === "asc" ? " ↑" : " ↓") : ""),
      column.note || unit ? element("small", {}, column.note ?? unit) : "",
    ];
    let control;
    if (onSort) {
      control = element("button", { type: "button", "data-focus": `sort:${column.key}` }, ...content);
      control.addEventListener("click", () => {
        const first = column.kind === "metric" ? "desc" : "asc";
        const second = first === "asc" ? "desc" : "asc";
        onSort({ key: column.key, order: order === first ? second : first });
      });
    }
    return element("th", { scope: "col", "data-kind": column.kind, "aria-sort": order ? orders[order] : null,
      "aria-current": column.current ? "true" : null }, ...column.control ? [column.control] : control ? [control] : content);
  }

  function filter(column) {
    const { text = "", error } = filters[column.key] ?? {};
    const id = `filter-error-${columns.indexOf(column)}`;
    const input = element("input", {
      type: "text", value: text, spellcheck: "false", autocomplete: "off", "data-focus": `filter:${column.key}`,
      "aria-label": `Filter ${column.label}`, placeholder: column.kind === "metric" ? "> 0" : "contains",
      "aria-invalid": error ? "true" : null, "aria-describedby": error ? id : null,
    });
    input.addEventListener("change", () => onFilter(column.key, input.value.trim()));
    return element("td", {}, input, error ? element("small", { id, class: "screen-error" }, error) : "");
  }

  function body(row, column, index) {
    const value = row[column.key];
    const extra = cell?.(row, column, index) ?? {};
    const text = cellText(value, column);
    const reason = column.kind === "metric" && absent(value) ? value?.reason : undefined;
    const content = [
      extra.control ?? (extra.href ? element("a", { href: extra.href }, text) : text),
      extra.note ? element("small", {}, extra.note) : "",
    ];
    if (extra.bar !== undefined) {
      const bar = element("span", { class: "screen-bar", "aria-hidden": "true" });
      bar.style.inlineSize = `${100 * extra.bar}%`;
      content.push(bar);
    }
    const lead = index === 0 && column.kind !== "metric";
    return element(lead ? "th" : "td", {
      scope: lead ? "row" : null, "data-kind": column.kind, title: reason ?? null,
      "aria-current": extra.current ? "true" : null,
    }, ...content);
  }

  const line = row => element("tr", { "aria-current": row.current ? "true" : null },
    ...columns.map((column, position) => body(row, column, position)));
  const table = element("table", { class: `screen-table ${className}`.trim() },
    element("caption", { class: "visually-hidden" }, label),
    element("thead", {},
      element("tr", {}, ...columns.map(heading)),
      ...onFilter ? [element("tr", { class: "screen-filters" }, ...columns.map(filter))] : []),
    element("tbody", {}, ...rows.map(line)),
    ...footer ? [element("tfoot", {}, line(footer))] : []);
  return element("div", { class: "screen-scroll", role: "region", "aria-label": label, tabindex: "0" }, table);
}
