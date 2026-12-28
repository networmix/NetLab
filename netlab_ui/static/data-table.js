// The one table of the screens. It draws the columns and rows of an answer; sorting and filtering are
// requests, so a caller gets the person's choice and draws the next answer.
import { element } from "./dom.js";
import { tip } from "./frame/tips.js";
import { absent, nameText, quantityReadingText, quantityText, unitText } from "./quantity.js";

export function lowerBoundText(value, column) {
  const amount = quantityReadingText({ value, bound: value.bound }, { display: column.display, showUnit: !column.unit });
  return `at least ${amount}`;
}

export function coverageLines(value, description) {
  const coverage = value?.coverage;
  return coverage && coverage.used === coverage.total ? [[coverage.label, description]] : [];
}

const orders = { asc: "ascending", desc: "descending" };

function cellText(value, column) {
  if (value?.reason === "not-recorded" || value?.reason === "mixed-units") return value.state;
  return column.kind === "metric" ? quantityText(value, column.display) : nameText(value);
}

// A long name breaks after its separators.
const breakable = text => String(text).split(/(?<=[_/-])/).flatMap((part, index) => index ? [element("wbr"), part] : [part]);

// cell(row, column, index) may add { text, title, href, bar, tone, note, current, control } to the text of a cell:
// words for the value, a link to follow, the length of a bar from 0 to 1 and its tone, a second line, the selected cell, or a control in its place.
// A row { inside } is one cell across the table, for what the row above it holds.
export function dataTable({ label, columns, rows, sort, onSort, filters, onFilter, cell, className = "", footer }) {
  function heading(column) {
    const order = sort?.key === column.key ? sort.order : undefined;
    const unit = unitText(column.unit);
    const content = [
      element("span", {}, ...breakable(column.label), order ? element("span", { "aria-hidden": "true" }, order === "asc" ? " ↑" : " ↓") : ""),
      column.note || unit ? element("small", {}, column.note ?? unit) : "",
    ];
    let control;
    if (onSort) {
      control = element("button", { type: "button", "data-focus": `sort:${column.key}` }, ...content);
      if (column.headingTip) tip(control, column.headingTip, { tapFirst: true });
      control.addEventListener("click", () => {
        const first = column.kind === "metric" ? "desc" : "asc";
        const second = first === "asc" ? "desc" : "asc";
        onSort({ key: column.key, order: order === first ? second : first });
      });
    }
    return element("th", { scope: "col", "data-kind": column.kind, "aria-sort": order ? orders[order] : null,
      "data-numeric": column.numeric ? "" : null,
      "aria-current": column.current ? "true" : null }, ...column.control ? [column.control] : control ? [tip(control, column.explanation)] : content);
  }

  function filter(column) {
    const input = element("input", {
      type: "text", value: filters[column.key] ?? "", spellcheck: "false", autocomplete: "off", "data-focus": `filter:${column.key}`,
      "aria-label": `Filter ${column.label}`, placeholder: column.kind === "metric" ? "> 0" : "contains",
    });
    input.addEventListener("change", () => {
      input.dataset.sent = input.value;
      onFilter(column.key, input.value.trim());
    });
    return element("td", {}, input);
  }

  function body(row, column, index) {
    const value = row[column.key];
    const extra = cell?.(row, column, index) ?? {};
    const text = value?.bound === "at_least" ? lowerBoundText(value, column) : extra.text ?? cellText(value, column);
    const reason = column.kind === "metric" && absent(value) ? value?.message ?? value?.reason : undefined;
    const recording = value?.recording;
    const mainTitle = extra.title ?? (recording?.reasons?.[value.reason] ? undefined : reason);
    const title = !extra.recording && recording?.message ? [mainTitle, recording.message].filter(Boolean).join(" ") : mainTitle;
    const coverage = value?.coverage;
    const lines = coverageLines(value, extra.coverageNote);
    const main = extra.control ?? (extra.href ? element("a", { href: extra.href }, text) : text);
    const content = [
      !extra.control && lines.length
        ? tip(extra.href ? main : element("span", {}, main), mainTitle, { lines, tapFirst: true })
        : main,
      extra.note ? element("small", {}, extra.note) : "",
      recording ? element("small", {}, extra.recording ?? recording.label ?? `${recording.recorded} of ${recording.total} recorded`) : "",
      coverage && coverage.used < coverage.total ? element("small", {}, coverage.label) : "",
      value?.evidence ? element("small", {}, value.evidence) : "",
    ];
    if (extra.bar !== undefined) {
      const bar = element("span", { class: "screen-bar", "aria-hidden": "true" });
      bar.style.inlineSize = `${100 * extra.bar}%`;
      content.push(element("span", { class: "screen-bar-scale", "aria-hidden": "true" }, bar));
    }
    const lead = index === 0 && column.kind !== "metric";
    return element(lead ? "th" : "td", {
      scope: lead ? "row" : null, "data-kind": column.kind, title: title || null,
      "data-numeric": column.numeric ? "" : null,
      "aria-current": extra.current ? "true" : null, "data-tone": extra.tone,
    }, ...content);
  }

  const line = row => row.inside ? element("tr", { class: "screen-inside" }, element("td", { colspan: columns.length }, ...row.inside)) : element("tr", { "aria-current": row.current ? "true" : null },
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
