// The tables screen: the rows of an answer with filters, sorting, grouping and a pivot. The person's choice
// is the request, and the request is the link, so a number of the study opens here with its filters set.
import { dataTable } from "./data-table.js";
import { chooser, element, redraw } from "./dom.js";
import { absent, quantityText, unitText } from "./quantity.js";

const page = 100;
const most = 500;
const asked = ["snapshot", "table", "selection", "filters", "sort", "group_by", "pivot", "value", "load_ref"];

export function mount(outlet, context) {
  const csv = element("button", { class: "action", type: "button" }, "CSV");
  let request;
  // What the shown rows answer, and how many of them there are.
  let shown = {};
  csv.addEventListener("click", () => context.download("table", { ...request, format: "csv" }));

  async function update(state, signal) {
    request = Object.fromEntries(asked.filter(key => state[key] !== undefined).map(key => [key, state[key]]));
    request.selection ??= {};
    const asks = JSON.stringify({ ...request, snapshot: undefined });
    const again = shown.asks === asks;
    const answer = await read(again ? Math.max(page, shown.rows) : page, signal);
    // More rows and the file come from the records of this answer.
    if (!answer.progress.running) request.snapshot = answer.snapshot;
    context.crumbs({ text: answer.title, href: context.link("study", { selection: request.selection }) }, "tables");
    // A new drawing would close a list that is open.
    const text = JSON.stringify(answer);
    if (again && shown.text === text) return;
    shown = { asks, text };
    draw(state, answer);
  }

  // As many rows as are shown already. Records that change between two pages end the reading; the next answer follows.
  async function read(wanted, signal) {
    const answer = await context.request("table", { ...request, limit: Math.min(most, wanted) }, signal);
    while (answer.next && answer.rows.length < wanted) {
      try {
        const added = await context.request("table", { ...request, limit: Math.min(most, wanted - answer.rows.length), cursor: answer.next }, signal);
        answer.rows.push(...added.rows);
        answer.next = added.next;
      } catch (error) {
        if (error.code !== "conflict") throw error;
        break;
      }
    }
    return answer;
  }

  function draw(state, answer) {
    shown.rows = answer.rows.length;
    const { columns, rows, filters, tables, matched, available, total, next, available_columns: every } = answer;
    const grouped = answer.group_by.length > 0;
    const own = new Map();
    const others = [];
    for (const filter of filters) {
      if (filter.key && columns.some(item => item.key === filter.key) && !own.has(filter.key)) own.set(filter.key, filter);
      else others.push(filter);
    }
    const without = filter => filters.filter(item => item !== filter).map(asSent);

    const tabs = element("nav", { class: "screen-tabs", "aria-label": "Tables" }, ...tables.map(item => item.available
      ? element("a", { href: context.link("tables", { snapshot: state.snapshot, selection: state.selection, table: item.key,
        load_ref: item.key === answer.table ? state.load_ref : undefined }),
        "aria-current": item.key === answer.table ? "page" : null, "data-focus": `table:${item.key}` }, item.label)
      : element("span", { class: "screen-note" }, `${item.label}: ${item.message}`)));

    const dimensions = every.filter(item => item.kind === "dimension" && item.groupable !== false);
    const groups = element("fieldset", {}, element("legend", {}, "Group by"), ...dimensions.map(item => {
      const box = element("input", { type: "checkbox", "data-focus": `group:${item.key}` });
      box.checked = answer.group_by.includes(item.key);
      box.addEventListener("change", () => {
        const group_by = box.checked ? [...answer.group_by, item.key] : answer.group_by.filter(key => key !== item.key);
        const pivot = group_by.length && answer.pivot && !group_by.includes(answer.pivot) ? answer.pivot : undefined;
        context.change({ group_by, pivot, value: pivot && answer.value, sort: undefined });
      });
      return element("label", {}, box, ` ${item.label}`);
    }));
    const measures = every.filter(item => item.kind === "metric");
    const pivots = dimensions.filter(item => !answer.group_by.includes(item.key));
    const controls = [groups];
    if (grouped) {
      controls.push(chooser("Columns", "pivot", [["", "all measures"], ...pivots.map(item => [item.key, item.label])], answer.pivot ?? "",
        pivot => context.change({ pivot: pivot || undefined, value: pivot ? answer.value ?? measures[0].key : undefined, sort: undefined })));
      if (answer.pivot) {
        controls.push(chooser("Value", "value", measures.map(item => [item.key, item.label]), answer.value,
          value => context.change({ value, sort: undefined })));
      }
    }
    controls.push(element("p", { class: "screen-note", role: "status" },
      `${count(total)} ${total === 1 ? "row" : "rows"} from ${count(matched)} of ${count(available)}`));
    if (filters.length) {
      const clear = element("button", { class: "action", type: "button", "data-focus": "clear" }, "Clear filters");
      clear.addEventListener("click", () => context.change({ filters: undefined }));
      controls.push(clear);
    }

    const chips = others.map((filter, index) => {
      const drop = element("button", { type: "button", "aria-label": `Remove the filter ${filter.text}`, "data-focus": `chip:${index}` }, "×");
      drop.addEventListener("click", () => context.change({ filters: without(filter) }));
      return element("li", {}, [filter.label, filter.text].filter(Boolean).join(" "), " ", drop);
    });

    const pivoted = columns.filter(item => item.pivot);
    const weightPivot = ["weight", "hit"].includes(answer.value);
    const basis = (row, column) => weightPivot ? row.weight_kinds?.[column.key] : undefined;
    const longest = new Map();
    for (const row of rows) {
      for (const column of pivoted) {
        const key = basis(row, column);
        longest.set(key, Math.max(longest.get(key) ?? 0, row[column.key]?.approx ?? 0));
      }
    }
    const lead = columns.find(item => item.key === "case")?.key ?? columns.find(item => item.kind === "dimension")?.key;
    const table = dataTable({
      label: tables.find(item => item.key === answer.table).label, rows, className: "tables-rows",
      // A single row holds its own value. How values are combined matters for groups and for the total.
      columns: columns.map(item => (grouped || answer.pivot) && item.summary_label
        ? { ...item, note: [item.summary_label, unitText(item.unit)].filter(Boolean).join(", ") } : item),
      sort: answer.sort[0], onSort: sort => context.change({ sort: [sort] }, { replace: true }),
      filters: Object.fromEntries([...own].map(([key, filter]) => [key, filter.text])),
      onFilter(key, text) {
        const kept = without(own.get(key));
        context.change({ filters: text ? [...kept, { key, text }] : kept });
      },
      footer: !grouped && !answer.pivot && answer.summary && rows.length
        ? { ...answer.summary, id: "summary", [columns[0].key]: "All" } : undefined,
      cell(row, column) {
        if (row.id === "summary") return { note: absent(row[column.key]) ? undefined : column.summary_label };
        const value = row[column.key];
        if (column.key === "failure_group" && row.failure_group_label) return { text: row.failure_group_label };
        const scale = column.pivot && longest.get(basis(row, column));
        const extra = scale && !absent(value) ? { bar: Math.max(0, value.approx) / scale } : {};
        if (column.key === "variant" && row.variant_label) extra.text = row.variant_label;
        if (row.table_query && column.kind === "metric" && !absent(value)) {
          extra.href = context.link("tables", { ...row.table_query, filters: [...row.table_query.filters, ...column.filters ?? []].map(asSent) });
        } else if (row.case_ref && column.key === lead) {
          extra.href = context.link("case", { snapshot: answer.snapshot, ref: row.case_ref, axis: request.selection?.axis, demand: row.demand, failure_group: row.failure_group });
        }
        return extra;
      },
    });
    const more = element("button", { class: "action", type: "button", "data-focus": "more" }, "Show more");
    let asking = false;
    more.addEventListener("click", async () => {
      if (asking) return;
      if (answer.progress.running) {
        // The pages of an answer that still grows do not fit together, so it is read again with more rows.
        shown.rows += page;
        return context.change({}, { replace: true });
      }
      asking = true;
      const added = await context.more("table", { ...request, limit: page, cursor: next });
      asking = false;
      if (!added) return;
      draw(state, { ...answer, rows: [...rows, ...added.rows], next: added.next });
      // With the last page the button is gone, and the table takes the focus.
      if (!added.next) outlet.querySelector(".screen-scroll").focus({ preventScroll: true });
    });
    redraw(outlet, tabs, incomplete(answer.missing), element("div", { class: "screen-controls" }, ...controls),
      chips.length ? element("ul", { class: "screen-chips", "aria-label": "Filters" }, ...chips) : "",
      table, next ? element("p", { class: "tables-more" }, more, ` ${count(rows.length)} of ${count(total)} rows shown`) : "");
  }

  return { update, actions: [csv] };
}

// The rows and totals say nothing of the results that are missing, so the page does, before them.
function incomplete(missing) {
  if (!missing.length) return "";
  const found = missing.reduce((sum, item) => sum + (item.cases ?? 1), 0);
  return element("details", { class: "tables-missing", open: missing.length <= 3 ? "" : null },
    element("summary", { "data-focus": "missing" }, `Incomplete: ${count(found)} ${found === 1 ? "result is" : "results are"} missing`),
    element("ul", {}, ...missing.map(item => element("li", {}, `${item.row}${item.cases ? `, ${count(item.cases)} ${item.cases === 1 ? "case" : "cases"}` : ""}: ${item.message}`))));
}

// A filter goes back in the form the answer gave it, without the text made for the person.
function asSent({ key, op, value, any }) {
  return any ? { any } : { key, op, value };
}

const count = value => quantityText({ exact: `${value}/1`, approx: value });
