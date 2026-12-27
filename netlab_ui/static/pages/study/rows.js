// Cases and Demands use the checked table order for the screen, links and CSV.
import { dataTable } from "../../data-table.js";
import { exactText } from "../../dom.js";
import { button, element, input } from "../../frame/controls.js";
import { absent, quantityText, readableQuantities } from "../../quantity.js";
import { over } from "./names.js";
import { text } from "./text.js";

const pageSize = 50;
const names = { cases: "case_summary", demands: "demand_summary" };
export const isRowsTab = name => Object.hasOwn(names, name);

export function designOf(variants, key, readKey, same) {
  const wanted = key && readKey(key);
  return variants.find(one => wanted && same(one.variant, wanted)) ?? variants.find(one => one.baseline) ?? variants[0];
}

export function rowsQuery(state, answer, chosen) {
  const panel = state.tab, direct = panel === "demands" && state.demand;
  const variant = direct && state.demand_variant ? state.demand_variant : chosen?.variant_key;
  const selection = {
    question: answer.question, study: answer.study ?? null,
    ...variant ? { variant_keys: [variant] } : {},
    ...state.seed ? { seed_keys: [state.seed] } : {},
  };
  const filter = (key, op, value) => ({ key, op, value });
  const find = state.find?.trim();
  const filters = direct ? [filter("demand", "eq", state.demand)]
    : !find ? [] : panel === "cases"
      ? [{ any: ["name", "kind"].map(key => filter(key, "contains", find)) }]
      : [filter("demand", "contains", find)];
  return {
    selection, table: direct ? "demands" : names[panel], filters, include_axes: true,
    sort: state.sort ? [{ key: state.sort, order: state.order ?? "asc" }]
      : direct ? [{ key: "loss", order: "desc" }] : [],
    limit: pageSize, cursor: state.cursor, snapshot: state.snapshot,
  };
}

function shownColumns(found, { timed, narrow, allVariants, sort }) {
  const all = found.columns;
  const has = key => found.rows.some(row => !absent(row[key]));
  const variant = allVariants ? ["variant"] : [];
  const keys = found.table === names.cases
    ? ["name", ...timed ? ["lost", "loss_share"] : ["loss_share", ...has("path_share") ? ["path_share"] : []],
      ...narrow ? [] : ["kind"], ...variant, ...has("occurrences") ? ["occurrences"] : [], ...has("chance") ? ["chance"] : []]
    : found.table === names.demands ? ["demand", ...variant, "offered", "loss_probability", "most", "loss"]
      : ["case", "offered", "delivered", "loss"];
  const active = sort ?? found.sort[0]?.key;
  const index = keys.indexOf(active);
  if (narrow && index > 1) keys.splice(1, 0, ...keys.splice(index, 1));
  return keys.flatMap(key => all.filter(column => column.key === key));
}

/** The query and its snapshot are also the address of the neighbouring cases. */
export function rowsPanel(found, state, { timed, narrow, chooseDesign, open, move, save, href, table }) {
  const words = text.studyRows;
  if (!found) return [chooseDesign, element("p", { class: "note", role: "status" }, text.readingTab)];
  const columns = shownColumns(found, { timed, narrow, allVariants: state.variant === "all", sort: state.sort });
  const direct = found.table === "demands", cases = found.table === names.cases;
  const formatted = new Map(), metrics = columns.filter(col => col.kind === "metric" && col.display !== "percent");
  const together = keys => {
    const readings = readableQuantities(found.rows.flatMap(row => keys.map(key => row[key])));
    keys.forEach((key, index) => formatted.set(key,
      new Map(found.rows.map((row, i) => [row, readings[i * keys.length + index]]))));
  };
  const rates = metrics.map(col => col.key).filter(key => ["offered", "most", "delivered", "loss"].includes(key));
  if (rates.length) together(rates);
  for (const { key } of metrics) if (!formatted.has(key)) together([key]);
  const search = input({ type: "search", value: state.find ?? "", "aria-label": cases ? words.findCase : words.findDemand,
    placeholder: cases ? words.findCase : words.findDemand, "data-action": "study-find" });
  const form = element("form", { class: "study-find" }, search, element("button", { type: "submit" }, words.search));
  form.addEventListener("submit", event => {
    event.preventDefault();
    move({ find: search.value.trim() || null, cursor: null, snapshot: null });
  });
  const changePage = cursor => move({ cursor, snapshot: found.snapshot });
  const line = found.rows.length ? words.page(found.offset + 1, found.offset + found.rows.length, found.total) : words.noRows;
  const waiting = found.progress?.running;
  const toolbar = element("div", { class: "study-toolbar" }, chooseDesign, direct ? element("a", {
    href: href({ ...state, demand: null, demand_variant: null, cursor: null, snapshot: null, sort: null, order: null }),
  }, words.allDemands) : form,
  button(words.csv, save, { disabled: waiting || !save ? "" : null }));

  function cell(row, column) {
    const key = column.key, value = row[key];
    if (cases && key === "name") return { href: open(row.case_ref, row), note: narrow && row.kind !== row.name ? row.kind : null, title: row.affected?.join(", ") };
    if (direct && key === "case") return {
      href: open(row.case_ref, row),
      text: row.affected?.length ? row.affected.join(", ") : row.kind ?? String(row.case),
      note: row.affected?.length ? row.kind : null,
    };
    if (key === "demand") return {
      href: href({ ...state, demand: row.demand, demand_variant: row.variant_key, cursor: null, snapshot: found.snapshot, sort: null, order: null }),
    };
    if (key === "variant") return { text: row.variant_label };
    if (absent(value)) return {};
    if (key === "occurrences" && !absent(row.total_occurrences)) return {
      text: words.occurrences(quantityText(value), quantityText(row.total_occurrences)),
      title: `${exactText(value)} / ${exactText(row.total_occurrences)}`,
    };
    return {
      text: formatted.get(key)?.get(row),
      title: key === "path_share" && !absent(row.path) ? exactText(row.path) : value.exact ? exactText(value) : undefined,
      bar: cases && key === "loss_share" && value.approx > 0 ? value.approx : undefined,
      href: key === "most" && row.most_case_ref && value.approx > 0 ? open(row.most_case_ref, row) : null,
    };
  }
  return [
    toolbar,
    over(found.runs),
    direct ? element("h2", {}, state.demand) : "",
    table ? element("p", {}, element("a", { href: table }, text.tables)) : "",
    waiting ? element("p", { class: "note", role: "status" }, text.readingTab) : "",
    found.rows.length ? dataTable({
      label: text.tabs[state.tab], columns: columns.map(col => ({ ...col, unit: formatted.has(col.key) ? null : col.unit })),
      rows: found.rows, sort: found.sort[0], cell, className: "study-rows",
      onSort: ({ key, order }) => move({ sort: key, order, cursor: null, snapshot: null }),
    }) : found.message ? element("p", { class: "note", role: "status" }, found.message) : "",
    element("div", { class: "study-toolbar", "aria-label": words.pages },
      button(words.previous, () => changePage(found.previous), { disabled: found.previous && !waiting ? null : "" }),
      element("span", { role: "status" }, line),
      button(words.next, () => changePage(found.next), { disabled: found.next && !waiting ? null : "" })),
  ];
}
