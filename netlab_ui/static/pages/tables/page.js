// A study's checked table. Controls and page cursors are stored in the address.
import { dataTable, lowerBoundText } from "../../data-table.js";
import { chooser, exactText, redraw } from "../../dom.js";
import { absent, nameText, numberFormat, quantityText, unitText } from "../../quantity.js";
import { button, element, input, readingPlace } from "../../frame/controls.js";
import { isRecordChange, recordNotice, recordNotices, recordReason, recordStatus } from "../../frame/record.js";
import { tip } from "../../frame/tips.js";
import { upLink } from "../../frame/tabs.js";
import { readingEnds, whileReading } from "../../frame/visit.js";
import { holds, planOf } from "../study/running.js";
import { text } from "./text.js";

const endpoint = "/screens/table";
const pageSize = 100;
const pollDelay = 650;
const filtersOf = value => value ? JSON.parse(value) : [];
const selectionOf = value => value ? JSON.parse(value) : {};
const serial = value => JSON.stringify(value);
const count = numberFormat();
const stateNote = ({ state, message }, fallback) => state && message
  ? tip(element("span", {}, state), message) : state ?? message ?? fallback;
// The typed text of a value keeps 20.0 apart from 20, which are one number here.
function sent({ key, op, value, typed, any, text }) {
  if (any) return { any: any.map(sent) };
  if (typed) return { key, op, typed };
  return op ? { key, op, value } : { key, text };
}

export const up = ({ record }) => ({ page: "results", state: { record } });

function request(state, target) {
  return {
    ...target, include_axes: true, limit: pageSize, selection: selectionOf(state.selection),
    table: state.table, snapshot: state.snapshot, cursor: state.cursor,
    filters: filtersOf(state.filters), sort: filtersOf(state.sort), group_by: filtersOf(state.group),
    pivot: state.pivot, value: state.value, load_ref: state.load ? JSON.parse(state.load) : undefined,
  };
}

/** What names the case of a row on its page, or null without a page. */
export function caseOf(row) {
  if (!row.case_ref) return null;
  const scale = row.scale;
  if (scale && (!absent(scale) || scale.reason === "no-feasible-scale" || scale.reason?.startsWith("scale-"))) {
    return row.healthy ? {} : { case: row.case_ref.case_index };
  }
  return row.lost?.reason === "placement-unavailable" ? null : { case: row.case_ref.case_index };
}

/** The address of a table request that an answer of a study has ready. */
export function tableAddress(record, query) {
  return {
    record, table: query.table, selection: serial(query.selection), snapshot: query.snapshot,
    filters: serial(query.filters.map(sent)), load: query.load_ref && serial(query.load_ref),
  };
}

/** The name of a saved table. That of a part of the runs says so, because the table itself does not. */
export const csvName = (name, { used, planned }) => used < planned ? name.replace(/(\.csv)?$/, `-${used}-of-${planned}-runs.csv`) : name;

export function mount(host, app) {
  let current, closeSortReset;
  const active = scope => current === scope && !scope.visit.signal.aborted;
  const change = values => app.move({ cursor: null, snapshot: null, ...values });
  const header = state => element("div", { class: "tables-heading" },
    upLink(app, up(state), text.back), element("h1", {}, text.title));
  const noChoice = () => element("p", { class: "note" }, tip(element("span", {}, text.none), text.noneHelp));

  async function followPlan(state, visit) {
    const { files } = await visit.request("/results", {});
    const plan = planOf(state.record, files);
    if (plan) app.move({ record: plan, revision: null, cursor: null, snapshot: null }, { replace: true });
    return Boolean(plan);
  }

  async function show(state, visit) {
    const scope = current = { state, visit, busy: true, linkLoads: state.table === "link_loads" };
    if (scope.linkLoads) host.removeAttribute("aria-busy");
    else host.setAttribute("aria-busy", "true");
    let polling = false;
    try {
      await visit(whileReading(visit, async () => {
        const showing = host.dataset.record === state.record && host.dataset.revision === state.revision
          && host.querySelector(".tables-content");
        if (state.record && scope.linkLoads && (!showing || host.dataset.table !== state.table)) {
          scope.waiting = element("p", { class: "note", role: "status" }, text.preparingLoads);
          redraw(host, header(state), scope.waiting);
        } else if (!state.record || !showing) {
          scope.waiting = state.record && element("p", { class: "note", role: "status" }, text.loading);
          redraw(host, header(state), scope.waiting || noChoice());
        }
        if (!state.record) return;
        const file = visit.record;
        let target;
        if (file?.kind === "plan") target = { plan: file.id, plan_revision: file.revision };
        if (file?.kind === "run") {
          if (await visit(followPlan(state, visit))) return;
          const { job } = await visit.request("/project");
          target = holds(job, state.record) ? { job: job.id } : { record: file.id, record_revision: file.revision };
        }
        if (!target) {
          const notice = await visit(recordStatus(visit));
          redraw(host, header(state), notice ? recordNotice(app, notice) : noChoice());
          return;
        }
        scope.body = request(state, target);
        polling = await visit(read(scope));
      }, (reason, error) => {
        if (current !== scope) return;
        host.removeAttribute("aria-busy");
        if (!polling && scope.waiting) readingEnds(scope.waiting, null);
        if (reason) {
          problem(scope, error);
          // What another choice has drawn does not come back under this one.
          for (const one of host.querySelectorAll("[data-old]")) one.remove();
        }
      }));
      if (polling) void poll(scope);
    } finally {
      if (active(scope)) scope.busy = false;
    }
  }

  /** An order that does not fit the table leaves the address, if the table answers without it. */
  async function unsorted({ body, visit }, error) {
    if (error.code !== "invalid" || !body.sort.length) throw error;
    await visit.request(endpoint, { ...body, sort: [], cursor: undefined });
    app.move({ sort: null, cursor: null, snapshot: null }, { replace: true });
    closeSortReset?.();
    const place = app.place, close = app.say(tip(element("span", {}, text.sortReset), text.sortResetHelp));
    function dismiss() {
      place.removeEventListener("abort", dismiss);
      close();
      closeSortReset = null;
    }
    place.addEventListener("abort", closeSortReset = dismiss, { once: true });
  }

  async function read(scope) {
    const { visit } = scope;
    let answer;
    try { answer = await visit.request(endpoint, scope.body); } catch (error) { await visit(unsorted(scope, error)); return; }
    if (scope.body.sort.length) closeSortReset?.();
    if (scope.body.job && !answer.progress.running && await visit(followPlan(scope.state, visit))) return;
    const reading = answer.progress.running && !scope.state.snapshot, some = answer.progress.ready > 0;
    // Which table opens by itself, and with it the columns, depends on the records. Link loads come with their rows.
    if (!reading || (scope.linkLoads ? some && answer.available > 0 : some || scope.state.table)) {
      scope.shown = null;
      const { state } = scope;
      const place = state.cursor && state.snapshot && answer.table === host.dataset.table &&
        state.record === host.dataset.record && state.revision === host.dataset.revision ? readingPlace(host) : null;
      draw(scope, answer, reading);
      place?.restore();
      scope.shown = { answer, body: scope.body };
      host.dataset.record = scope.state.record;
      host.dataset.revision = scope.state.revision;
      host.dataset.table = answer.table;
    }
    return reading;
  }

  async function poll(scope) {
    const { visit } = scope;
    try {
      await visit(whileReading(visit, async () => {
        do {
          await visit(new Promise(done => { setTimeout(done, pollDelay); }));
          if (!active(scope)) return;
        } while (await visit(read(scope)));
      }, (reason, error) => {
        if (current !== scope) return;
        if (scope.waiting) readingEnds(scope.waiting, null);
        if (reason) problem(scope, error);
      }));
    } catch (error) {
      // The first read goes through the frame directly. On a later read, reopen the address for its replacement check.
      if (active(scope) && isRecordChange(error)) app.open("tables", scope.state, { again: true });
    } finally { if (active(scope)) app.refresh(); }
  }

  function problem(scope, error, exporting = false) {
    const brokenFilter = !exporting && scope.state.filters && (error.code === "invalid" || !scope.body && error instanceof SyntaxError);
    const recover = () => {
      if (brokenFilter) change({ filters: null, ...scope.state.pivot ? { sort: null } : {} });
      else if (error.code === "conflict" && scope.state.snapshot) change({});
      else app.open("tables", scope.state, { again: true });
    };
    const tooLarge = error.code === "too_large" && scope.linkLoads;
    const directions = tooLarge && (scope.body?.group_by.length || scope.body?.pivot != null || scope.body?.sort.length);
    if (!exporting || error.code === "conflict" || !scope.shown || tooLarge) {
      const previous = host.querySelector(".tables-content");
      const notice = element("div", { class: "tables-problem", role: "alert" },
        element("p", {}, error.message),
        directions ? button(text.showDirections, () => change({ group: null, pivot: null, value: null, sort: null })) : "",
        button(text.reload, recover));
      host.querySelector(".tables-problem")?.remove();
      if (previous && host.dataset.record === scope.state.record && host.dataset.revision === scope.state.revision) previous.prepend(notice);
      else redraw(host, header(scope.state), notice);
    } else app.say(error.message);
  }

  async function save(visit) {
    const scope = current;
    if (!scope || !active(scope) || scope.busy || !scope.shown || scope.shown.answer.progress.running) return;
    const { answer, body } = scope.shown;
    const { signal } = visit;
    const query = { ...body, snapshot: answer.snapshot, cursor: undefined, format: "csv" };
    scope.busy = true;
    app.refresh();
    try {
      const { name, content } = await visit(app.download(endpoint, query, { signal }));
      const file = element("a", { href: URL.createObjectURL(content), download: csvName(name ?? "", answer.runs) });
      file.click();
      setTimeout(() => URL.revokeObjectURL(file.href), 60_000);
    } catch (error) {
      if (active(scope)) problem(scope, error, true);
    } finally {
      if (active(scope)) {
        scope.busy = false;
        app.refresh();
      }
    }
  }

  function draw(scope, answer, reading) {
    const { state } = scope;
    // While records are read another table can become the one that opens by itself. A choice about columns keeps this one.
    const arrange = values => change({ ...answer.progress.running ? { table: answer.table } : {}, ...values });
    const { available_columns: fields, rows, group_by: groups, sort, filters } = answer;
    const columns = answer.columns.map(column => column.display_label ? { ...column, label: column.display_label } : column);
    const grouped = groups.length > 0 || answer.pivot;
    const table = answer.tables.find(one => one.key === answer.table);
    const available = fields.filter(one => one.available !== false);
    const unavailable = fields.filter(one => one.available === false);
    const dimensions = available.filter(one => one.kind === "dimension" && one.groupable !== false);
    const metrics = fields.filter(one => one.kind === "metric" && (one.available !== false || one.key === answer.value));
    const reset = { group: null, pivot: null, value: null, sort: null, filters: null, load: null };
    const selection = answer.selection;
    const selected = ({ question, study, state }) => serial({ question, study, state: state ?? [] });
    // A selection without a study has the rows of every study of its question.
    const fits = answer.choices.filter(one => selected(one) === selected({ ...selection, study: Object.hasOwn(selection, "study") ? selection.study : one.study }));
    const question = chooser(text.question, "question", [...fits.length === 1 ? [] : [[selected(selection), selection.question ?? ""]],
      ...answer.choices.map(one => [selected(one), one.label])], selected(fits.length === 1 ? fits[0] : selection), value => change({ ...reset, table: null, selection: serial({ ...selection, ...JSON.parse(value) }) }));
    const tabs = element("nav", { class: "parts tables-tabs", "aria-label": text.title },
      ...answer.tables.filter(one => one.available || one.key === answer.table).map(one => element("a", {
        href: app.href("tables", { ...state, ...reset, table: one.key, snapshot: null, cursor: null,
          load: one.key === answer.table ? state.load : null }),
        "aria-current": one.key === answer.table ? "page" : null,
      }, one.label)));
    const group = element("details", { class: "tables-groups" },
      element("summary", { "data-focus": "groups" }, text.group(groups.length)),
      element("div", {}, ...dimensions.map(one => {
        const box = element("input", { type: "checkbox", "data-focus": `group:${one.key}`,
          checked: groups.includes(one.key) ? "" : null });
        box.addEventListener("change", () => {
          const next = box.checked ? [...groups, one.key] : groups.filter(key => key !== one.key);
          arrange({ group: serial(next), sort: null, ...(next.includes(answer.pivot) ? { pivot: null, value: null } : {}) });
        });
        return element("label", {}, box, one.label);
      })));
    const pivot = chooser(text.columns, "pivot", [["", text.noPivot],
      ...dimensions.filter(one => !groups.includes(one.key)).map(one => [one.key, one.label])],
      answer.pivot ?? "", pivot => arrange({ pivot, value: null, sort: null }));
    const measure = answer.pivot ? chooser(text.value, "value", metrics.map(one => [one.key, one.label]),
      answer.value, value => arrange({ value, sort: null })) : "";
    const setFilters = next => arrange({ filters: serial(next), sort: answer.pivot ? null : state.sort });
    const shownColumns = new Map(columns.map(column => [column.key, column]));
    const followsCells = ["cases", "demands", "runs"].includes(answer.table);
    const filterFields = followsCells ? available.flatMap(one => {
      const shown = shownColumns.get(one.key);
      return (shown || grouped) && !one.mixed_units ? [{ ...one, label: shown?.label ?? one.label }] : [];
    }) : available;
    const field = element("select", { "aria-label": text.filterColumn, "data-focus": "filter-column" },
      ...filterFields.map(one => element("option", { value: one.key }, one.label)),
      !followsCells && unavailable.length ? element("optgroup", { label: text.emptyColumns, disabled: "" },
        ...unavailable.map(one => element("option", { value: one.key }, one.label))) : "");
    const search = input({ "aria-label": text.filterValue, "data-focus": "filter-value", required: "" });
    const suggestions = element("select", { "aria-label": text.filterChoices, class: "tables-choices", hidden: "" });
    function offerValues(column) {
      const choices = column?.choices ?? [];
      suggestions.replaceChildren(element("option", { value: "" }, text.filterChoices), ...choices.map(({ value, typed, label, rows }) =>
        element("option", { value: `=${typed ?? serial(value)}` }, text.choice(label ?? nameText(value), count(rows)))));
      suggestions.hidden = !choices.length;
      search.placeholder = column?.kind === "metric" ? text.measureFilter : text.filterValue;
    }
    offerValues(filterFields[0]);
    field.addEventListener("change", () => offerValues(filterFields.find(one => one.key === field.value)));
    suggestions.addEventListener("change", () => {
      if (suggestions.value) search.value = suggestions.value;
    });
    const form = element("form", { class: "tables-filter", "aria-label": text.filters, hidden: filterFields.length ? null : "" }, field, search, suggestions,
      element("button", { type: "submit" }, text.apply));
    form.addEventListener("submit", event => {
      event.preventDefault();
      if (!search.value.trim() || !field.value) return;
      search.dataset.sent = search.value;
      setFilters([...filters.filter(one => one.key !== field.value).map(sent), { key: field.value, text: search.value.trim() }]);
    });
    const chips = filters.length ? element("ul", { class: "tables-chips", "aria-label": text.filters },
      ...filters.map((filter, index) => {
        const columnLabel = shownColumns.get(filter.key)?.label ?? filter.label;
        const label = columnLabel && /^(?:[<>!=])/.test(filter.text)
          ? `${columnLabel}${filter.text.replace(/^(<=|>=|!=|=|<|>)\s+/, "$1")}`
          : [columnLabel, filter.text].filter(Boolean).join(" ");
        return element("li", {}, button(`${label} ×`, () => setFilters(filters.filter((_, n) => n !== index).map(sent)),
          { "aria-label": text.remove(label) }));
      }), element("li", {}, button(text.clear, () => setFilters([]), { class: "quiet" }))) : "";
    const reasons = new Map();
    for (const reading of answer.missing ?? []) {
      const { state, message, row, cases } = reading;
      const key = JSON.stringify([state, message]);
      if (!reasons.has(key)) reasons.set(key, { reading, names: new Set() });
      reasons.get(key).names.add(cases ? text.missingCases(row, count(cases)) : row);
    }
    const missing = answer.missing_count ? element("details", { class: "tables-missing" },
      element("summary", { "data-focus": "missing" }, text.missing(count(answer.missing_count))),
      element("ul", {}, ...[...reasons.values()].map(({ reading, names }) => element("li", {}, [...names].join(", "), " · ",
        reading.state ? stateNote(reading) : recordReason(reading.message)))),
      answer.missing_omitted ? element("p", { class: "note" }, text.missingMore(count(answer.missing_omitted))) : "") : "";
    const page = cursor => app.move({ cursor, snapshot: answer.snapshot });
    const pagination = element("div", { class: "tables-paging", "aria-label": text.pages },
      button(text.previous, () => page(answer.previous), { "data-focus": "tables-previous", disabled: answer.previous && !answer.progress.running ? null : "" }),
      element("span", { role: "status" }, rows.length
        ? text.page(count(answer.offset + 1), count(answer.offset + rows.length), count(answer.total))
        : stateNote(answer.message ? answer : table, text.empty)),
      button(text.next, () => page(answer.next), { "data-focus": "tables-next", disabled: answer.next && !answer.progress.running ? null : "" }));
    const lead = columns.find(one => one.key === "case")?.key ?? columns.find(one => one.key === "row")?.key
      ?? columns.find(one => one.kind === "dimension")?.key;
    const footer = !grouped && rows.length ? answer.summary : undefined;
    const grid = dataTable({
      label: table.label, columns: columns.map(one => grouped && one.summary_label
        ? { ...one, note: [one.summary_state ?? one.summary_label, unitText(one.unit)].filter(Boolean).join(" · "),
          explanation: one.summary_state ? one.summary_label : null } : one),
      rows, sort: sort[0], onSort: one => arrange({ sort: serial([one]) }),
      footer,
      cell(row, column) {
        const value = row[column.key], metric = column.kind === "metric";
        const extra = { coverageNote: text.demandCoverage };
        if (metric && !absent(value)) {
          extra.title = value.bound === "at_least" ? lowerBoundText(value, { ...column, unit: null }) : exactText(value);
          if (column.unit == null && value.unit) extra.text = quantityText(value, column.display, true);
        } else if (metric && value?.state && value.message) {
          extra.control = stateNote(value);
          extra.title = "";
        }
        if (row === footer) return column.key === lead
          ? { text: text.all } : { ...extra, note: absent(value) ? undefined : column.summary_state
            ? tip(element("span", {}, column.summary_state), column.summary_label) : column.summary_label };
        if (column.key === "variant") extra.text = row.variant_label;
        else if (row.labels?.[column.key]) extra.text = row.labels[column.key];
        if (column.key === "failure_group" && row.failure_group_label) extra.text = row.failure_group_label;
        extra.text = row.cell_text?.[column.key] ?? extra.text;
        if (row.table_query && metric && !absent(value)) extra.href = app.href("tables", tableAddress(state.record, {
          ...row.table_query, filters: [...row.table_query.filters, ...(column.filters ?? [])],
        }));
        const shown = column.key === lead ? caseOf(row) : null;
        if (shown && answer.case_records[row.case_ref.record_revision]) {
          const ref = row.case_ref;
          const record = answer.case_records[ref.record_revision];
          const place = { record, revision: ref.record_revision, question: ref.question, study: ref.study_index };
          extra.href = !row.several_events
            ? app.href("case", { ...place, ...shown, run: ref.run_index, whole_demand: row.demand, failure_group: row.failure_group,
              above: app.href("tables", state) })
            : app.href("run", { ...place, run: ref.run_index, above: app.href("tables", state) });
        }
        return extra;
      },
    });
    scope.waiting = reading ? element("span", { role: "status" }, text.loading) : null;
    redraw(host, header(state), element("div", { class: "tables-content" }, tabs, recordNotices(app, answer.record_notices),
      element("div", { class: "tables-controls" }, answer.choices.length ? question : "", group, pivot, measure),
      form, chips, missing, element("div", { class: "tables-count note" },
        text.matched(count(answer.matched), count(answer.available)),
        answer.row_coverage && answer.row_coverage.used < answer.row_coverage.total ? element("div", {}, answer.row_coverage.label) : "",
        scope.waiting ?? ""),
      pagination, grid));
  }

  const actions = () => [{ id: "csv", label: text.csv, run: save,
    disabled: !current || !active(current) || current.busy || !current.shown || current.shown.answer.progress.running }];
  return { show, up, actions, numbers: [
    [".tables-tabs", ["selection"]],
    [".tables-controls > :not(:has([data-focus=question])), .tables-filter, .tables-chips, .tables-missing, .tables-count", ["table", "selection", "load"]],
    [".tables-paging, .screen-scroll", ["table", "selection", "load", "group", "pivot", "value"]],
    [".tables-chips, .tables-count, .tables-paging, .screen-scroll tbody, .screen-scroll tfoot", ["filters"]],
    // The order and the page change neither the totals nor how many rows match.
    [".tables-paging, .screen-scroll tbody", ["cursor"]], [".tables-paging button, .screen-scroll tbody", ["sort"]]] };
}
