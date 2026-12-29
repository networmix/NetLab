// Cases and Demands use the checked table order for the screen, links and CSV.
import { coverageLines, dataTable, lowerBoundText } from "../../data-table.js";
import { button, element, input } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { readTupleKey, tupleKey } from "../../identity.js";
import { absent, momentText, percent, readableReadingFormatter, runClock, tooltipQuantityText, unitText } from "../../quantity.js";
import { amountTip, studyClock } from "./amounts.js";
import { number, over, stateTip, together, variantHeading } from "./names.js";
import { axisSelection } from "./selection.js";
import { text } from "./text.js";

const pageSize = 50;
const names = { cases: "case_summary", demands: "demand_summary" };
export const isRowsTab = name => Object.hasOwn(names, name);

/** The list that a demand was opened from: its order and its page. */
export function listOf(state) {
  const [sort = null, order = null, cursor = null, snapshot = null] = readTupleKey(state.list) ?? [];
  return { ...state, demand: null, demand_variant: null, list: null, sort, order, cursor, snapshot };
}

export function designOf(variants, key, readKey, same) {
  const wanted = key && readKey(key);
  return variants.find(one => wanted && same(one.variant, wanted)) ?? variants.find(one => one.baseline) ?? variants[0];
}

export function rowsQuery(state, answer, chosen) {
  const panel = state.tab, direct = panel === "demands" && state.demand;
  const variant = direct && state.demand_variant ? state.demand_variant : chosen?.variant_key;
  const selection = {
    question: answer.question, study: answer.study ?? null, ...axisSelection(state),
    ...variant ? { variant_keys: [variant] } : {},
    ...state.seed ? { seed_keys: [state.seed] } : {},
  };
  const filter = (key, op, value) => ({ key, op, value });
  const find = state.find?.trim();
  const filters = direct ? [filter("demand", "eq", state.demand)]
    : !find ? [] : panel === "cases"
      ? [{ any: ["name", "kind", "failure_label"].map(key => filter(key, "contains", find)) }]
      : [{ any: ["demand", "from", "to"].map(key => filter(key, "contains", find)) }];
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
    ? ["name", ...narrow ? [] : ["kind"], ...variant, ...timed ? ["row", ...has("seed") ? ["seed"] : []] : [], ...has("occurrences") ? ["occurrences"] : [],
      ...has("chance") ? ["chance"] : [], ...timed ? ["lost", ...has("time_status") ? ["time_status", "time_coverage"] : []] : has("path_share") ? ["path_share"] : [], "loss_share",
      ...found.has_excused ? [timed ? "excused_volume" : "excused"] : []]
    : found.table === names.demands ? ["demand", ...variant, "offered", "loss_probability", "most", "loss"]
      : ["case", "offered", "delivered", "loss"];
  const incomplete = found.table === names.demands && found.rows.some(row => row.most?.bound === "at_least");
  const active = sort ?? (incomplete ? "most" : found.sort[0]?.key);
  const index = keys.indexOf(active);
  if (narrow && index > 1) keys.splice(1, 0, ...keys.splice(index, 1));
  return keys.flatMap(key => all.filter(column => column.key === key));
}

/** The query and its snapshot are also the address of the neighbouring cases. */
export function rowsPanel(found, state, { timed, narrow, find, open, move, save, href, table }) {
  const words = text.studyRows;
  const direct = Boolean(state.demand), cases = state.tab === "cases";
  const search = input({ type: "search", value: state.find ?? "", "aria-label": cases ? words.findCase : words.findDemand,
    placeholder: cases ? words.findCase : words.findDemand, "data-action": "study-find" });
  search.addEventListener("input", () => find(search.value));
  const waiting = !found || found.progress?.running;
  const disabled = waiting || !save;
  const sourceRows = () => element("a", {
    href: disabled ? null : table, role: "link",
    "aria-disabled": disabled || !table ? "true" : null,
  }, text.tables);
  const toolbar = element("div", { class: "study-toolbar" }, direct ? element("a", {
    href: href(listOf(state)),
  }, words.allDemands) : search,
  button(words.csv, save, { disabled: disabled ? "" : null }),
  cases ? sourceRows() : "");
  const reading = () => element("p", { class: "note", role: "status" }, text.readingTab);
  if (!found) return [toolbar, reading()];
  const columns = shownColumns(found, { timed, narrow, allVariants: state.variant === "all", sort: state.sort });
  const changePage = cursor => move({ cursor, snapshot: found.snapshot });
  const line = found.rows.length ? words.page(found.offset + 1, found.offset + found.rows.length, found.total) : null;
  const coverage = found.row_coverage;
  const incompleteCoverage = coverage && coverage.used < coverage.total;
  const duration = horizon => horizon ? runClock(horizon).duration(horizon) : null;
  const period = duration(found.loss_horizon);

  const labels = cases ? words.caseColumns : direct ? {} : {
    ...words.demandColumns,
    offered: found.rows.some(row => row.runs?.used > 1) ? words.offeredAverage : null,
  };
  const losses = new Map();
  if (timed && cases) {
    const format = readableReadingFormatter(found.rows.map(row => row.lost));
    const labels = format(found.rows.map(row => ({ value: row.lost, bound: row.loss_bound })));
    found.rows.forEach((row, i) => losses.set(row, labels[i]));
  }
  function cell(row, column) {
    const key = column.key, value = row[key];
    if (cases && key === "name") {
      const useKind = narrow && row.failure_address;
      const name = row.name === row.kind ? row.failure_label ?? row.name : row.name;
      const kind = row.failure_label ?? row.kind;
      return {
        href: open(row.case_ref, row), text: useKind ? kind : name,
        control: useKind ? tip(element("a", { href: open(row.case_ref, row) }, kind), row.failure_address, { tapFirst: true }) : null,
        note: name !== kind && narrow ? (useKind ? name : kind) : null,
        title: row.affected?.join(", "),
      };
    }
    if (cases && key === "kind" && row.failure_label) return { control: tip(element("span", {}, row.failure_label), row.failure_address) };
    if (direct && key === "case") {
      const kind = row.failure_label ?? row.kind;
      const href = open(row.case_ref, row), affected = row.affected?.join(", ");
      const about = affected && kind ? tip(element("span", {}, kind), row.failure_address) : null;
      return {
        href, text: affected || kind || String(row.case),
        note: about && row.point ? element("span", {}, about, ` · ${row.point}`) : about ?? row.point,
        control: !affected && row.failure_address
          ? tip(element("a", { href }, kind), row.failure_address, { tapFirst: true }) : null,
      };
    }
    if (key === "demand") return {
      href: href({ ...state, demand: row.demand, demand_variant: row.variant_key, cursor: null, snapshot: found.snapshot, sort: null, order: null,
        list: tupleKey([state.sort ?? null, state.order ?? null, state.cursor ?? null, found.snapshot]) }),
      text: row.from && row.to ? `${row.from} → ${row.to}${row.label ? ` (${row.label})` : ""}` : row.demand,
      title: row.demand,
    };
    if (key === "variant") return { control: element("span", { class: "row-variant" }, variantHeading(found.axis, { label: row.variant_label })) };
    // The seed has a column of its own here, so seeds alone need no name beside the run.
    if (key === "row") return { note: found.point_label === "points" ? row.point : null };
    if (key === "time_status" && row.time_status_detail) return { control: stateTip(row.time_status_detail) };
    const evidence = value?.recording;
    const recording = evidence?.omissions?.length ? tip(element("span", {}, evidence.label), null, {
      lines: evidence.omissions.map(({ state, count, message }) => [`${count} ${state.toLowerCase()}`, message]), scroll: true,
    }) : undefined;
    if (absent(value)) return value?.state ? { control: stateTip(value), title: "", recording } : {};
    if (key === "occurrences" && !absent(row.total_occurrences)) {
      const scope = timed ? words.thisRun
        : [state.seed && text.seedName(row.seed), together({ used: row.runs, planned: row.runs_planned }, found.point_label)].filter(Boolean).join(" · ");
      const label = words.occurrences(number(value.approx, 12), number(row.total_occurrences.approx, 12), scope);
      const cause = row.failure_kinds?.length === 1 ? row.failure_label ?? row.kind : null;
      const lines = cause ? [[cause, tooltipQuantityText(value)]] : [];
      return { control: tip(element("span", {}, label), null, { lines }) };
    }
    if (key === "lost" && losses.has(row)) return {
      recording, control: amountTip(value, row.loss_bound === "at_least" ? text.timed.atLeast(losses.get(row)) : losses.get(row)),
    };
    if (key === "time_coverage" && row.time_stop?.start) {
      const { start, end, horizon } = row.time_stop;
      const values = [start, end, horizon];
      const clock = studyClock([horizon], values);
      return { control: tip(element("span", {}, values.map(clock).join(" / ")), values.map(momentText).join(" / ")) };
    }
    const units = !column.unit && value.unit ? ` ${unitText(value.unit)}` : "";
    const amount = key === "excused_volume" && value.bound === "at_least" ? lowerBoundText(value, column) : number(value.approx) + units;
    if (key === "excused" && row.excused_case_ref) {
      const ref = row.excused_case_ref;
      const record = ref.record_revision !== row.case_ref?.record_revision
        ? found.case_records?.[ref.record_revision] : null;
      return {
        text: amount, href: open(ref), title: [tooltipQuantityText(value), record].filter(Boolean).join(" · "),
        note: element("span", { class: narrow ? null : "beside" }, [text.timed.caseRecord(ref.case_index), row.excused_point].filter(Boolean).join(" · ")),
      };
    }
    if (key === "most" && row.most_case_ref && row.most_case) {
      const { affected, kind, failure_label, seed, offered } = row.most_case;
      const href = value.approx > 0 ? open(row.most_case_ref, row) : null;
      const name = affected.length ? affected.join(", ") : failure_label ?? kind;
      const lines = [
        [words.case, `${row.most_case_ref.case_index} · ${name}`],
        ...seed == null ? [] : [[text.seed, String(seed)]],
        [words.offered, tooltipQuantityText(offered)],
        ...coverageLines(value, words.caseCoverage),
      ];
      const partial = value.bound === "at_least";
      const shown = partial ? lowerBoundText(value, column) : amount;
      const said = partial ? lowerBoundText(value, { ...column, unit: null }) : tooltipQuantityText(value);
      return { note: row.point, control: tip(element(href ? "a" : "span", { href }, shown), said, { lines, tapFirst: true }) };
    }
    return {
      recording,
      coverageNote: words.caseCoverage,
      // The largest loss is of one run of the variant.
      note: !cases || key !== "loss_share" ? null : !timed ? row.point : period ? null : duration(row.loss_horizon),
      text: column.kind === "metric" ? column.display === "percent" ? percent(value) : amount : undefined,
      title: key === "path_share" && !absent(row.path) ? `${tooltipQuantityText(value)} · ${tooltipQuantityText(row.path)}` : value.exact ? tooltipQuantityText(value) : undefined,
      bar: !narrow && (cases ? key === "loss_share" : key === "loss") ? row.loss_bar : undefined,
      href: key === "most" && row.most_case_ref && value.approx > 0 ? open(row.most_case_ref, row) : null,
    };
  }
  return [
    toolbar,
    over(found.runs),
    incompleteCoverage ? element("p", { class: "note" }, coverage.label) : "",
    direct ? element("h2", {}, state.demand) : "",
    direct && table ? element("p", {}, sourceRows()) : "",
    waiting ? reading() : "",
    found.rows.length ? dataTable({
      label: text.tabs[state.tab], columns: columns.map(col => {
        const share = timed && cases && col.key === "loss_share";
        const full = share ? words.period(period)
          : timed && cases && col.key === "lost" ? words.lossVolume : labels[col.key] ?? col.label;
        const short = narrow ? (share ? words.periodShort(period) : words.narrowColumns[col.key]) : null;
        return { ...col, label: short ?? full, headingTip: short && short !== full ? full : null,
          unit: timed && cases && col.key === "lost" ? null : col.unit, numeric: col.kind === "metric" || col.numeric };
      }),
      rows: found.rows, sort: found.sort[0], cell, className: "study-rows",
      onSort: ({ key, order }) => move({ sort: key, order, cursor: null, snapshot: null }),
    }) : found.state ? element("p", { class: "note", role: "status" }, stateTip(found)) : "",
    !line && incompleteCoverage ? "" : element("div", { class: "study-toolbar", "aria-label": words.pages },
      button(words.previous, () => changePage(found.previous), { disabled: found.previous && !waiting ? null : "" }),
      element("span", { role: "status" }, line ?? tip(element("span", {}, words.noRows), words.noRowsTip)),
      button(words.next, () => changePage(found.next), { disabled: found.next && !waiting ? null : "" })),
  ];
}
