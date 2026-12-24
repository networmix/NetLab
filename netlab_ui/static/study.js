// The study screen: a row per variant, the distribution of one metric over the draws, what moves draws past
// the limit, and which failures take part. Every number and sentence comes from the answer; the screen holds
// only the choice, and the choice lives in the link.
import { bottleneckBlock } from "./bottleneck.js";
import { capacityBlock } from "./capacity.js";
import { dataTable } from "./data-table.js";
import { lossesBlock } from "./losses.js";
import { distributionChart, limitText, typedLimit } from "./distribution.js";
import { chooser, element, issueDetails, redraw } from "./dom.js";
import { absent, distinctTexts, nameText, quantityText, unitText } from "./quantity.js";

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const weights = {
  occurrences: { share: "Share of draws", many: "draws", mean: "by draws", display: "number" },
  chance: { share: "Probability", many: "of the probability", mean: "by probability", display: "percent" },
};
// Beyond this many variants the breakdown keeps the baseline and the selected one.
const sideBySide = 5;
const firstRows = 8;
const membersListed = 50;
// The rows behind the numbers of a group of failures.
const queries = { past: "table_query", alone: "alone_query", with_others: "with_others_query", past_share: "exposed_query" };

export function mount(outlet, context) {
  const tables = element("a", { class: "action" }, "Tables");
  let everyParticipant;
  // The failed elements of the group that is unfolded, with the answer they belong to, and what the whole group is,
  // with the records it is read from.
  let members;
  let whole;
  // What the screen shows now.
  let drawn;

  async function update(state, signal) {
    const { variant, group, held, priority, ...choice } = state;
    const answer = await context.request("study", { selection: {}, ...choice }, signal);
    if (answer.open_case) {
      context.go("case", { snapshot: answer.snapshot, ref: answer.open_case }, { replace: true });
      return;
    }
    context.crumbs(answer.title);
    tables.href = context.link("tables", { snapshot: answer.snapshot, selection: answer.selection });
    const unfolded = answer.participants.rows?.find(row => row.key === group);
    const of = unfolded && JSON.stringify([answer.snapshot, unfolded.members_query]);
    if (members?.of !== of) {
      const page = unfolded && await context.request("study", listed(unfolded), signal).catch(error => {
        // The records of a growing answer changed meanwhile. The next update has the current ones.
        if (!answer.progress.running || error.code !== "conflict") throw error;
      });
      if (unfolded && !page) return;
      members = unfolded && { of, ...page.failure_members };
    }
    const { snapshot, ...query } = unfolded?.composition_query ?? {};
    const records = unfolded && JSON.stringify([rowsOf(answer).key, query]);
    if (whole?.records !== records) {
      whole?.reading.abort();
      whole = undefined;
    }
    drawn = { state, answer };
    const involved = draw(state, answer);
    if (involved && !signal.aborted && !answer.progress.running && (group != null || variant != null || choice.focus)) {
      const worst = unfolded ? unfolded.worst : worstOf(shownParticipants(state, answer.participants), answer.distribution.metric);
      if (worst) context.prepareCase(worst.case_query);
    }
    if (unfolded && !whole) compose(unfolded.composition_query, records);
  }

  const rowsOf = ({ variants, participants }) => variants.find(item => same(item.key, participants.focus.variant)).rows;

  // The whole group is read from the records, which can take a while, so the screen does not wait for it. The reading
  // outlives the updates of a growing answer until the records of the variant change.
  async function compose(query, records) {
    const current = whole = { records, reading: new AbortController() };
    const signal = AbortSignal.any([context.signal, current.reading.signal]);
    const added = await context.more("study", query, signal);
    if (signal.aborted) return;
    current.note = added?.failure_composition.note;
    // Without an answer the next update asks again.
    if (!added) current.records = undefined;
    draw(drawn.state, drawn.answer);
  }

  const listed = ({ members_query: query }, cursor) => ({ ...query, page: { ...query.page, limit: membersListed, cursor } });

  function draw(state, answer) {
    const { variants, distribution, participants } = answer;
    const base = variants.find(item => item.baseline);
    const selected = [state.variant, participants.focus?.variant].map(key => variants.find(item => same(item.key, key)))
      .find(item => item && item !== base) ?? variants.find(item => item !== base) ?? base;
    const tone = item => item === selected && item !== base ? "selected" : item === base || variants.length === 1 ? "baseline" : "other";
    const view = { state, answer, variants, base, selected, tone };
    const lower = answer.cost?.status === "ready" && answer.cost.metric === state.metric ? [composition(view)]
      : distribution?.series.length ? [curves(view), breakdown(view)] : [];
    redraw(outlet, choices(view), progress(view), summary(view), loads(view),
      lossesBlock(answer, state.priority, { onChoose: priority => context.change({ priority }, { replace: true }) }), claims(answer),
      bottleneckBlock(answer, state.held, { onChoose: held => context.change({ held }, { replace: true }),
        caseOf: ref => context.link("case", { snapshot: answer.snapshot, ref }) }),
      capacityBlock(answer, { onChoose: pair => context.change({ pair }, { replace: true }) }),
      lower.length ? element("div", { class: "study-pair" }, ...lower) : "",
      lower.length > 1 ? involved(view) : "",
      answer.plan ? element("details", { class: "study-details" }, element("summary", { "data-focus": "details" }, "Details"),
        element("p", {}, "Plan SHA-256 ", element("code", {}, answer.plan.sha256))) : "");
    return lower.length > 1 && participants.status !== "unavailable";
  }

  // What the author claimed of this study, with the verdict the answer gives. Claims with the same verdict for
  // the same reason are one line that unfolds.
  function claims(answer) {
    if (!answer.claims.length) return "";
    const lines = new Map();
    for (const item of answer.claims) {
      const key = JSON.stringify([item.conclusion, item.reason]);
      lines.set(key, [...lines.get(key) ?? [], item]);
    }
    const line = item => element("li", {}, element("strong", {}, item.name), ` ${item.text}`);
    return element("ul", { class: "study-claims", "aria-label": "Claims" }, ...[...lines].map(([key, items]) => items.length === 1
      ? line(items[0]) : element("li", {}, element("details", {}, element("summary", { "data-focus": `claims:${key}` },
        element("strong", {}, `${items.length} claims`), ` ${[items[0].conclusion, items[0].reason].filter(Boolean).join(" · ")}`),
      element("ul", {}, ...items.map(line))))));
  }

  // The question, the filters by an axis of a large study and nothing where there is nothing to choose.
  function choices({ state, answer }) {
    const controls = [];
    if (answer.choices.length > 1) {
      controls.push(chooser("Question", "question", answer.choices.map((item, index) => [index, item.label]),
        answer.choices.findIndex(item => ["question", "study", "state"].every(key => same(item[key], answer.selection[key]))),
        index => {
          const { label, ...selection } = answer.choices[index];
          context.change({ selection, metric: undefined, limits: undefined, limit: undefined, focus: undefined, variant: undefined });
        }));
    }
    const filtered = state.selection?.coordinates ?? {};
    for (const axis of answer.axes) {
      if (axis.values.length < 2 || answer.axes.length < 2) continue;
      controls.push(chooser(axis.label, `axis:${axis.key}`, ["All", ...axis.values.map(nameText)].map((text, index) => [index, text]),
        1 + axis.values.findIndex(value => filtered[axis.key]?.some(item => same(item, value))),
        index => {
          const { [axis.key]: previous, ...coordinates } = filtered;
          if (Number(index)) coordinates[axis.key] = [axis.values[index - 1]];
          context.change({ selection: { ...answer.selection, coordinates }, focus: undefined });
        }));
    }
    return controls.length ? element("div", { class: "screen-controls" }, ...controls) : "";
  }

  function progress({ answer, variants }) {
    const { ready, total, running } = answer.progress;
    const parts = [];
    if (ready < total) {
      parts.push(element("p", { role: "status" }, `${ready} of ${total} rows ready${running ? " so far" : ""}`));
    }
    for (const [key, one, many] of [["issues", "problem", "problems"], ["warnings", "warning", "warnings"]]) {
      const found = variants.filter(item => item[key].length);
      const count = found.reduce((sum, item) => sum + item[key].length, 0);
      if (!count) continue;
      parts.push(element("details", {}, element("summary", { "data-focus": key }, `${count} ${count === 1 ? one : many}`),
        ...found.map(item => element("div", {}, element("h3", {}, item.label), issueDetails(item[key])))));
    }
    return parts.length ? element("div", { class: "study-progress" }, ...parts) : "";
  }

  function summary(view) {
    const { state, answer, variants, base, selected, tone } = view;
    const shown = answer.distribution?.metric ?? state.metric ?? answer.metrics[0]?.key;
    const columns = [{ key: "variant", label: answer.axis_label ?? "Variant", kind: "dimension" }];
    function add(column, choice, current, value) {
      const control = element("button", { type: "button", "data-focus": `metric:${column.key}`, "aria-pressed": String(current) },
        element("span", {}, column.label), column.note ? element("small", {}, column.note) : "");
      control.addEventListener("click", () => context.change({ limit: undefined, ...choice, focus: undefined }));
      columns.push({ kind: "metric", ...column, control, value, current });
    }
    const kinds = [...new Set(variants.flatMap(item => item.within.map(entry => entry.weight_kind)))];
    for (const metric of answer.metrics) {
      // A mean over draws and one over probabilities do not mix. Without a distribution there is nothing to weigh.
      const apart = metric.distribution && kinds.length > 1 ? kinds : [undefined];
      for (const kind of apart) {
        add({ key: kind ? `${metric.key}:${kind}` : metric.key, label: metric.label,
          note: [metric.note, kind && (weights[kind]?.mean ?? kind), unitText(metric.unit)].filter(Boolean).join(", "),
          display: metric.display }, { metric: metric.distribution ?? metric.key }, shown === (metric.distribution ?? metric.key),
        item => (kind ? item.values_by_weight_kind[kind] : item.values)?.[metric.key] ?? {});
      }
      if (metric.key === "area" && !oneLoad(answer) && variants.some(item => item.healthy_load)) columns.push(offered({ answer, variants, base }));
    }
    for (const kind of kinds) {
      const note = kinds.length > 1 ? weights[kind]?.share ?? kind : answer.pooled;
      const within = item => item.within.find(entry => entry.weight_kind === kind);
      const reading = found => ({ value: found?.share, table_query: found?.table_query });
      answer.limits.forEach((limit, index) => add({ key: `limit:${index}:${kind}`, label: limit.label, note, display: "percent" },
        { metric: limit.metric, limit: index }, answer.distribution?.limit === index, item => reading(within(item)?.limits[index])));
      if (answer.limits.length > 1) {
        columns.push({ key: `joint:${kind}`, label: "Within every limit", note, kind: "metric", display: "percent",
          value: item => reading(within(item)?.joint) });
      }
    }
    const rows = variants.map(item => ({
      id: item.key, item, variant: item.label, current: item === selected && variants.length > 1,
      ...Object.fromEntries(columns.slice(1).map(column => [column.key, column.value(item).value])),
    }));
    return dataTable({ label: "Variants", columns, rows, className: "study-summary", cell(row, column) {
      const { item } = row;
      if (column.key === "variant") {
        const swatch = element("span", { class: "study-swatch", "data-tone": tone(item), "aria-hidden": "true" });
        const name = item === base && variants.length > 1 ? `${item.label} · baseline` : item.label;
        const note = item.rows.ready < item.rows.total ? `${item.rows.ready} of ${item.rows.total} rows` : undefined;
        if (item === base) return { control: element("span", {}, swatch, name), note };
        const control = element("button", { type: "button", class: "study-variant", "data-focus": `variant:${JSON.stringify(item.key)}`,
          "aria-pressed": String(item === selected) }, swatch, name);
        control.addEventListener("click", () => {
          // The same kind of failure when this variant has it; otherwise the answer picks its most frequent one.
          const { kinds, weight_kind } = answer.participants.focus ?? {};
          const has = answer.failure_kinds.some(found => same(found.variant, item.key) && same(found.kinds, kinds) && found.weight_kind === weight_kind);
          context.change({ variant: item.key, focus: { variant: item.key, ...has ? { kinds, weight_kind } : {} } });
        });
        return { control, note };
      }
      if (column.key === "offered") return column.cell(item);
      const { ratio, interval, pairs, seeds, comparison, table_query: query } = column.value(item);
      // A reader compares the effect and its interval with no effect, a ratio of one.
      const [, effect, ...ends] = ratio ? distinctTexts({ exact: "1/1", approx: 1 }, ratio, ...interval ? [interval.low, interval.high] : []) : [];
      // Why there is no comparison stands in its place; why it has no interval shows on hover.
      const compared = !ratio ? comparison?.message : [
        `×${effect}`,
        ends.length ? `[${ends.join("; ")}]` : "",
        pairs && pairs.used < pairs.total ? `${pairs.used} of ${pairs.total} pairs` : "",
      ].filter(Boolean).join(" ");
      const note = [seeds && seeds.used < seeds.total ? `${seeds.used} of ${seeds.total} seeds` : "", compared].filter(Boolean).join(" · ") || undefined;
      return { href: query && !absent(row[column.key]) ? context.link("tables", query) : undefined, note, title: ratio && comparison?.message, current: column.current };
    } });
  }

  const loadSpan = ({ low, high }, showUnit) => `${[...new Set(distinctTexts(low, high))].join(" to ")}${showUnit ? ` ${unitText(high.unit)}` : ""}`;
  // What a variant delivers with no failure is said only if some of its offer is lost.
  const lostHealthy = load => load?.delivered && !load.delivered_in_full;

  // Shares of different loads are different questions, so what a variant offers stands beside its reliability.
  function offered({ answer, variants, base }) {
    const units = new Set(variants.map(item => unitText(item.healthy_load?.offered?.low.unit)).filter(Boolean));
    const span = range => loadSpan(range, units.size > 1);
    const { status, pairs } = answer.load_comparison ?? {};
    // A pair that cannot be compared does not go unsaid because others differ.
    const missing = pairs?.unknown ? `offered loads unknown in ${pairs.unknown} of ${pairs.total} pair${pairs.total === 1 ? "" : "s"}` : "";
    const apart = { different: ["at different offered loads", missing].filter(Boolean).join("; "), unknown: "offered loads unknown" }[status];
    return { key: "offered", label: "Offered load", note: [apart, "no failure", ...units.size === 1 ? units : []].filter(Boolean).join(", "), kind: "metric",
      value: item => ({ value: item.healthy_load?.offered?.low }),
      cell({ healthy_load: load, load_comparison: compared }) {
        if (!load?.offered) return { title: load?.text };
        // Equal ranges can hide pairs that differ.
        const hidden = compared?.status === "different" && same(load.offered, base?.healthy_load?.offered) ? compared.text : "";
        return { text: span(load.offered), note: [lostHealthy(load) ? `delivered ${span(load.delivered)}` : "", hidden].filter(Boolean).join(" · ") };
      } };
  }

  // One load for all variants needs no column.
  const oneLoad = ({ load_comparison: compared, metrics, variants }) => compared?.status === "same_total" && metrics.some(metric => metric.key === "area") &&
    variants.every(item => item.healthy_load?.offered && same(item.healthy_load.offered, variants[0].healthy_load.offered));
  function loads({ answer, variants }) {
    if (!oneLoad(answer)) return "";
    return element("p", { class: "screen-note study-loads" }, [`Offered load with no failure: ${loadSpan(variants[0].healthy_load.offered, true)}`,
      ...variants.filter(item => lostHealthy(item.healthy_load)).map(item => `${item.label} delivered ${loadSpan(item.healthy_load.delivered, true)}`),
      answer.load_comparison.text].join(" · "));
  }

  function curves({ answer, variants, tone }) {
    const { distribution, limits } = answer;
    const limit = limits[distribution.limit];
    function setLimit(exact) {
      const next = limits.map(({ metric, op, exact, unit }) => ({ metric, op, exact, unit }));
      const at = limit ? distribution.limit : next.length;
      next.splice(at, limit ? 1 : 0, ...exact
        ? [{ metric: distribution.metric, op: distribution.curve === "above" ? "le" : "ge", exact, unit: distribution.unit }] : []);
      context.change({ limits: next, limit: exact ? at : undefined, focus: undefined }, { replace: true });
    }
    const kinds = [...new Set(distribution.series.map(item => item.weight_kind))];
    const seeds = new Set(distribution.series.filter(item => item.seed != null).map(item => JSON.stringify(item.seed)));
    const value = limit?.approx;
    const field = element("input", { type: "text", inputmode: "decimal", size: "7", autocomplete: "off", "data-focus": "limit-text",
      value: limit ? limitText(value, distribution.display) : "", placeholder: "none", "aria-describedby": "limit-error" });
    const error = element("span", { id: "limit-error", class: "screen-error" });
    field.addEventListener("change", () => {
      field.dataset.sent = field.value;
      const exact = typedLimit(field.value, distribution.display);
      error.textContent = field.value.trim() && !exact ? "Write a plain number" : "";
      if (!error.textContent) setLimit(field.value.trim() ? exact : null);
    });
    const unit = distribution.display === "percent" ? "%" : distribution.display === "ratio" ? "×" : unitText(distribution.unit);
    return element("section", { "aria-label": distribution.label },
      element("div", { class: "study-head" },
        element("h2", {}, [distribution.label, unitText(distribution.unit)].filter(Boolean).join(", ")),
        element("label", {}, "Limit ", field, ` ${unit}`), error),
      element("p", { class: "screen-note" }, [
        distribution.curve === "above" ? "Share above each value." : "Share at or above each value.",
        seeds.size > 1 ? `Thin lines are the ${seeds.size} seeds.` : "", "Drag to set the limit.",
      ].filter(Boolean).join(" ")),
      ...kinds.map(kind => {
        const drawn = distribution.series.filter(item => item.weight_kind === kind).map(item => ({
          ...item, thin: item.seed != null, tone: tone(variants.find(variant => same(variant.key, item.variant))),
        })).filter(item => !item.thin || item.tone !== "other" && seeds.size > 1);
        const missing = drawn.filter(item => !item.thin && item.tone !== "other" && item.unmeasured_share?.approx);
        return element("div", {},
          kinds.length > 1 ? element("h3", {}, weights[kind]?.share ?? kind) : "",
          distributionChart({ distribution, series: drawn, limit: value, onLimit: setLimit }),
          ...missing.map(item => element("p", { class: "screen-note" },
            `${nameText(variants.find(variant => same(variant.key, item.variant)).label)}: no reading in ${quantityText(item.unmeasured_share, "percent")}`)));
      }));
  }

  const beside = ({ variants, base, selected }) => variants.length <= sideBySide ? variants : [...new Set([base, selected])].filter(Boolean);

  function breakdown(view) {
    const { answer, tone } = view;
    const { distribution, failure_kinds, participants } = answer;
    const shown = beside(view);
    // Draws and probabilities do not add up, so each has its own table.
    const units = [...new Set(distribution.series.map(item => item.weight_kind))];
    const tables = units.map(unit => {
      const found = failure_kinds.filter(row => row.weight_kind === unit);
      const total = item => distribution.series.find(series => series.seed == null && series.weight_kind === unit && same(series.variant, item.key))?.past;
      const kinds = [];
      for (const { kinds: key, label } of found) if (!kinds.some(item => same(item.key, key))) kinds.push({ key, label });
      const cells = kinds.map(kind => shown.map(item => found.find(row => same(row.variant, item.key) && same(row.kinds, kind.key))));
      const longest = Math.max(...cells.flat().map(row => row?.share.approx ?? 0), 0) || 1;
      const columns = [{ key: "kind", label: "Failure", kind: "dimension" },
        ...shown.map((item, index) => ({ key: `v${index}`, label: item.label, kind: "metric", display: "percent" }))];
      // A kind that is not listed has none of the draws, unless the causes of some are not recorded.
      const complete = item => !absent(total(item)?.share) && !found.some(row => same(row.variant, item.key) && !row.kinds);
      const zero = { exact: "0/1", approx: 0, unit: null };
      const rows = kinds.map((kind, position) => ({ id: position, kind: kind.label, key: kind.key,
        ...Object.fromEntries(shown.map((item, index) => [`v${index}`, cells[position][index]?.share ??
          (complete(item) ? zero : undefined)])) }));
      const table = dataTable({ label: distribution.past.label, columns, rows, className: "study-kinds",
        footer: { id: "all", kind: "All", ...Object.fromEntries(shown.map((item, index) => [`v${index}`, total(item)?.share])) },
        cell(row, column, index) {
          if (!index) return { title: rule(row.key) };
          const item = shown[index - 1];
          if (row.id === "all") {
            const query = total(item)?.table_query;
            return { href: query && context.link("tables", query) };
          }
          const cell = cells[row.id][index - 1];
          const current = participants.focus?.weight_kind === unit && same(participants.focus.variant, item.key) && same(participants.focus.kinds, row.key);
          if (!cell) return { current };
          const control = element("button", { type: "button", class: "study-cell", "aria-pressed": String(current),
            "aria-label": `${row.kind}, ${item.label}: ${quantityText(cell.share, "percent")}`, "data-focus": `kind:${unit}:${row.id}:${JSON.stringify(item.key)}` }, quantityText(cell.share, "percent"));
          control.addEventListener("click", () => context.change({ focus: { variant: item.key, weight_kind: unit, kinds: row.key },
            ...tone(item) === "baseline" ? {} : { variant: item.key } }));
          return { control, bar: cell.share.approx / longest, tone: tone(item), current };
        } });
      return element("div", {}, units.length > 1 ? element("h3", {}, weights[unit]?.share ?? unit) : "",
        rows.length ? table : element("p", {}, shown.some(item => !absent(total(item)?.share))
          ? "No measured draws match." : "The readings for this breakdown are unavailable."));
    });
    return element("section", { "aria-label": "Failure kinds" }, element("h2", {}, distribution.past.label),
      // Without a limit the breakdown is about lost traffic, which only these two curves show.
      distribution.limit != null || ["delivery", "loss"].includes(distribution.metric) ? ""
        : element("p", { class: "study-apart" }, "This is not a part of the curve, which has no limit. Set a limit to see the failures past it."),
      element("p", { class: "screen-note" }, "By the kinds of failure. Choose a number to see its failures."), ...tables);
  }

  // The rules of failure behind a kind, as they are addressed in the model.
  const rule = kinds => kinds?.join(" + ");

  function shownParticipants(state, participants) {
    const all = same(everyParticipant, participants.focus) || participants.rows.findIndex(row => row.key === state.group) >= firstRows;
    return all ? participants.rows : participants.rows.slice(0, firstRows);
  }

  function involved({ state, answer }) {
    const { participants } = answer;
    if (participants.status === "unavailable") {
      return participants.reason ? element("p", { class: "screen-note" }, `Failures involved: ${participants.message ?? participants.reason}`) : "";
    }
    const { display, many } = weights[participants.weight_kind];
    // Probabilities are shares of the whole weight of the selected records, draws are counted.
    const weighed = item => display === "percent" ? { ...item, ...item.shares, weight: item.share } : item;
    const shown = shownParticipants(state, participants);
    const rows = shown.map(weighed).flatMap(row => [{ ...row, id: row.key, worst_value: row.worst?.value },
      ...(row.key === state.group ? [{ id: "inside", inside: elements(state, answer, row) }] : [])]);
    const columns = [
      { key: "label", label: "Failed", kind: "dimension" },
      { key: "past", label: answer.distribution.limit != null ? "Past the limit" : "With loss", kind: "metric", display },
      { key: "alone", label: "Alone", kind: "metric", display },
      { key: "with_others", label: "With others", kind: "metric", display },
      { key: "past_share", label: "Of all its failures", kind: "metric", display: "percent" },
      { key: "worst_value", label: "Worst", kind: "metric", display: answer.distribution.display },
      { key: "case", label: "Case", kind: "dimension" },
    ];
    const more = element("button", { class: "action", type: "button", "data-focus": "participants" }, `Show all ${participants.rows.length}`);
    more.addEventListener("click", () => {
      everyParticipant = participants.focus;
      draw(state, answer);
    });
    return element("section", { class: "study-involved", "aria-label": "Failures involved" },
      element("h2", { title: rule(participants.focus.kinds) }, `Failures involved · ${participants.label}`),
      participants.weight.approx ? element("p", {}, element("a", { href: context.link("tables", participants.table_query) },
        `${quantityText(weighed(participants).weight, display)} ${many}`)) : "",
      rows.length ? dataTable({ label: "Failures involved", columns, rows, cell(row, column) {
        if (column.key === "label") {
          const open = row.key === state.group;
          const control = element("button", { type: "button", class: "study-group", "aria-expanded": String(open), "data-focus": `group:${row.key}`, title: row.address }, row.label);
          control.addEventListener("click", () => context.change({ group: open ? undefined : row.key }, { replace: true }));
          return { control, note: row.note ?? undefined };
        }
        const query = row[queries[column.key]];
        if (query === null) return { note: row[column.key].message };
        if (query) {
          return { href: context.link("tables", query), note: column.key === "past_share" ? `of ${quantityText(row.exposed, display)}` : undefined };
        }
        if (column.key !== "case" || !row.worst) return {};
        return { control: element("a", { href: context.link("case", row.worst.case_query) }, row.worst.label) };
      } }) : element("p", {}, "No failure takes part."),
      participants.rows.length > shown.length ? more : "");
  }

  // What a group is in the model, and those of its elements that failed, a page at a time.
  function elements(state, answer, row) {
    const more = element("button", { class: "action", type: "button", "data-focus": "members" }, `${members.total - members.rows.length} more`);
    more.addEventListener("click", async () => {
      more.disabled = true;
      const { of, rows } = members;
      const added = await context.more("study", listed(row, members.next));
      if (!added || members?.of !== of) return;
      members = { of, ...added.failure_members, rows: [...rows, ...added.failure_members.rows] };
      draw(state, answer);
    });
    const { ready, total } = rowsOf(answer);
    const size = whole && "note" in whole ? whole.note : answer.progress.running && ready < total
      ? `The whole group waits for the records: ${ready} of ${total} rows ready` : "Reading the whole group…";
    return [size ? element("p", {}, size) : "", element("ul", { "aria-label": `Failed elements of ${row.label}` }, ...members.rows.map(item =>
      element("li", { title: item.address }, [item.label, absent(item.length) ? "" : quantityText(item.length, "number", true)].filter(Boolean).join(" · ")))),
    members.next ? more : ""];
  }

  function composition(view) {
    const { answer, tone } = view;
    const { runs, metric } = answer.cost;
    const shown = beside(view);
    const { label, display, unit } = answer.metrics.find(item => item.key === metric);
    const chosen = shown.map(item => runs.find(run => same(run.variant, item.key)));
    const parts = [];
    for (const run of chosen) for (const part of run?.parts ?? []) if (!parts.some(item => item.key === part.key)) parts.push(part);
    const value = (index, key) => chosen[index]?.parts?.find(part => part.key === key)?.value;
    const longest = Math.max(...parts.flatMap(part => shown.map((_, index) => value(index, part.key)?.approx ?? 0)), 0) || 1;
    const columns = [{ key: "part", label: "Part", kind: "dimension" },
      ...shown.map((item, index) => ({ key: `v${index}`, label: item.label, kind: "metric", display,
        note: chosen[index]?.seed == null ? undefined : `seed ${nameText(chosen[index].seed)}` }))];
    const rows = parts.map(part => ({ id: part.key, part: part.label,
      ...Object.fromEntries(shown.map((_, index) => [`v${index}`, value(index, part.key)])) }));
    return element("section", { class: "study-cost", "aria-label": "Composition" },
      element("h2", {}, unit ? `${label}, ${unitText(unit)}` : label),
      element("p", { class: "screen-note" }, "The parts of the run whose total is the median."),
      dataTable({ label: "Composition", columns, rows, className: "study-kinds",
        footer: { id: "all", part: "All", ...Object.fromEntries(shown.map((_, index) => [`v${index}`, chosen[index]?.total])) },
        cell(row, column, index) {
          if (!index) return {};
          if (row.id === "all") {
            const query = chosen[index - 1]?.table_query;
            return { href: query && context.link("tables", query) };
          }
          const part = value(index - 1, row.id);
          return part ? { bar: part.approx / longest, tone: tone(shown[index - 1]) } : {};
        } }),
      ...chosen.flatMap((run, index) => run?.bounds ? [element("p", { class: "screen-note" },
        `${shown[index].label}: the median lies between two runs, `,
        ...run.bounds.flatMap((bound, position) => [position ? " and " : "",
          element("a", { href: context.link("tables", bound.table_query) }, `seed ${nameText(bound.seed)}`)]))] : []));
  }

  return { update, actions: [tables] };
}

function worstOf(rows, metric) {
  const worse = metric === "delivery" || metric === "scale" ? -1n : 1n;
  let worst, numerator, denominator;
  for (const { worst: entry } of rows) {
    if (!entry) continue;
    const [n, d] = entry.value.exact.split("/").map(BigInt);
    if (!worst || worse * (n * denominator - numerator * d) > 0n) {
      worst = entry;
      numerator = n;
      denominator = d;
    }
  }
  return worst;
}
