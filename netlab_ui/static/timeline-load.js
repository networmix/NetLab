import { element, issueDetails, svgElement } from "./dom.js";
import { linkName } from "./topology-objects.js";

export const words = value => String(value).replaceAll("_", " ");

// Quantities carry exact "numerator/denominator" text. Every choice of an interval compares that text;
// approx only places marks on a plot.
const fraction = ({ exact }) => exact.split("/").map(BigInt);

export function order(a, b) {
  const [n, d] = fraction(a);
  const [m, e] = fraction(b);
  const difference = n * e - m * d;
  return difference < 0n ? -1 : difference > 0n ? 1 : 0;
}

export const holds = ([from, to], at) => order(from, at) <= 0 && order(at, to) < 0;

function quantity(numerator, denominator, unit) {
  let [a, b] = [numerator, denominator];
  while (b) [a, b] = [b, a % b];
  return { exact: `${numerator / a}/${denominator / a}`, unit,
    approx: Number(numerator * 10n ** 17n / denominator) / 1e17 };
}

// Reads "1.1" and "11/10" without rounding; anything else is null.
export function parseInstant(text, unit) {
  const [, whole, digits = "", over] = /^\s*(\d+)(?:\.(\d+)|\/(\d+))?\s*$/.exec(text) ?? [];
  if (whole === undefined || over !== undefined && !BigInt(over)) return null;
  return over === undefined ? quantity(BigInt(whole + digits), 10n ** BigInt(digits.length), unit)
    : quantity(BigInt(whole), BigInt(over), unit);
}

// A decimal when it is exact within 20 places, otherwise the fraction.
export function amountText(value, showUnit = true) {
  const [numerator, denominator] = fraction(value);
  let rest = numerator % denominator;
  let digits = "";
  while (rest && digits.length < 20) {
    rest *= 10n;
    digits += rest / denominator;
    rest %= denominator;
  }
  const amount = rest ? value.exact : `${numerator / denominator}${digits && `.${digits}`}`;
  return showUnit && value.unit ? `${amount} ${value.unit}` : amount;
}

export const periodText = ([from, to]) => `[${amountText(from, false)}, ${amountText(to, false)}) ${to.unit}`;

// Slider positions on a round step, with the horizon itself as the last one.
export function momentGrid(horizon) {
  if (!(horizon.approx > 0) || !Number.isFinite(horizon.approx)) return null;
  const least = horizon.approx / 300;
  const power = Math.floor(Math.log10(least));
  const digit = [1, 2, 5, 10].find(item => item * 10 ** power >= least * (1 - 1e-9)) ?? 10;
  const scale = 10n ** BigInt(Math.abs(power));
  const [n, d] = power < 0 ? [BigInt(digit), scale] : [BigInt(digit) * scale, 1n];
  const step = Number(n) / Number(d);
  const count = Math.ceil(horizon.approx / step - 1e-9);
  return {
    count, step,
    at: index => index >= count ? horizon : quantity(BigInt(Math.max(0, index)) * n, d, horizon.unit),
    index: instant => order(instant, horizon) === 0 ? count : Math.min(count, Math.round(instant.approx / step)),
  };
}

// Pressing or dragging on a plot moves the moment; event marks keep their own click.
export function followPointer(node, plot, move, signal) {
  node.addEventListener("pointerdown", event => {
    if (event.button || event.target.closest("[data-mark]") || !event.target.closest(plot)) return;
    event.preventDefault();
    node.setPointerCapture(event.pointerId);
    move(event);
  }, { signal });
  node.addEventListener("pointermove", event => { if (node.hasPointerCapture(event.pointerId)) move(event); }, { signal });
}

export function outsideText(view, at) {
  const [, end] = view.covered;
  if (order(view.covered[0], end) === 0) {
    return `No reading. The run covered no time: ${periodText(view.covered)}. It stopped with status ${words(view.status)}.`;
  }
  if (order(end, view.horizon) === 0) {
    return `No reading at ${amountText(at)}. The run covers ${periodText(view.covered)}; the horizon itself is excluded.`;
  }
  return `No reading at ${amountText(at)}. Coverage ends at ${amountText(end)}, the instant that was not completed. ` +
    `The run stopped with status ${words(view.status)}.`;
}

// The share is the recorded load over the capacity in force. Rounding is only for display and is marked.
function shareText({ status, value, reason }) {
  if (status !== "observed") return reason === "zero_capacity" ? "None: capacity is 0" : words(reason ?? status);
  const [n, d] = fraction(value);
  const tenths = (2000n * n + d) / (2n * d);
  const text = `${tenths / 10n}${tenths % 10n ? `.${tenths % 10n}` : ""}`;
  if (tenths * d === 1000n * n) return `${text}%`;
  if (!tenths) return "<0.1%";
  return tenths === 1000n && n < d ? ">99.9%" : `≈${tenths / 10n}.${tenths % 10n}%`;
}

export const readingList = entries => element("dl", { class: "timeline-reading" }, ...entries.map(([name, value]) =>
  element("div", {}, element("dt", {}, name), element("dd", { class: "value" }, value))));

const paragraph = (...text) => element("p", {}, ...text);
const notice = (...children) => element("div", { class: "timeline-notice" }, ...children);
const same = (a, b) => a.every((part, index) => part === b[index]);
const reverse = ([link, from, to]) => [link, to, from];
const sameLink = (a, b) => same(a, b) || same(reverse(a), b);
const directionName = ([, from, to]) => `${from} → ${to}`;
const lineName = line => `${linkName(line[0])} · ${directionName(line)}`;
const scopeName = ({ kind, address }) => `${kind} ${address}`;
const observed = side => side.series?.status === "observed";
const lossText = ({ value, causes }) => `${amountText(value)} · ${causes.map(words).join(", ")}`;

const left = 56;
const right = 14;
const top = 16;
const zero = 114;
const floor = 123;

function shortAmount(value) {
  const text = amountText(value, false);
  return text.length <= 7 ? text : `≈${Number(value.approx.toPrecision(3))}`;
}

// One direction as two step curves. Both directions share the time axis and the rate scale.
function drawPlot(host, width, { view, rows, loops, losses, scale, ticks, events }) {
  const end = width - right;
  const x = at => left + at.approx / view.horizon.approx * (end - left);
  const y = rate => zero - rate.approx / (scale.max || 1) * (zero - top - 6);
  const height = floor + (events ? 42 : 20);
  const plot = svgElement("svg", { class: "timeline-load-plot", width, height, viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" });
  const text = (value, at, line, anchor, kind) => svgElement("text", { x: at, y: line, "text-anchor": anchor, class: kind }, value);
  const line = (kind, x1, y1, x2, y2) => svgElement("line", { class: kind, x1, y1, x2, y2 });
  const labels = [];
  const band = (kind, from, to, label) => {
    const [a, b] = [x(from), x(to)];
    plot.append(svgElement("rect", { class: kind, x: a, y: top, width: Math.max(0, b - a), height: floor - top }));
    if (b - a > label.length * 7 + 12) labels.push(text(label, b - 6, top + 30, "end", "timeline-load-tag"));
  };
  for (const [from, to] of loops) band("timeline-load-loop", from, to, "Loop in scope");
  if (order(view.covered[1], view.horizon) < 0) band("timeline-load-uncovered", view.covered[1], view.horizon, "Not covered");
  plot.append(svgElement("rect", { class: "timeline-load-frame", x: left, y: top, width: end - left, height: floor - top }),
    text(scale.unit, left - 6, 11, "end"));
  const placed = [];
  for (const level of rows.length ? scale.levels : []) {
    const at = y(level);
    if (placed.some(other => Math.abs(other - at) < 13)) continue;
    placed.push(at);
    plot.append(line("timeline-grid", left, at, end, at), text(shortAmount(level), left - 6, at + 4, "end"));
  }
  for (const { interval: [from, to], value } of losses) {
    plot.append(svgElement("rect", { class: "timeline-load-loss",
      x: x(from), y: y(value), width: x(to) - x(from), height: zero - y(value) }));
  }
  for (const field of ["value", "capacity"]) {
    const path = rows.map((row, index) =>
      `${index ? "V" : `M ${x(row.interval[0])}`} ${y(row[field])} H ${x(row.interval[1])}`).join(" ");
    if (path) plot.append(svgElement("path", { class: `timeline-load-${field}`, d: path }));
  }
  const last = amountText(view.horizon);
  plot.append(...labels, text(`0 ${view.horizon.unit}`, left, floor + 15, "start"), text(last, end, floor + 15, "end"));
  let free = left + 40;
  for (const tick of ticks) {
    const at = x(tick);
    if (at <= left || at >= end) continue;
    plot.append(line("timeline-load-frame", at, floor, at, floor + 5));
    const label = shortAmount(tick);
    const half = label.length * 3.5;
    if (at - half < free || at + half > end - last.length * 7 - 6) continue;
    plot.append(text(label, at, floor + 15, "middle"));
    free = at + half + 6;
  }
  const span = svgElement("rect", { class: "timeline-load-span", y: floor - 3, height: 3 });
  const marker = line("focus-time-marker", 0, top, 0, floor);
  const caption = text("", 0, 11, "middle", "timeline-load-moment");
  plot.append(span, marker, caption);
  // The load can cover a loss of the same rate, so a strip above the curves marks every loss, however short.
  for (const { interval: [from, to] } of losses) {
    const wide = Math.max(3, x(to) - x(from));
    plot.append(svgElement("rect", { class: "timeline-load-loss-strip",
      x: Math.min(x(from), end - wide), y: top - 1, width: wide, height: 4 }));
  }
  if (events) {
    plot.append(text("Events", left - 10, floor + 36, "end"), line("timeline-grid", left, floor + 32, end, floor + 32));
    for (const { instant, name, index } of events) {
      plot.append(svgElement("circle", { class: "timeline-mark timeline-mark--event", "data-mark": index,
        cx: x(instant), cy: floor + 32, r: 5 }, svgElement("title", {}, `${name} · ${amountText(instant)}`)));
    }
  }
  host.replaceChildren(plot);
  return {
    share: event => (event.clientX - plot.getBoundingClientRect().left - left) / (end - left),
    show(at, row) {
      const position = x(at);
      marker.setAttribute("x1", position);
      marker.setAttribute("x2", position);
      caption.textContent = `${shortAmount(at)} ${at.unit}`;
      const half = caption.textContent.length * 3.6;
      caption.setAttribute("x", Math.min(Math.max(position, left + half), width - half));
      span.setAttribute("x", row ? x(row.interval[0]) : 0);
      span.setAttribute("width", row ? x(row.interval[1]) - x(row.interval[0]) : 0);
    },
  };
}

const absent = {
  not_requested: () => [paragraph("Not requested. This run did not record link loads over time."),
    paragraph("To record them, open Results → Batch settings → Recorded readings, select Timeline link loads (all links) " +
      "and run the batch again. The Link loads setting there is for static cases.")],
  size_limit: ({ limit }) => [
    paragraph(`Not kept: recording size limit, ${limit.value} ${limit.unit}. The link loads of this question outgrew it, so none ` +
      "of them were recorded. This is not zero load. The other results of this run were kept."),
    paragraph(`${limit.advice}. This workspace records all links or none. To keep only some of them, run the model from Python `,
      "with ", element("code", {}, 'TimeSelection(loads=("link address",))'),
      ". See “Read the traffic on a link over time” in docs/time_runs.md."),
    element("details", { class: "timeline-limit" }, element("summary", {}, "Limit details"),
      readingList([["Limit", `${words(limit.name)} · ${limit.value} ${limit.unit}`],
        ...Object.entries(limit.context).map(([name, value]) =>
          [words(name), typeof value === "object" ? JSON.stringify(value) : String(value)])]))],
};

// Link load of one time run. `place` keeps the choices that outlive a run; `read` asks /time for this run.
export function mountLoad({ view, signal, place, read, events, setInstant, onChange }) {
  const { loads } = view;
  const recorded = loads.status === "observed";
  const pick = element("div", { class: "timeline-pick" });
  const legend = element("ul", { class: "timeline-key", "aria-label": "Link load legend" });
  const panels = element("div", { class: "timeline-load-panels" });
  const note = element("div");
  const tables = element("div", { class: "timeline-load-tables" });
  const intervals = element("details", { class: "timeline-load-intervals" }, element("summary", {}, "All intervals"), tables);
  intervals.open = place.intervalsOpen;
  intervals.addEventListener("toggle", () => { if (!signal.aborted) place.intervalsOpen = intervals.open; }, { signal });
  // The hatch needs a rendered definition, so it stays outside the plots that are redrawn.
  const hatch = svgElement("svg", { class: "timeline-load-defs", width: 0, height: 0, "aria-hidden": "true" },
    svgElement("defs", {}, svgElement("pattern", { id: "timeline-hatch", width: 7, height: 7,
      patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, svgElement("path", { d: "M0 0V7" }))));
  const others = element("div");
  const placeMarks = [];
  const root = element("div", { class: "timeline-load" }, hatch, lossPlaces(), legend, panels, note, intervals);

  let at = view.covered[0];
  let opened = false;
  let list = { status: "loading", items: [] };
  let sides = [];
  let lineRequest;
  let missing = null;
  let elsewhere = null;
  let drawn = [];
  let rowMarks = [];
  // The last width the panels had on screen. A reply can arrive while they are hidden and have none.
  let plotWidth = 0;

  const select = element("select");
  const other = element("option");
  const selectField = element("label", { class: "field-label" }, "Link and direction", select);
  const caseMark = element("div", { class: "timeline-from-case" });
  const listNote = element("div", { class: "timeline-list-note" });
  const addresses = ["Link address", "From node", "To node"].map(name => [name, element("input", {
    type: "text", required: "", autocomplete: "off", spellcheck: "false",
  })]);
  const form = element("form", {}, ...addresses.map(([name, input]) => element("label", { class: "field-label" }, name, input)),
    element("button", { type: "submit", class: "action" }, "Show link"));
  const manual = element("details", { class: "timeline-addresses" }, element("summary", {}, "Enter exact addresses"),
    element("p", { class: "timeline-muted" }, "Addresses are used exactly as entered. Both directions are read from the record."), form);
  if (recorded && loads.value.direction_count) pick.append(selectField, caseMark, listNote, manual);

  if (recorded && place.fromCase?.scope && scopeName(place.fromCase.scope) !== scopeName(loads.value.scope)) {
    elsewhere = place.fromCase;
    Object.assign(place, { fromCase: null, line: null });
  }

  function placeTable(rows, label) {
    return element("div", { class: "scroll-x", tabindex: "0", role: "region", "aria-label": label },
      element("table", { class: "data-table" },
        element("thead", {}, element("tr", {}, ...["Place", "Volume", "Cause", "Priority"].map(name =>
          element("th", { scope: "col" }, name)))),
        element("tbody", {}, ...rows.map(({ side, place: line, text, volume, cause, priority }) => {
          const button = side === "at" ? text : element("button", { type: "button", class: "action" }, text);
          if (side !== "at") {
            button.addEventListener("click", () => choose(line), { signal });
            placeMarks.push([button, line]);
          }
          return element("tr", {}, element("th", { scope: "row" }, button),
            ...[volume, words(cause), String(priority)].map(value => element("td", { class: "value" }, value)));
        }))));
  }

  // The rows, their order and their sums come from the record's reader, as `netlab run --loads` prints them.
  function lossPlaces() {
    const { loss, limit } = loads;
    const section = (...content) => element("section", { class: "timeline-load-places", "aria-label": "Places of loss" },
      element("h3", {}, "Where traffic was lost"), ...content);
    if (order(...view.covered) === 0) return section(paragraph("Unknown. The run covered no time."));
    if (view.lost?.exact === "0/1") return section(paragraph("No loss in the covered time."));
    if (loss.status !== "observed") {
      const why = loss.status === "not_requested" ? "Not requested. The places are recorded together with the link loads over time."
        : limit ? `Unknown. The link loads outgrew the limit of ${limit.value} ${limit.unit}, so the places were not recorded.`
          : "Unknown. The answer in this record does not give the places. Run the model again to record them.";
      return section(paragraph(`${why} This is not zero loss.`));
    }
    const sides = "out: where a router sends on the link. in: where a router receives from it. at: where the traffic originated.";
    return section(...loss.value.length ? [placeTable(loss.value, "Greatest losses"),
      element("p", { class: "timeline-muted" }, sides)] : [],
      loss.rest.count ? element("details", {}, element("summary", {}, `${loss.rest.count} more · ${loss.rest.volume}`), others) : "",
      loss.complete ? "" : notice(paragraph(`The places add up to ${loss.volume}, not to the covered loss. The places of the rest are ` +
        "unknown. A run that records only some links does not list losses on the others.")));
  }

  function showPick() {
    for (const [button, line] of placeMarks) {
      button.setAttribute("aria-pressed", String(Boolean(place.line && same(line, place.line))));
    }
    const index = place.line ? list.items.findIndex(item => same(item, place.line)) : -1;
    if (index >= 0) {
      other.remove();
      select.value = String(index);
    } else {
      other.value = "other";
      other.disabled = !place.line;
      other.textContent = place.line ? lineName(place.line)
        : list.status === "loading" ? "Reading the list of links…" : "Choose a link";
      select.prepend(other);
      select.value = "other";
    }
    selectField.hidden = list.status === "failed" && !place.line;
    const source = place.fromCase?.direction;
    if (!source) caseMark.replaceChildren();
    else if (place.line && sameLink(place.line, source)) caseMark.replaceChildren("Selected in Case");
    else {
      const button = element("button", { type: "button", class: "action" }, `Show ${source[0]} from Case`);
      button.addEventListener("click", () => { choose(source); select.focus(); }, { signal });
      caseMark.replaceChildren(button);
    }
  }

  async function readList() {
    list = { status: "loading", items: [] };
    listNote.replaceChildren();
    others.replaceChildren(paragraph("Reading the other places…"));
    showPick();
    try {
      const { directions, loss } = (await read({ list_directions: true }, signal)).loads;
      if (directions?.length !== loads.value.direction_count) throw new Error("The returned list of links is incomplete.");
      list = { status: "read", items: directions };
      select.replaceChildren(...directions.map((item, index) => element("option", { value: index }, lineName(item))));
      others.replaceChildren(placeTable(loss.value?.slice(loads.loss.value.length) ?? [], "Other losses"));
    } catch (error) {
      if (signal.aborted) return;
      list = { status: "failed", items: [] };
      others.replaceChildren(paragraph("The other places were not returned. Read the list of links again to see them."));
      const retry = element("button", { type: "button", class: "action" }, "Read the list again");
      retry.addEventListener("click", () => { manual.querySelector("summary").focus(); readList(); }, { signal });
      listNote.replaceChildren(notice(element("div", { role: "alert" },
        paragraph("The list of recorded links was not returned. This does not mean that the run has no link loads."),
        paragraph(error.message), issueDetails(error.issues)),
      paragraph("A link can still be read: enter its exact addresses below. If this record also has a static case, you can " +
        "select the link in Case and open its load over time there."),
      retry));
      manual.open = true;
    }
    // A link kept from another run is shown only once this run's own list has it.
    const { candidate } = place;
    place.candidate = null;
    if (candidate && !place.line) {
      if (list.items.some(item => same(item, candidate))) {
        choose(candidate);
        return;
      }
      if (list.status === "read") missing = candidate;
      showPanels();
    }
    showPick();
  }

  function choose(line) {
    lineRequest?.abort();
    lineRequest = new AbortController();
    missing = elsewhere = null;
    Object.assign(place, { line, candidate: null });
    // A link whose two ends have one address has a single direction.
    sides = (same(line, reverse(line)) ? [line] : [line, reverse(line)]).map(key => ({ key }));
    showPick();
    showPanels();
    for (const side of sides) readSide(side);
  }

  async function readSide(side) {
    const { signal: active } = lineRequest;
    try {
      const { series } = (await read({ direction: side.key }, active)).loads;
      if (active.aborted || signal.aborted) return;
      if (!series || !same(series.direction, side.key)) throw new Error("The returned link load has a different direction.");
      side.series = series;
    } catch (error) {
      if (active.aborted || signal.aborted) return;
      side.error = error;
    }
    showPanels();
  }

  function sideNotice(side) {
    if (side.error) {
      const retry = element("button", { type: "button", class: "action" }, "Try again");
      retry.addEventListener("click", () => {
        side.error = undefined;
        showPanels();
        panels.children[sides.indexOf(side)].querySelector("h3").focus();
        readSide(side);
      }, { signal });
      return notice(element("div", { role: "alert" },
        paragraph("This direction was not returned. This does not mean zero load."),
        paragraph(side.error.message), issueDetails(side.error.issues)), retry);
    }
    if (!side.series) return element("p", { class: "timeline-load-wait", role: "status" }, "Reading link load…");
    return notice(paragraph(side.series.status === "not_selected"
      ? "Not selected. The recording has no series for this exact direction. This is not zero load."
      : `No series · ${words(side.series.status)}`));
  }

  function emptyNotice() {
    if (!recorded) return notice(...(absent[loads.status]?.(loads) ?? [paragraph(`No link load · ${words(loads.status)}`)]));
    if (!loads.value.direction_count) return notice(paragraph("Link loads were recorded, and the recording holds no links."));
    if (elsewhere) {
      return notice(paragraph(`Case reads ${elsewhere.direction[0]} in scope ${scopeName(elsewhere.scope)}. This run recorded scope ` +
        `${scopeName(loads.value.scope)}, so the link was not carried over. Choose a link.`));
    }
    return notice(paragraph(missing ? `${lineName(missing)} is not in the links recorded for this run. Choose a link.`
      : "Choose a link to see its load in both directions."));
  }

  function showLegend(loops, lossy) {
    const line = (...kinds) => svgElement("svg", { width: 26, height: 10 },
      ...kinds.map(kind => svgElement("path", { class: kind, d: "M0 5H26" })));
    const box = kind => svgElement("svg", { width: 16, height: 11 },
      svgElement("rect", { class: kind, x: .5, y: .5, width: 15, height: 10 }));
    const items = [[line("timeline-load-value"), "Load"], [line("timeline-load-capacity"), "Available capacity"],
      [line("timeline-load-value", "timeline-load-capacity"), "Both equal"],
      ...(lossy ? [[box("timeline-load-loss"), "Loss"]] : []),
      ...(loops.length ? [[box("timeline-load-loop"), "Loop in scope"]] : []),
      ...(order(view.covered[1], view.horizon) < 0 ? [[box("timeline-load-uncovered"), "Not covered"]] : []),
      [line("focus-time-marker"), "Selected moment"]];
    legend.replaceChildren(...items.map(([icon, name]) => {
      icon.setAttribute("aria-hidden", "true");
      return element("li", {}, icon, name);
    }));
  }

  function showPanels() {
    const shown = sides.filter(observed);
    const loops = shown[0]?.series.loop_intervals ?? [];
    legend.hidden = !shown.length;
    showLegend(loops, shown.some(({ series }) => series.loss?.length));
    panels.replaceChildren(...sides.length ? sides.map(side => {
      side.reading = element("div");
      side.plot = element("div", { class: "timeline-load-chart" });
      return element("section", { class: "timeline-load-panel", "aria-label": `Link ${linkName(side.key[0])}, ${directionName(side.key)}` },
        element("div", { class: "timeline-panel-head" },
          element("h3", { tabindex: "-1" }, directionName(side.key), element("small", {}, `Link ${linkName(side.key[0])}`)),
          observed(side) ? side.reading : ""),
        observed(side) ? side.plot : sideNotice(side));
    }) : [emptyNotice()]);
    const full = shown.some(({ series }) => series.value.some(({ utilization }) => utilization.value?.exact === "1/1"));
    note.replaceChildren(...(shown.length ? [
      ...(loops.length ? [notice(
        paragraph(`Loop in scope ${scopeName(loads.value.scope)} during ${loops.map(periodText).join(", ")}. In a real network the ` +
          "returned traffic could go round again, so load and load / capacity in this period are lower bounds. Capacity is exact."),
        paragraph("The mark covers the whole scope. It does not say that this link was in the loop."))] : []),
      element("p", { class: "timeline-muted" }, `Scope ${scopeName(loads.value.scope)}. Load is payload, without packet headers.` +
        (full ? " Use of 100% alone does not show that traffic was lost." : "")),
    ] : []));
    rowMarks = [];
    tables.replaceChildren(...shown.filter(({ series }) => series.value.length).map(side => intervalTable(side, loops)));
    intervals.hidden = !tables.childElementCount;
    draw();
    onChange();
  }

  function intervalTable({ key, series }, loops) {
    const rows = series.value.map(row => {
      const [from, to] = row.interval;
      // The recorded interval stays whole; the mark names its part that had a loop.
      const parts = loops.map(([start, end]) => [order(start, from) < 0 ? from : start, order(end, to) < 0 ? end : to])
        .filter(([start, end]) => order(start, end) < 0);
      const cell = (value, bound) => element("td", { class: "value" }, value, bound && parts.length
        ? element("small", {}, "lower bound during ", element("span", {}, parts.map(periodText).join(", "))) : "");
      const button = element("button", { type: "button", class: "action value" }, periodText(row.interval));
      button.addEventListener("click", () => setInstant(from), { signal });
      const line = element("tr", {}, element("th", { scope: "row" }, button), cell(amountText(row.value), true),
        cell(amountText(row.capacity)), cell(shareText(row.utilization), row.utilization.status === "observed"));
      rowMarks.push([line, row.interval]);
      return line;
    });
    const title = `${directionName(key)} · all intervals`;
    return element("section", {}, element("h3", {}, title),
      element("div", { class: "scroll-x", tabindex: "0", role: "region", "aria-label": title },
        element("table", { class: "data-table" },
          element("thead", {}, element("tr", {}, ...["Interval", "Load", "Capacity", "Load / capacity"].map(name =>
            element("th", { scope: "col" }, name)))),
          element("tbody", {}, ...rows))));
  }

  function boundaries() {
    return sides.filter(observed).flatMap(({ series }) =>
      [...[...series.value, ...series.loss ?? []].map(row => row.interval), ...series.loop_intervals].flat());
  }

  function draw() {
    drawn = [];
    const shown = sides.filter(observed);
    if (plotWidth && shown.length) {
      const amounts = shown.flatMap(({ series }) => [...series.value.flatMap(row => [row.value, row.capacity]),
        ...(series.loss ?? []).map(row => row.value)]);
      const positions = [view.horizon, view.covered[1], ...boundaries()];
      if ([...amounts, ...positions].every(({ approx }) => Number.isFinite(approx)) && view.horizon.approx > 0) {
        const levels = [...new Map(amounts.map(item => [item.exact, item])).values()].sort((a, b) => order(b, a));
        const nothing = { exact: "0/1", approx: 0 };
        const scale = { max: levels[0]?.approx ?? 0, unit: loads.value.rate_unit,
          levels: [nothing, ...levels.filter(level => level.approx)] };
        const ticks = [...new Map([view.covered[1], ...boundaries()].map(item => [item.exact, item])).values()].sort(order);
        const last = shown.at(-1);
        drawn = shown.map(side => [side, drawPlot(side.plot, plotWidth, {
          view, rows: side.series.value, loops: side.series.loop_intervals, losses: side.series.loss ?? [], scale, ticks,
          events: side === last ? events : null,
        })]);
      } else {
        for (const { plot } of shown) {
          plot.replaceChildren(paragraph("These amounts cannot be plotted at display precision. Exact values are in All intervals."));
        }
      }
    }
    show(at);
  }

  function sideReading({ series }) {
    const row = series.value.find(({ interval }) => holds(interval, at));
    if (!row) return { text: outsideText(view, at) };
    const lost = series.loss?.find(({ interval }) => holds(interval, at));
    const bound = series.loop_intervals.some(interval => holds(interval, at)) ? ", lower bound" : "";
    return { row, entries: [[`Load${bound}`, amountText(row.value)], ["Capacity", amountText(row.capacity)],
      [`Load / capacity${row.utilization.status === "observed" ? bound : ""}`, shareText(row.utilization)],
      ["In effect", periodText(row.interval)], ["Loss", lost ? lossText(lost) : series.loss ? "None" : "Unknown"]] };
  }

  function show(instant) {
    at = instant;
    for (const side of sides.filter(observed)) {
      const { row, entries, text } = sideReading(side);
      side.reading.replaceChildren(row ? readingList(entries) : paragraph(text));
      drawn.find(([item]) => item === side)?.[1].show(at, row);
    }
    for (const [line, interval] of rowMarks) {
      if (holds(interval, at)) line.setAttribute("aria-current", "true");
      else line.removeAttribute("aria-current");
    }
  }

  select.addEventListener("change", () => choose(list.items[Number(select.value)]), { signal });
  form.addEventListener("submit", event => {
    event.preventDefault();
    choose(addresses.map(([, input]) => input.value));
  }, { signal });
  // The observer also draws first, once the panels have a width.
  const observer = new ResizeObserver(([{ contentRect }]) => {
    const width = Math.round(contentRect.width);
    if (!width || width === plotWidth) return;
    plotWidth = width;
    draw();
    onChange();
  });
  observer.observe(panels);
  signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  showPick();
  showPanels();

  return {
    pick, root, show, boundaries,
    // Both plots have one time axis, and a captured pointer no longer names the plot it started on.
    share: event => drawn[0]?.[1].share(event),
    // What the slider says about the moment.
    spoken: () => sides.filter(observed).map(side => {
      const { entries, text } = sideReading(side);
      return `${directionName(side.key)}. ${entries ? entries.map(([name, value]) => `${name}: ${value}`).join("; ") : text}`;
    }),
    open() {
      if (opened || !recorded || !(loads.value.direction_count || loads.loss.rest?.count)) return;
      opened = true;
      // The link itself is asked for first; the list only helps to choose another one.
      if (place.line) choose(place.line);
      readList();
    },
  };
}
