import { element, exactText, issueDetails, svgElement } from "./dom.js";
import { timeRange, timeText } from "./focus.js";
import { recordKey } from "./project-evidence.js";
import {
  amountText, followPointer, holds, momentGrid, mountLoad, order, outsideText, parseInstant, periodText, readingList, words,
} from "./timeline-load.js";

const eventNames = {
  outage_start: "Outage starts",
  outage_end: "Outage ends",
  task_start: "Maintenance starts",
  task_wait: "Maintenance waits",
  task_end: "Maintenance ends",
  tunnel_down: "Tunnel breaks",
  tunnels_installed: "Controller cycle installed",
};

const instantText = quantity => quantity ? `${timeText(quantity)} ${quantity.unit}` : exactText(quantity);
const instantRange = ([from, to]) => `[${exactText(from, false)}, ${exactText(to, false)}) ${to.unit}`;
// Delivery interval cells wrap only between words, so a value keeps its unit on one line.
const unitValue = text => element("span", { class: "timeline-unit-value" }, text);

function evidenceText(value) {
  if (value == null) return "Unavailable";
  if (typeof value !== "object") return String(value);
  if (Array.isArray(value)) return value.map(evidenceText).join(" · ") || "None";
  if (typeof value.exact === "string") return exactText(value);
  if (Object.hasOwn(value, "type") && Object.hasOwn(value, "value")) return evidenceText(value.value);
  return Object.entries(value).map(([field, item]) => `${words(field)} ${evidenceText(item)}`).join(" · ");
}

function taskText(task) {
  if (!Array.isArray(task) || task.length !== 3) return evidenceText(task);
  const [maintenance, kind, target] = task;
  const name = { nodes: "node", links: "link", edges: "direction" }[kind] ?? kind;
  return `${maintenance} · ${name} ${evidenceText(target)}`;
}

function tunnelText({ mesh, head, tail, links, weight }) {
  const path = links.map(({ link }) => link).join(", ");
  return `${mesh} · ${head} to ${tail} over ${path}${weight === 1 ? "" : ` · weight ${weight}`}`;
}

const evidenceFacts = value => Object.entries(value).map(([field, item]) => [words(field), evidenceText(item)]);

function facts(entries) {
  return element("dl", { class: "timeline-facts" }, ...entries.map(([term, value]) =>
    element("div", {}, element("dt", {}, term), element("dd", { class: "value" }, value))));
}

function table(title, headings, rows) {
  const header = element("tr", {}, ...headings.map(heading => element("th", { scope: "col" }, heading)));
  return element("div", { class: "scroll-x", tabindex: "0", role: "region", "aria-label": title },
    element("table", { class: "data-table" },
      element("thead", {}, header),
      element("tbody", {}, ...rows.map(([first, ...rest]) => element("tr", {},
        element("th", { scope: "row", class: "value" }, first),
        ...rest.map(value => element("td", { class: "value" }, value)))))));
}

function readingMessage(reading, empty) {
  if (reading.status === "observed") return empty;
  return [words(reading.status), reading.reason == null ? "" : evidenceText(reading.reason)]
    .filter(Boolean).join(" · ");
}

function reasonDetails(reason) {
  if (typeof reason !== "object") return element("p", {}, evidenceText(reason));
  if (reason.kind !== "gate") {
    const { message, ...context } = reason;
    return element("div", {}, message ? element("p", {}, message) : "", facts(evidenceFacts(context)));
  }
  const checks = reason.checks.map(({ question, message, violations, ...context }) => element("li", {},
    element("strong", {}, question),
    message ? element("p", {}, message) : "",
    Object.keys(context).length ? facts(evidenceFacts(context)) : "",
    violations?.length ? element("ul", { class: "timeline-witnesses", role: "list", "aria-label": "Gate violations" },
      ...violations.map(({ case: index, study, bound, value, limit, state, ...witness }) =>
        element("li", {},
          element("p", { class: "timeline-witness-title" },
            [study, index == null ? null : `Case ${index}`].filter(Boolean).join(" · ")),
          facts([["Bound", words(bound)], ["Observed", exactText(value)], ["Limit", exactText(limit)],
            ...evidenceFacts(witness)]),
          state != null ? element("p", { class: "timeline-witness-state" },
            "Maintenance state ", state.length ? state.map(taskText).join(", ") : "None") : ""))) : ""));
  return element("div", {}, element("h3", {}, "Maintenance gate"),
    element("ul", { class: "timeline-gate-checks" }, ...checks));
}

function affectedElements(group) {
  if (group == null || typeof group !== "object") return evidenceText(group);
  const present = Object.entries(group).flatMap(([kind, members]) => {
    if (!Array.isArray(members)) return [`${words(kind)} ${evidenceText(members)}`];
    const name = { nodes: "node", links: "link", edges: "direction" }[kind] ?? kind;
    return members.map(member => typeof member === "string" ? `${name} ${member}` : evidenceText(member));
  });
  return present.join(", ") || "No elements listed";
}

function eventDetails(event) {
  const entries = [];
  if (event.position != null) entries.push(["Position", String(event.position)]);
  if (event.element != null) {
    const task = event.element.task;
    const { tunnel } = event.element;
    entries.push(tunnel != null ? ["Tunnel", tunnelText(tunnel)]
      : task == null ? ["Target", evidenceText(event.element)] : ["Task", taskText(task)]);
  }
  if (event.cause && typeof event.cause === "object" && !Array.isArray(event.cause)) {
    const { cause, interval, ...context } = event.cause;
    if (cause && typeof cause === "object" && !Array.isArray(cause)) entries.push(...evidenceFacts(cause));
    else if (cause != null) entries.push(["Cause", evidenceText(cause)]);
    if (interval != null) entries.push(["Outage interval", instantRange(interval)]);
    entries.push(...evidenceFacts(context));
  } else if (event.cause != null) {
    entries.push(["Cause", evidenceText(event.cause)]);
  }
  if (event.cycle != null) entries.push(["Cycle", String(event.cycle)], ["Read at", exactText(event.read)]);
  for (const field of ["removed", "added"]) {
    if (event[field] != null) entries.push([words(field), event[field].map(tunnelText).join("; ") || "None"]);
  }
  for (const [effect, group] of Object.entries(event.change ?? {})) {
    if (effect === "drained" && group && typeof group === "object") {
      for (const [mode, members] of Object.entries(group)) entries.push([`${words(mode)} drain`, affectedElements(members)]);
    } else {
      entries.push([words(effect), affectedElements(group)]);
    }
  }
  return [
    element("p", { class: "timeline-event-title" }, `${eventNames[event.kind] ?? words(event.kind)} · ${exactText(event.instant)}`),
    entries.length ? facts(entries) : "",
    event.reason == null ? "" : reasonDetails(event.reason),
  ];
}

const top = 26;
const bottom = 148;

// Returns the plot, a function that moves its moment and one that reads a pointer position as a share of the horizon.
function timelinePlot(view, intervals, gaps, marks, compact) {
  const unplotted = text => ({ node: element("p", { class: "timeline-plot-note" }, text), show() {}, share() {} });
  const width = compact ? 320 : 760;
  const left = 60;
  const right = width - 20;
  const [start, end] = view.covered;
  const horizon = view.horizon.approx;
  if (!Number.isFinite(horizon) || horizon <= 0 ||
      !Number.isFinite(start.approx) || !Number.isFinite(end.approx)) {
    return unplotted("This time window cannot be plotted at display precision. Exact evidence is in the tables.");
  }
  const x = instant => Number.isFinite(instant?.approx) && instant.approx >= 0 && instant.approx <= horizon
    ? left + (instant.approx / horizon) * (right - left) : null;
  const coverStart = x(start);
  const coverEnd = x(end);
  if (coverStart === null || coverEnd === null) {
    return unplotted("Coverage coordinates are unavailable for the plot.");
  }
  const plot = svgElement("svg", {
    viewBox: `0 0 ${width} 224`, "aria-hidden": "true", class: "timeline-plot",
  });
  const line = (kind, x1, y1, x2, y2) => svgElement("line", { class: kind, x1, x2, y1, y2 });
  const rect = (kind, from, to) => svgElement("rect", {
    class: kind, x: from, y: top, width: to - from, height: bottom - top,
  });
  const text = (value, x, y, anchor = "start") =>
    svgElement("text", { x, y, "text-anchor": anchor }, value);
  plot.append(rect("timeline-uncovered", left, coverStart), rect("timeline-uncovered", coverEnd, right));
  for (const { interval: [from, to] } of gaps) {
    const a = x(from);
    const b = x(to);
    if (a !== null && b !== null && b > a) plot.append(rect("timeline-uncovered", a, b));
  }
  const lossBoundaries = new Map();
  for (const { interval: [from, to], loss } of intervals) {
    const a = x(from);
    const b = x(to);
    if (loss.length && a !== null && b !== null && b > a) {
      plot.append(rect("timeline-loss", a, b));
      lossBoundaries.set(from.exact, { instant: from, position: a });
      lossBoundaries.set(to.exact, { instant: to, position: b });
    }
  }
  const sampleBand = svgElement("rect", { class: "focus-time-interval", y: bottom - 3, height: 3 });
  plot.append(sampleBand);

  let max = 0;
  let maxRate;
  let unplottable = false;
  for (const { interval: [from, to], offered, delivered } of intervals) {
    if (x(from) === null || x(to) === null || (x(from) === x(to) && from.exact !== to.exact)) unplottable = true;
    for (const rate of [offered, delivered]) {
      if (!Number.isFinite(rate.approx)) unplottable = true;
      if (Number.isFinite(rate.approx) && rate.approx > max) {
        max = rate.approx;
        maxRate = rate;
      }
    }
  }
  plot.append(line("timeline-grid", left, bottom, right, bottom),
    line("timeline-grid", left, top, left, bottom),
    line("timeline-boundary", coverStart, top, coverStart, bottom),
    line("timeline-boundary", coverEnd, top, coverEnd, bottom));
  const topLabel = maxRate ? exactText(maxRate, false) : "";
  if (maxRate) plot.append(line("timeline-grid", left, top, right, top));
  if (topLabel && topLabel.length <= 8) plot.append(text(topLabel, left - 8, top + 5, "end"));
  if (intervals.length) {
    plot.append(text("0", left - 8, bottom + 3, "end"),
      text(intervals[0].offered.unit, left - 8, 15, "end"));
  }
  for (const field of ["delivered", "offered"]) {
    let path = "";
    let previousEnd = null;
    for (const { interval: [from, to], [field]: rate } of intervals) {
      const a = x(from);
      const b = x(to);
      if (a === null || b === null || b <= a || !Number.isFinite(rate.approx)) {
        previousEnd = null;
        continue;
      }
      const y = bottom - (rate.approx / (max || 1)) * (bottom - top);
      const start = previousEnd === from.exact ? `V ${y}` : `M ${a} ${y}`;
      path += `${start} H ${b} `;
      previousEnd = to.exact;
    }
    if (path) plot.append(svgElement("path", { class: `timeline-${field}`, d: path }));
  }
  const stable = x(view.convergence);
  if (stable !== null) plot.append(line("timeline-stable", stable, top, stable, bottom));
  const marker = line("focus-time-marker", 0, top, 0, bottom);
  plot.append(marker);
  const originLabel = `0 ${view.horizon.unit}`;
  const horizonLabel = exactText(view.horizon);
  plot.append(text(originLabel, left, 170), text(horizonLabel, right, 170, "end"));
  let nextLabel = left + originLabel.length * 8 + 6;
  const finalLabelStart = right - horizonLabel.length * 8 - 6;
  for (const { instant, position } of [...lossBoundaries.values()].sort((a, b) => a.position - b.position)) {
    if (position === left || position === right) continue;
    const value = exactText(instant);
    const tick = line("timeline-loss-boundary", position, bottom, position, bottom + 6);
    tick.append(svgElement("title", {}, value));
    plot.append(tick);
    // Reserve room for exact endpoint labels. The ticks and interval table still show close boundaries.
    const halfWidth = value.length * 4;
    if (position - halfWidth < nextLabel || position + halfWidth > finalLabelStart) continue;
    const label = text(value, position, 170, "middle");
    label.setAttribute("class", "timeline-loss-label");
    plot.append(label);
    nextLabel = position + halfWidth + 6;
  }
  plot.append(line("timeline-grid", left, 189, right, 189), line("timeline-grid", left, 211, right, 211),
    text("Events", left - 8, 193, "end"), text("Captures", left - 8, 215, "end"));
  for (const { instant, kind, index, name } of marks) {
    const at = x(instant);
    if (at === null) continue;
    const mark = kind === "event"
      ? svgElement("circle", { cx: at, cy: 189, r: 5 })
      : svgElement("rect", { x: at - 5, y: 206, width: 10, height: 10 });
    mark.setAttribute("class", `timeline-mark timeline-mark--${kind}`);
    mark.setAttribute("data-mark", index);
    mark.append(svgElement("title", {}, `${name} · ${exactText(instant)}`));
    plot.append(mark);
  }
  const node = element("div", {},
    element("div", { class: "scroll-x", tabindex: "0", role: "region", "aria-label": "Time plot" }, plot),
    topLabel.length > 8 ? element("p", { class: "timeline-plot-note" }, `Top of rate axis ${exactText(maxRate)}`) : "",
    unplottable ? element("p", { class: "timeline-plot-note" },
      "Some intervals cannot be drawn at display precision. Their exact values are in the table.") : "");
  return {
    node,
    show(at, sample) {
      const position = x(at);
      marker.setAttribute("x1", position);
      marker.setAttribute("x2", position);
      const [from, to] = sample?.map(x) ?? [];
      const known = from != null && to != null;
      sampleBand.setAttribute("x", known ? from : 0);
      sampleBand.setAttribute("width", known ? Math.max(0, to - from) : 0);
    },
    share(event) {
      const box = plot.getBoundingClientRect();
      return ((event.clientX - box.left) / box.width * width - left) / (right - left);
    },
  };
}

function gapNote(gaps) {
  if (!gaps.length) return "";
  return element("p", { class: "timeline-plot-note" }, "No delivery row was recorded for ",
    gaps.map(({ interval }) => instantRange(interval)).join(", "), ". This time is not a zero rate.");
}

function instantButton(interval, setInstant) {
  const button = element("button", { type: "button", class: "timeline-instant" }, unitValue(instantRange(interval)));
  button.addEventListener("click", () => setInstant(interval[0]));
  return button;
}

function intervalTable(intervals, reading, sample, setInstant) {
  if (!intervals.length) return element("p", {}, readingMessage(reading, "No delivery intervals were recorded."));
  return table("Delivery intervals", ["Interval", "Offered", "Delivered", "Excused", "Loss"],
    intervals.map(({ interval, offered, delivered, excused, loss }) => [
      element("span", {}, instantButton(interval, setInstant), interval === sample ? " · selected observation" : ""),
      exactText(offered), exactText(delivered), exactText(excused),
      loss.length ? element("ul", { class: "timeline-loss-list" }, ...loss.map(({ reason, amount }) =>
        element("li", {}, `${words(reason)} · `, unitValue(exactText(amount))))) : "None",
    ]));
}

function lossText(loss) {
  return loss.map(({ reason, amount }) => `${amountText(amount)}, cause ${words(reason)}`).join(" · ");
}

// `place` holds the choices that outlive this run; `link` is the Case this Timeline was opened from.
function timelineView(view, study, signal, { confirmed, link, place, runName, read }) {
  const ref = view.ref;
  const overview = [
    ["Status", words(view.status)], ["Covered", instantRange(view.covered)],
    ["Horizon", exactText(view.horizon)], ["Covered loss", exactText(view.lost)],
    // Only a certified convergence start states stability; recovered delivery does not.
    ...(view.convergence == null ? [] : [["Certified stable from", instantText(view.convergence)]]),
    [words(view.weight_kind), exactText(view.weight)],
  ];
  if (view.controller != null) {
    const { period, phase } = view.controller;
    const worst = period.exact === phase.exact ? ", the longest wait after a failure at 0" : "";
    overview.push(["Controller", `Reads every ${exactText(period)}, first at ${exactText(phase)}${worst}`]);
  }
  if (view.complete === false) overview.push(["Coverage", "Partial window"]);
  if (ref.control) overview.push(["Realization", "Control"]);
  if (ref.occurrence != null) overview.push(["Occurrence", String(ref.occurrence)]);
  if (view.seed != null) overview.push(["Seed", view.seed]);
  if (ref.task != null) overview.push(["Task", taskText(ref.task)]);
  if (view.causes.length) overview.push(["Initial causes", evidenceText(view.causes)]);

  const events = view.events.map(event => {
    const kind = eventNames[event.kind] ?? words(event.kind);
    const task = event.element?.task;
    return { ...event, type: "event", name: task == null ? kind : `${kind} · ${taskText(task)}` };
  });
  const captures = (view.tables_at.value ?? []).map(capture => ({
    ...capture, type: "capture", name: capture.table ?? words(capture.status),
  }));
  const marks = [...events, ...captures];
  const plot = element("div", { class: "timeline-chart" });
  const intervals = element("div");
  const evidence = element("div", { class: "timeline-event-detail", "aria-live": "polite" });
  const compact = window.matchMedia("(max-width: 540px)");
  const buttons = [];
  const start = view.covered[0];
  const { horizon } = view;
  const inWindow = instant => order(start, instant) <= 0 && order(instant, horizon) <= 0;
  let activeMark;
  let moment;
  let load;
  let drawn;

  // A mark outside the run's window shows its evidence and leaves the moment where it is.
  function activate(index) {
    const { instant } = marks[index];
    if (inWindow(instant)) setInstant(instant, index);
    else showMark(index);
  }

  function showMark(index) {
    chart.querySelectorAll("[data-mark]").forEach(node => node.classList.toggle("is-selected", node.dataset.mark === String(index)));
    if (activeMark === index) return;
    buttons[activeMark]?.setAttribute("aria-pressed", "false");
    activeMark = index;
    if (index === null) {
      evidence.replaceChildren(element("p", {}, "No event or capture at the selected moment."));
      return;
    }
    buttons[index].setAttribute("aria-pressed", "true");
    const mark = marks[index];
    if (mark.type === "event") {
      evidence.replaceChildren(...eventDetails(mark));
    } else {
      evidence.replaceChildren(element("p", { class: "timeline-event-title" },
        `Forwarding capture · ${exactText(mark.instant)}`),
      facts([["Status", words(mark.status)], ["Table", mark.table ?? "Unavailable"]]),
      mark.reason == null ? "" : reasonDetails(mark.reason));
    }
  }
  const markRows = marks.map(({ instant, name, type, status }, index) => {
    const button = element("button", {
      type: "button", class: "action", "aria-pressed": "false", "data-evidence": index,
    }, name, element("span", { class: "visually-hidden" }, ` at ${exactText(instant)}`));
    buttons.push(button);
    return type === "capture" ? [exactText(instant), button, words(status)] : [exactText(instant), button];
  });
  const eventList = element("div", { class: "timeline-events" },
    element("h2", {}, "Events and captures"), evidence,
    events.length ? table("Events", ["Time", "Event"], markRows.slice(0, events.length))
      : element("p", {}, "No events were recorded."),
    element("h3", {}, "Forwarding captures"),
    captures.length ? table("Forwarding captures", ["Time", "Capture", "Status"], markRows.slice(events.length))
      : element("p", {}, readingMessage(view.tables_at, "No captures were recorded.")));
  eventList.addEventListener("click", event => {
    const button = event.target.closest("[data-evidence]");
    if (button) activate(Number(button.dataset.evidence));
  }, { signal });

  const byLeaf = new Map();
  for (const row of view.delivery.value ?? []) {
    const key = JSON.stringify([row.demand, row.expansion]);
    if (!byLeaf.has(key)) byLeaf.set(key, []);
    byLeaf.get(key).push(row);
  }
  // A registered leaf without any delivery row has a gap over its whole coverage.
  const gapsByLeaf = new Map();
  for (const gap of view.delivery.gaps ?? []) {
    const key = JSON.stringify([gap.demand, gap.expansion]);
    if (!gapsByLeaf.has(key)) gapsByLeaf.set(key, []);
    gapsByLeaf.get(key).push(gap);
    if (!byLeaf.has(key)) byLeaf.set(key, []);
  }
  const leaf = element("select");
  for (const key of byLeaf.keys()) {
    const [demand, expansion] = JSON.parse(key);
    leaf.append(element("option", { value: key }, `${demand} · expansion ${expansion}`));
  }
  const observation = element("p", { class: "focus-timeline-reading" });
  let marker;
  let initial = events.find(({ instant }) => inWindow(instant))?.instant ?? start;
  if (confirmed) {
    const { selection, comparison } = confirmed;
    const key = JSON.stringify([selection.flow.demand, selection.flow.expansion]);
    const sample = byLeaf.get(key)?.find(row => row.interval.every((value, index) =>
      value.exact === comparison.sample[index].exact && value.unit === comparison.sample[index].unit));
    initial = parseInstant(...selection.time.instant.split(" "));
    if (sample) {
      leaf.value = key;
      marker = { key, sample: sample.interval, instant: initial };
    } else {
      observation.textContent = "The confirmed observation is absent from the returned delivery intervals.";
    }
  } else if (place.fromCaseView) {
    // The demand of the static case is only a starting choice here; nothing says that the two match.
    const flow = link?.flow;
    const key = [...byLeaf.keys()].find(item => {
      const [demand, expansion] = JSON.parse(item);
      return demand === flow?.demand && (flow.expansion == null || flow.expansion === expansion);
    });
    if (key) leaf.value = key;
    observation.textContent = `Opened from Case without a confirmed comparison. Showing ${runName}. ` +
      "It is not matched to the static case; choose another time run above if you need one.";
  }

  function deliveryAt(at) {
    return (byLeaf.get(leaf.value) ?? []).find(({ interval }) => holds(interval, at));
  }

  function noDelivery() {
    if (view.delivery.status !== "observed") return `Delivery · ${readingMessage(view.delivery)}.`;
    if (!byLeaf.size) return "No delivery intervals were recorded.";
    return holds(view.covered, moment) ? `No delivery row was recorded at ${amountText(moment)}. This is not a zero rate.`
      : outsideText(view, moment);
  }

  function showDelivery() {
    const row = deliveryAt(moment);
    drawn.show(moment, row?.interval);
    deliveryReading.replaceChildren(row ? readingList([["Delivered", amountText(row.delivered)], ["Offered", amountText(row.offered)],
      ["Loss", lossText(row.loss) || "None"], ["In effect", periodText(row.interval)]]) : element("p", {}, noDelivery()));
    if (!leaf.value) {
      demandReading.replaceChildren(noDelivery());
      return;
    }
    demandReading.replaceChildren(element("strong", {}, `Demand ${leaf.selectedOptions[0].textContent} at this moment: `),
      !row ? noDelivery() : `${amountText(row.delivered)} delivered of ${amountText(row.offered)} offered. ${row.loss.length
        ? `Lost ${lossText(row.loss)}. This is the demand's loss, not the loss of this link.` : "No loss."}`);
  }

  function showLeaf() {
    const rows = byLeaf.get(leaf.value) ?? [];
    const gaps = gapsByLeaf.get(leaf.value) ?? [];
    drawn = timelinePlot(view, rows, gaps, marks.map(({ name, instant, type }, index) =>
      ({ name, instant, kind: type, index })), compact.matches);
    plot.replaceChildren(drawn.node);
    intervals.replaceChildren(element("h3", {}, "Delivery intervals"),
      intervalTable(rows, view.delivery, marker?.key === leaf.value ? marker.sample : undefined, setInstant), gapNote(gaps));
    if (moment) {
      showMoment();
      showMark(activeMark);
    }
  }

  // Every boundary the shown view has, for the previous and next change.
  function changes() {
    const rows = place.shown === "load" ? load.boundaries() : (byLeaf.get(leaf.value) ?? []).flatMap(({ interval }) => interval);
    return [start, ...events.map(({ instant }) => instant), ...rows].filter(inWindow).sort(order);
  }

  function showMoment() {
    field.value = amountText(moment, false);
    field.removeAttribute("aria-invalid");
    momentError.textContent = "";
    if (grid) slider.value = String(grid.index(moment));
    showDelivery();
    load.show(moment);
    const row = deliveryAt(moment);
    slider.setAttribute("aria-valuetext", [amountText(moment), ...(place.shown === "load" ? load.spoken()
      : [row ? `Delivered ${amountText(row.delivered)} of ${amountText(row.offered)}` : noDelivery()])].join(". "));
    if (marker) {
      observation.textContent = marker.key !== leaf.value ? ""
        : `${order(moment, marker.instant) ? "Confirmed observation" : "Selected instant"} ${instantText(marker.instant)}` +
          ` · Recorded interval ${timeRange(marker.sample)}`;
    }
    const known = changes();
    previous.setAttribute("aria-disabled", String(!known.some(item => order(item, moment) < 0)));
    next.setAttribute("aria-disabled", String(!known.some(item => order(item, moment) > 0)));
  }

  function setInstant(instant, index = null) {
    moment = instant;
    showMoment();
    const at = mark => order(mark.instant, moment) === 0;
    const found = marks.findIndex(at);
    showMark(index ?? (marks[activeMark] && at(marks[activeMark]) ? activeMark : found < 0 ? null : found));
  }

  function show(name) {
    place.shown = name;
    const loads = name === "load";
    for (const [id, button] of tabs) button.setAttribute("aria-pressed", String(id === name));
    title.textContent = loads ? "Link load over time" : "Delivery over time";
    for (const node of [delivery, leafField]) node.hidden = loads;
    for (const node of [load.root, load.pick, demandReading]) node.hidden = !loads;
    if (loads) load.open();
    if (moment) showMoment();
  }

  const title = element("h2", {});
  const tabs = new Map([["delivery", "Delivery"], ["load", "Link load"]].map(([id, name]) => {
    const button = element("button", { type: "button", class: "action" }, name);
    button.addEventListener("click", () => show(id), { signal });
    return [id, button];
  }));
  const grid = momentGrid(horizon);
  const field = element("input", { type: "text", inputmode: "decimal", maxlength: 100, autocomplete: "off", "aria-describedby": "timeline-moment-error" });
  const momentError = element("p", { id: "timeline-moment-error", class: "timeline-moment-error", role: "status" });
  const slider = element("input", { type: "range", min: 0, max: grid?.count ?? 0, step: 1, "aria-label": "Selected moment" });
  slider.hidden = !grid;
  const step = (name, find) => {
    const button = element("button", { type: "button", class: "action" }, name);
    button.addEventListener("click", () => {
      const instant = find(changes());
      if (instant) setInstant(instant);
    }, { signal });
    return button;
  };
  const previous = step("Previous change", known => known.findLast(item => order(item, moment) < 0));
  const next = step("Next change", known => known.find(item => order(item, moment) > 0));
  field.addEventListener("change", () => {
    const instant = parseInstant(field.value, horizon.unit);
    if (instant && inWindow(instant)) setInstant(instant);
    else {
      field.setAttribute("aria-invalid", "true");
      momentError.textContent = `Enter a time from 0 to ${amountText(horizon)}, such as 1.1 or 11/10. ` +
        `The moment is still ${amountText(moment)}.`;
    }
  }, { signal });
  slider.addEventListener("input", () => setInstant(grid.at(Number(slider.value))), { signal });

  const leafField = element("label", { class: "field-label" }, "Demand expansion", leaf);
  if (!byLeaf.size) leafField.replaceChildren();
  const deliveryReading = element("div", { class: "timeline-delivery-reading" });
  const demandReading = element("p", { class: "timeline-demand" });
  const delivery = element("div", {}, deliveryReading,
    element("ul", { class: "timeline-key", "aria-label": "Plot legend" },
      ...[["offered", "Offered"], ["delivered", "Delivered"], ["loss", "Recorded loss"],
        ["uncovered", "Uncovered or not recorded"],
        ...(view.convergence == null ? [] : [["stable", "Certified stable start"]])].map(([key, name]) =>
        element("li", {}, element("span", { class: `timeline-key--${key}`, "aria-hidden": "true" }), name))),
    plot, intervals);
  load = mountLoad({ view, signal, place, read, setInstant,
    events: marks.flatMap(({ type, instant, name }, index) => type === "event" && inWindow(instant) ? [{ instant, name, index }] : []),
    // Redrawn plots have new marks.
    onChange() { if (load && moment) { showMoment(); showMark(activeMark); } } });
  const chart = element("section", { class: "timeline-graph", "aria-label": "Time graph" }, title,
    element("div", { class: "timeline-graph-top" },
      element("div", { class: "timeline-switch", role: "group", "aria-label": "Show" }, ...tabs.values()), leafField, load.pick),
    element("div", { class: "timeline-moment" },
      element("div", { class: "timeline-moment-row" },
        element("label", { class: "field-label" }, "Moment", field, horizon.unit), previous, next),
      momentError, slider, demandReading),
    delivery, load.root);
  chart.addEventListener("click", event => {
    const mark = event.target.closest("[data-mark]");
    if (mark) activate(Number(mark.dataset.mark));
  }, { signal });
  followPointer(plot, ".timeline-plot", event => pointAt(drawn.share(event)), signal);
  followPointer(load.root, ".timeline-load-plot", event => pointAt(load.share(event)), signal);
  function pointAt(share) {
    if (!Number.isFinite(share) || !grid) return;
    slider.focus({ preventScroll: true });
    setInstant(grid.at(Math.round(Math.min(1, Math.max(0, share)) * horizon.approx / grid.step)));
  }
  leaf.addEventListener("change", showLeaf, { signal });
  compact.addEventListener("change", showLeaf, { signal });
  showLeaf();
  show(place.shown);
  setInstant(inWindow(initial) ? initial : start);

  const summary = element("div", { class: "timeline-study" },
    element("h3", {}, "Study summary"),
    facts([["Worst loss", exactText(study.worst_loss)], ["Weighted loss", exactText(study.weighted_loss)],
      ...(study.largest_convergence == null ? [] : [["Largest stable start", instantText(study.largest_convergence)]])]));
  return element("div", {},
    observation, facts(overview), view.reason == null ? "" : reasonDetails(view.reason),
    element("div", { class: "timeline-workbench" }, chart, eventList), summary);
}

function choices(select, entries, value, placeholder) {
  const options = entries.map(([key, name]) => element("option", { value: key }, name));
  if (value == null) options.unshift(element("option", { value: "", disabled: "" }, placeholder));
  select.replaceChildren(...options);
  select.value = value ?? "";
  select.disabled = !entries.length;
}

export function mount(root, context) {
  const { signal } = context;
  root.classList.add("timeline-view");
  const row = element("select");
  const question = element("select");
  const study = element("select");
  const run = element("select");
  const back = element("button", { class: "action", type: "button", hidden: "" }, "Back to case");
  back.addEventListener("click", () => {
    const caseLink = context.selection.caseLink;
    if (caseLink && context.isCaseOpening(caseLink.record)) context.navigate("cases", {
      caseLink, time: null, case: caseLink.selection, question: caseLink.selection.ref.question,
      object: caseLink.object,
    });
  }, { signal });
  const result = element("div", { class: "timeline-result", tabindex: "-1" });
  root.replaceChildren(element("h1", {}, "Timeline"), back,
    element("div", { class: "timeline-selectors" },
      element("label", { class: "field-label" }, "Run record", row),
      element("label", { class: "field-label" }, "Question", question),
      element("label", { class: "field-label" }, "Study", study),
      element("label", { class: "field-label" }, "Time run", run)), result);

  let project;
  let rowId = null;
  let revoked = false;
  let detail;
  let rowRequest;
  let timeRequest;
  let activeTime;
  // The choices that outlive one time run. A link of another run waits as `candidate` until that run's list has it.
  const origin = context.selection.caseLink;
  const place = { shown: origin?.line?.open ? "load" : "delivery", line: origin?.line?.direction ?? null, candidate: null,
    fromCase: origin?.line ?? null, fromCaseView: Boolean(origin), intervalsOpen: false };

  function leaveCase() {
    Object.assign(place, { candidate: place.line ?? place.candidate, line: null, fromCase: null, fromCaseView: false });
  }

  function forgetLinks() {
    Object.assign(place, { candidate: null, line: null, fromCase: null, fromCaseView: false });
  }

  function clearTime() {
    timeRequest?.abort();
    activeTime = null;
  }

  function message(text, issues) {
    result.replaceChildren(element("p", {}, text), issueDetails(issues));
  }

  function requestFailure(error, retry) {
    const button = error.openingLost ? "" : element("button", { class: "action", type: "button" }, "Try again");
    if (button) button.addEventListener("click", () => { result.focus(); retry(); }, { once: true, signal });
    result.replaceChildren(element("div", { role: "alert" }, element("p", {}, error.message),
      issueDetails(error.issues)), button);
    context.status("Timeline unavailable", { error: true });
  }

  async function showTime(selection) {
    const link = selection.caseLink;
    const questions = detail?.questions.filter(item => item.type === "loss_over_time") ?? [];
    const outcome = questions.find(item => item.name === selection.question)
      ?? (!selection.time ? questions[0] : null);
    const studies = outcome?.time_studies.filter(item => item.runs.length) ?? [];
    const time = selection.time ?? outcome?.shown_run;
    const selectedStudy = studies.find(item => item.study_index === time?.study_index);
    const runs = selectedStudy?.runs ?? [];
    const selectedRun = runs.find(item => item.ref.run_index === time.run_index);
    choices(question, questions.map(item => [item.name, item.name]), outcome?.name, "Choose a time question");
    choices(study, studies.map(item => [item.study_index,
      [`Study ${item.study_index + 1}`, item.name].filter(Boolean).join(" · ")]),
    selectedStudy?.study_index, "Choose a study");
    choices(run, runs.map(({ ref }) => [ref.run_index,
      [`Run ${ref.run_index + 1}`, `case ${ref.index}`, ref.control ? "control" : null,
        ref.occurrence == null ? null : `occurrence ${ref.occurrence}`].filter(Boolean).join(" · ")]),
    selectedRun?.ref.run_index, "Choose a time run");
    if (!selectedRun) {
      clearTime();
      context.status("");
      message(outcome?.reason ?? detail?.reason ?? (selection.time ? "The selected time run is unavailable."
        : "No time run was recorded for this selection."), outcome?.issues ?? detail?.issues);
      return;
    }
    const { study_index, run_index } = selectedRun.ref;
    const key = JSON.stringify([outcome.name, study_index, run_index]);
    if (activeTime === key) return;
    clearTime();
    activeTime = key;
    const current = new AbortController();
    timeRequest = current;
    context.status("Opening time run…");
    message("Opening time run…");
    try {
      const request = { row_id: rowId, question: outcome.name, study_index, run_index };
      const opening = detail;
      const read = async (options, readSignal) => {
        const view = await context.request("/time", { ...request, ...options }, { signal: readSignal, opening });
        if (view.ref.question !== outcome.name || view.ref.study_index !== study_index || view.ref.run_index !== run_index) {
          throw new Error("The returned time run has a different identity.");
        }
        return view;
      };
      const view = await read({}, current.signal);
      result.replaceChildren(timelineView(view, selectedStudy, current.signal, {
        confirmed: selection.time && selection.time === link?.time ? link.confirmed : undefined,
        link, place, read, runName: [study, run].map(field => field.selectedOptions[0].textContent).join(" · "),
      }));
      context.status("");
    } catch (error) {
      if (signal.aborted || current.signal.aborted) return;
      requestFailure(error, () => { clearTime(); showTime(context.selection); });
    }
  }

  async function update(selection, retry = false) {
    back.hidden = !selection.caseLink;
    const next = context.project;
    const rows = next?.rows ?? [];
    const selected = rows.find(item => item.id === selection.row);
    choices(row, rows.map(item => [item.id, item.name]), selected?.id, "Choose a run record");
    const sameOpening = rowId === selected?.id;
    if (revoked && sameOpening) return;
    if (!retry && sameOpening && (project === next || detail && recordKey(detail) === recordKey(selected))) {
      project = next;
      if (detail) showTime(selection);
      return;
    }
    project = next;
    rowId = selected?.id;
    revoked = false;
    if (!selection.caseLink) forgetLinks();
    rowRequest?.abort();
    clearTime();
    detail = null;
    for (const field of [question, study, run]) choices(field, [], null, "Unavailable");
    if (!selected) {
      message(rows.length ? "Choose a checked run record to see its time evidence." : "No checked run records are open.");
      context.status("");
      return;
    }
    const current = new AbortController();
    rowRequest = current;
    message("Opening run record…");
    context.status("Opening run record…");
    try {
      const link = selection.caseLink;
      const opened = await context.request(`/rows/${encodeURIComponent(rowId)}`, undefined,
        { signal: current.signal, opening: link?.record });
      if (link && recordKey(opened) !== recordKey(link.record)) throw new Error("The run changed. Reopen it from Project.");
      detail = opened;
      showTime(context.selection);
    } catch (error) {
      if (signal.aborted || current.signal.aborted) return;
      revoked = Boolean(error.openingLost);
      requestFailure(error, () => update(context.selection, true));
    }
  }

  row.addEventListener("change", () => context.choose({
    row: row.value, question: null, case: null, time: null, object: null,
  }), { signal });
  question.addEventListener("change", () => {
    leaveCase();
    context.choose({ question: question.value, case: null, time: null, object: null });
  }, { signal });
  study.addEventListener("change", () => {
    leaveCase();
    const outcome = detail.questions.find(item => item.name === question.value);
    const selected = outcome.time_studies.find(item => String(item.study_index) === study.value);
    context.choose({ question: question.value, case: null, object: null, time: selected.shown_run });
  }, { signal });
  run.addEventListener("change", () => {
    leaveCase();
    context.choose({ question: question.value, case: null, object: null, time: {
      study_index: Number(study.value), run_index: Number(run.value),
    } });
  }, { signal });
  // A replaced project opens its selection afresh, even when the row id is the same.
  context.on("project", () => { rowId = null; });
  context.onSelectionChange(update);
  context.onRecordLost(error => {
    const active = document.activeElement;
    const moveFocus = [back, question, study, run].includes(active) || result.contains(active);
    revoked = true;
    forgetLinks();
    rowRequest?.abort();
    clearTime();
    detail = null;
    back.hidden = true;
    for (const field of [question, study, run]) choices(field, [], null, "Unavailable");
    message(error.message, error.issues);
    if (moveFocus) result.focus();
    context.status("Run no longer available", { error: true });
  });
  update(context.selection);
  return () => { rowRequest?.abort(); clearTime(); };
}
