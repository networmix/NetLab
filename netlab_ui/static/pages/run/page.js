// The checked run at the project-relative address shared with Case.
import { chooser, exactText } from "../../dom.js";
import { isLong, momentText, nameText, percent, quantityReadingTexts, quantityText, readableQuantities, readableReadingFormatter, scaleReading, timeText, tooltipQuantityText, unitText } from "../../quantity.js";
import { notRecorded } from "../../metrics/text.js";
import { metric } from "../../metrics/metric.js";
import { greatest, lacking, lackingTip } from "../../metrics/reading.js";
import { button, element, input, placesOf, readingPlace, replaceParts, segmented } from "../../frame/controls.js";
import { recordNotice, recordStatus } from "../../frame/record.js";
import { readAddress } from "../../frame/address.js";
import { tabs, upLink, without } from "../../frame/tabs.js";
import { tip } from "../../frame/tips.js";
import { readingEnds, whileReading } from "../../frame/visit.js";
import { resultOverlays } from "../../map/layers.js";
import { createMap } from "../../map/map.js";
import { recordNetworkOf } from "../../map/network.js";
import { eventFields, gateFields } from "../case/timeline.js";
import { nameSavedFiles, savedFileLabels } from "../results/labels.js";
import { comparePicker } from "../study/compare-picker.js";
import { runAbove } from "../study/run-of.js";
import { lossChart, lossLegend, timeOnAxis } from "./chart.js";
import { text } from "./text.js";

const sections = Object.entries(text.tabs).map(([id, label]) => ({ id, label }));
const stateNote = (shown, explanation) => explanation ? tip(element("span", {}, shown), explanation) : shown;
const gapNote = reason => stateNote(reason?.state, reason?.message);
const reading = (amount, shown, missing = notRecorded) => amount
  ? element("span", { title: tooltipQuantityText(amount) }, shown) : missing;
const combinedText = (combined, shown, { largest = false } = {}) => {
  const { value, bound } = combined;
  const said = !value ? lacking(combined) : bound === "at_least" ? text.atLeast(shown) : bound === "at_most" ? text.upTo(shown) : largest ? greatest(shown, value.approx) : shown;
  const [explanation, options] = lackingTip(combined);
  const number = reading(value, said, said);
  return explanation || options.lines?.length ? tip(element("span", {}, number), explanation, options) : number;
};
const precise = (label, ...args) => value(label, reading(...args));
const value = (label, amount, explanation) => element("div", { role: "group", "aria-label": label },
  element("dt", {}, stateNote(label, explanation)), element("dd", { role: "status" }, amount));
const span = (bounds, clock) => bounds.map(one => clock(one, bounds)).join(" – ");
const exactly = bounds => bounds.map(momentText).join(" – ");
/** Moments as the clock of the run has them, with the exact ones in a tooltip. */
const moments = (bounds, clock, rest = "") => element("span", { title: exactly(bounds) }, `${span(bounds, clock)}${rest}`);
const timeWithReading = (bounds, clock) => {
  const shown = span(bounds, clock), source = exactly(bounds);
  return shown === source ? shown : `${shown} (${source})`;
};
function duration(amount, short) {
  if (!isLong(amount)) return short;
  const minute = amount.unit === "ms" ? 60000 : 60;
  const approx = minute * Math.round(amount.approx / minute);
  return timeText({ ...amount, approx, exact: `${approx}/1` });
}
const query = value => value == null || !/^\d+$/.test(value) ? value : Number(value);
/** The name of a run, as in the list of the results. */
const titleOf = ({ index, draw, control, name }) => control ? name ?? text.noFailureRun
  : draw ? text.drawn(index, draw.number === null ? text.mean : text.draw(draw.number)) : text.title(index);
const serial = value => JSON.stringify(value);

/** The list that this run belongs to: that of the page that opened it, when the address says so, or else the results. */
const list = (state, owner) => (state.above && readAddress(state.above)) || { page: "results", state: { record: state.record, ...owner, list: 1 } };
function toList(app, state, owner) {
  const found = list(state, owner);
  return upLink(app, found, found.page === "study" && found.state.tab === "cases" ? text.cases : text.opener[found.page] ?? text.back);
}
export const up = (state, owner) => state.from || state.to || state.at || state.participant || state.node
  ? { page: "run", state: without(state, "from", "to", "at", "participant", "participant_by", "offset", "breakdown_offset", "node") }
  : list(state, owner);

function disclosure(key, label, content, closeLabel = label) {
  const toggle = button(label, () => { fold.open = !fold.open; }, { class: "quiet", "data-focus": key });
  const fold = element("div", { "data-fold": key }, toggle, content);
  Object.defineProperty(fold, "open", {
    get: () => !content.hidden,
    set: open => {
      content.hidden = !open;
      toggle.textContent = open ? closeLabel : label;
      toggle.setAttribute("aria-expanded", String(open));
    },
  });
  fold.open = false;
  return fold;
}

function grid(label, headers, rows, current = -1) {
  return element("div", { class: "run-scroll", tabindex: "0", "aria-label": label },
    element("table", { class: "rows", "aria-label": label }, element("thead", {}, element("tr", {},
      ...headers.map(label => typeof label === "string" ? element("th", { scope: "col" }, label) : label))),
    element("tbody", {}, ...rows.map((cells, index) => element("tr", { "aria-current": index === current ? "time" : null }, ...cells)))));
}

function pages(app, state, window, field) {
  const label = (name, offset) => offset == null ? "" : element("a", {
    href: app.href("run", { ...state, [field]: offset }),
  }, name);
  return window.previous == null && window.next == null ? "" : element("nav", { class: "run-pages", "aria-label": text.pages },
    label(text.previous, window.previous), label(text.next, window.next));
}

function eventTable(app, state, data, clock, showVolumeReadings) {
  const { events, instant, traffic_saved: saved, covered: [begin] } = data;
  const current = events.rows.findIndex(row => row.index === instant?.period);
  const peaks = events.convergence && saved ? events.rows.map(row =>
    quantityReadingTexts([row.peak_during_reading, row.peak_after_reading], { display: "percent" })) : [];
  const durations = events.convergence ? quantityReadingTexts(events.rows.map(row => {
    const reading = row.duration_reading;
    return reading.value?.unit === "s" ? scaleReading(reading, 3, "ms") : reading;
  })) : [];
  const volumes = saved ? showVolumeReadings(events.rows.map(row => row.lost_reading)) : [];
  const cell = (item, shown, className = "number", missing = notRecorded) => element("td", {
    class: className, title: item && tooltipQuantityText(item),
  }, item == null ? missing : shown);
  const { record, question, study, run, from, to, revision, by, participant, participant_by } = state;
  const caseAddress = { record, question, study, run, from, to, revision, by, participant, participant_by, order: state.order, run_above: state.above };
  const open = ([first, ...others]) => {
    if (!first) return "";
    const group = [first, ...others];
    const times = group.map(one => one.at);
    const lines = group.map(event => [clock(event.at, times), event.description]);
    const link = event => element("a", {
      href: app.href("case", { ...caseAddress, event: event.at.exact }),
      class: `run-event-link${event.at.exact === instant?.at.exact ? " run-at" : ""}`,
    }, eventFields(event, event.label));
    if (!others.length && !first.display) return tip(link(first), null, { lines });
    return element("div", { class: "run-event-group" },
      tip(link(first), null, { lines, tapFirst: true, scroll: true }),
      others.length ? element("details", { "data-fold": `run-events-${first.at.exact}` },
        element("summary", { "aria-label": text.omitted(others.length), "data-focus": `run-events-${first.at.exact}` }, `+${others.length}`),
        element("ul", { class: "run-items" }, ...others.map(event => element("li", {},
          tip(link(event), event.description, { tapFirst: true }))))) : "");
  };
  const rows = events.rows.map((row, index) => [
    element("td", {}, !row.events.length && row.start.exact === begin.exact ? text.start : open(row.events)),
    element("td", {},
      tip(element("a", { class: "run-event-time",
        href: app.href("run", { ...state, from: row.start.exact, to: row.end.exact, offset: null, breakdown_offset: null }) }, clock(row.start)),
        exactly([row.start, row.end]), { tapFirst: true }),
      index === current ? element("div", { class: "run-at", title: momentText(instant.at) }, text.at(clock(instant.at))) : ""),
    ...events.convergence && saved ? [
      element("td", { class: "number" }, combinedText(row.peak_during_reading, peaks[index][0])),
      element("td", { class: "number run-after" }, combinedText(row.peak_after_reading, peaks[index][1])),
    ] : [],
    ...events.convergence ? [element("td", { class: "number" }, combinedText(row.duration_reading, durations[index]))] : [],
    ...saved ? [element("td", { class: "number" }, combinedText(row.lost_reading, volumes[index]))] : [],
  ]);
  const head = (order, label) => {
    if (!events.convergence) return label;
    const active = order === (state.order ?? "loss"), ascending = order === "time";
    return element("th", { scope: "col", class: order === "after" ? "run-after" : order === "convergence" ? "run-convergence" : null,
      "aria-sort": active ? ascending ? "ascending" : "descending" : null },
      button(element("span", {}, label, active ? element("span", { "aria-hidden": "true" }, ascending ? " ↑" : " ↓") : ""),
        () => app.move({ order, offset: null }), { class: "run-event-sort", "data-action": `run-sort-${order}` }));
  };
  return element("section", { class: "run-events" },
    element("h2", {}, text.periods(events.count, events.convergence_periods ?? events.total, events.convergence)),
    rows.length ? grid(text.eventTable, [text.event, head("time", text.time),
      ...events.convergence && saved ? [head("during", text.during), head("after", text.after)] : [],
      ...events.convergence ? [head("convergence", text.withUnit(text.convergence, "ms"))] : [], ...saved ? [head("loss", text.lost)] : []], rows, current) : "",
    events.ended.length ? element("section", { "aria-label": text.atEnd },
      element("h3", {}, text.atEnd), element("ul", { class: "run-items" },
        ...events.ended.map(event => element("li", { title: momentText(event.at) },
          event.display ? tip(eventFields(event), event.description) : event.label)))) : "",
    pages(app, state, events, "offset"));
}

const bars = (bands, type, reason, clock) => element("div", { class: "run-lane", "data-reason": reason, "aria-hidden": "true" },
  ...bands.map(band => {
    const item = element("span", { class: "run-band", "data-kind": type ?? band.kind,
      title: band.text ? `${timeWithReading([band.start, band.stop], clock)} · ${band.text}` : exactly([band.start, band.end]) });
    item.style.left = `${100 * band.left.approx}%`;
    item.style.width = `${100 * (band.right.approx - band.left.approx)}%`;
    return item;
  }));

function breakdownChoice(app, { by, options, participant_by }, exportLoss) {
  return element("div", { class: "run-breakdown-choice" }, element("span", {}, text.groupLoss),
    segmented(text.groupLoss, options.map(key => ({ id: key, label: text.breakdown[key] })), by,
      by => app.move({ by, participant_by, breakdown_offset: null, offset: null })),
    exportLoss ? button(text.exportLoss, exportLoss, { class: "quiet" }) : "");
}

function lossBreakdown(app, state, data, showVolume) {
  const { by, rows, unknown, unknown_bgp: unknownBgp, no_failure: noFailure, participant, participant_by, participant_label, recovery_saved: recoverySaved } = data;
  const unknownReason = [
    unknownBgp && text.unknownBgp,
    unknownBgp?.exact !== unknown?.exact && (recoverySaved ? text.unknownRecovery : text.unknownUnrecorded),
  ].filter(Boolean).join(" ");
  const groupName = text.breakdown[by];
  const failures = by === "element", works = by === "operation";
  const layout = failures ? "failures" : works ? "works" : "";
  const allTraffic = participant_by === undefined ? "" : `${text.wholeSelection} · `;
  const clear = without(state, "participant", "participant_by", "offset", "breakdown_offset");
  const durations = readableQuantities(rows.map(row => row.down_time));
  const figures = rows.map((row, index) => {
    const key = serial(row.key), selected = by === participant_by && key === serial(participant);
    const chose = { ...state, participant_by: by, participant: key, offset: null, breakdown_offset: null };
    const name = row.label ?? nameText(row.key);
    const reading = (label, item, shown, className) =>
      element("span", { class: className, title: item && tooltipQuantityText(item), "aria-label": `${label}: ${shown}` }, shown);
    return element("li", {},
      element("a", { class: "run-participant", href: app.href("run", selected ? clear : chose),
        "aria-current": selected ? "true" : null, "aria-label": name },
        element("span", { class: "run-participant-name", title: nameText(row.key) }, name),
        ...failures ? [bars(row.bands, "failed"),
          reading(text.breakdown.element, null, row.failures, "run-extra-reading"),
          reading(text.downTime, row.down_time, duration(row.down_time, durations[index]), "run-extra-reading")] : [],
        failures || works ? reading(text.alone, row.alone, row.alone == null ? notRecorded : showVolume(row.alone)) : "",
        reading(failures || works ? text.lostDuring : text.lost, row.lost, row.lost == null ? notRecorded : showVolume(row.lost), "run-participant-lost")));
  });
  const list = rows => element("ul", { class: `run-participants ${layout}` }, ...rows);
  return element("section", { class: "run-breakdown", "aria-label": text.groupLoss },
    figures.length ? element("div", { class: `run-roster ${layout}` },
      element("div", { class: "run-participant run-participant-head", "aria-hidden": failures || works ? null : "true" }, element("span", {}, groupName),
        ...failures ? [element("span", { class: "run-lane" }), ...[text.breakdown.element, text.downTime]
          .map(label => element("span", { class: "run-extra-reading" }, label))] : [],
        failures || works ? element("span", {}, text.alone) : "",
        failures || works ? tip(element("span", {}, text.lostDuring), text.involvedLoss) : element("span", {}, text.lost)),
      list(figures.slice(0, 6)),
      figures.length > 6 ? disclosure("run-participants", text.more(figures.length - 6), list(figures.slice(6)), text.fewer) : "")
      : unknown?.approx > 0 ? "" : element("p", { class: "note" }, stateNote(text.noParticipantLoss, text.noParticipantLossHelp)),
    participant_by === undefined ? "" : element("p", {}, `${text.breakdown[participant_by]} · ${participant_label ?? nameText(participant)}`, " ",
      element("a", { href: app.href("run", clear) }, text.wholeSelection)),
    unknown?.approx > 0 ? element("p", { class: "note" }, allTraffic, stateNote(text.unknown, unknownReason), " ",
      element("span", { title: tooltipQuantityText(unknown) }, showVolume(unknown))) : "",
    noFailure?.approx > 0 ? element("p", { class: "note" }, allTraffic, stateNote(text.noFailureRun, text.noFailureHelp), " ", element("span", { title: tooltipQuantityText(noFailure) }, showVolume(noFailure))) : "",
    pages(app, state, data, "breakdown_offset"));
}

const trackMarks = {
  failed: { cause: "failed" },
  unhealthy: { cause: "failed" },
  work: { cause: "work" },
  service: { cause: "work" },
  down: { cause: "work", state: "down" },
  draining: { cause: "work", state: "drained" },
  drained: { cause: "health", state: "drained" },
  wait: { cause: "work", state: "wait" },
  held: { cause: "health", state: "wait" },
};
const trackCauses = { failed: text.failure, work: text.plannedWork, health: text.automation };
const trackStates = { down: text.down, drained: text.trafficMoved, wait: text.waiting, deadline: text.by };

const trackKey = (labels, shown, attribute, title) => {
  const keys = Object.entries(labels).filter(([kind]) => shown.has(kind));
  return keys.length ? element("div", { class: "key run-track-key", role: "group", "aria-label": title }, ...keys.map(([kind, label]) =>
    element("span", {}, element("i", { [attribute]: kind, "aria-hidden": "true" }), label))) : "";
};

function schedule(data, choose, clock, showVolume) {
  const { deadline } = data.chart;
  const { instant } = data;
  const points = data.chart.positions;
  const next = points.find(one => one.position.approx > instant?.position.approx);
  const previous = points.findLast(one => one.position.approx < instant?.position.approx);
  const move = (point, label, name) => button(label, () => choose(point.at.exact), {
    disabled: point ? null : "", "aria-label": name, "data-action": name,
  });
  const causes = new Set(), states = new Set();
  const tracks = data.tracks.map(({ name, bars: source }) => {
    const lanes = source.map(bar => {
      const kind = bar.draining ? "draining" : bar.kind;
      const { cause, state } = trackMarks[kind];
      causes.add(cause);
      if (state) states.add(state);
      return { ...bar, kind };
    });
    const readings = lanes.map(lane => element("li", {},
      button(`${span([lane.start, lane.stop], clock)} · ${lane.text}`, () => choose(lane.start.exact), { class: "quiet", title: exactly([lane.start, lane.stop]) })));
    const lines = Object.keys(trackCauses).map(cause => [cause, lanes.filter(lane => trackMarks[lane.kind].cause === cause)]);
    return element("div", { class: "run-track" },
      disclosure(`run-track-${name}`, name, element("ul", { class: "run-items" }, ...readings)),
      element("div", { class: "run-track-lanes" }, ...lines.filter(([, items]) => items.length)
        .map(([kind, items]) => bars(items, undefined, kind, clock))));
  });
  const selection = instant?.span_positions;
  const loss = instant?.span_loss;
  if (deadline) states.add("deadline");
  const lines = instant?.span ? [
    [text.interval, timeWithReading(instant.span, clock)],
    [text.time, timeWithReading([instant.at], clock)],
    ...loss?.lost ? [[text.lost, showVolume(loss.lost)]] : [],
    ...loss?.offered ? [[text.offeredVolume, readableQuantities([loss.offered])[0]]] : [],
    ...loss?.peak_share ? [[text.intervalPeak, `${percent(loss.peak_share)} · ${timeWithReading([loss.peak_at], clock)}`]] : [],
  ] : [];
  const band = selection ? element("div", { class: "run-interval", "aria-hidden": "true" }, element("span")) : "";
  if (band) {
    band.firstChild.style.left = `${100 * selection[0].approx}%`;
    band.firstChild.style.width = `${100 * (selection[1].approx - selection[0].approx)}%`;
  }
  const finish = deadline ? element("div", { class: "run-finish", "aria-hidden": "true" },
    element("span", { class: "run-deadline" })) : "";
  if (finish) finish.firstChild.style.left = `${100 * deadline.approx}%`;
  return {
    band, finish,
    tracks: element("section", { class: "run-tracks", "aria-label": text.schedule }, ...tracks),
    legend: causes.size || states.size ? element("div", { class: "run-track-legend" },
      trackKey(trackCauses, causes, "data-reason", text.trackCauses), trackKey(trackStates, states, "data-kind", text.trackStates)) : "",
    omitted: data.tracks_omitted ? element("p", { class: "note" }, text.omitted(data.tracks_omitted)) : "",
    navigation: instant?.span ? element("div", { class: "run-moment-nav" },
      move(previous, "‹", text.previousTime),
      tip(element("span", { class: "run-moment-reading", role: "status" },
        element("strong", {}, span(instant.span, clock)), " ",
        loss ? element("span", {}, `${text.share} `, loss.share == null ? loss.reason?.state ?? notRecorded : percent(loss.share),
          loss.lost == null ? "" : ` · ${text.momentInterval} · ${showVolume(loss.lost)}`) : ""),
      loss?.reason?.message, { lines }),
      move(next, "›", text.nextTime)) : "",
  };
}

function maintenance(app, state, work, showVolume, clock) {
  const { campaigns, tasks, finish } = work;
  const items = (entries, content) => element("ul", { class: "run-items" }, ...entries.map(entry =>
    element("li", {}, content(entry))));
  const amount = item => element("td", { class: "number", title: item && tooltipQuantityText(item) },
    item == null ? notRecorded : showVolume(item));
  const amounts = [element("th", { scope: "col", class: "number" }, stateNote(text.lostDuring, text.involvedLoss)),
    element("th", { scope: "col", class: "number" }, text.alone)];
  const waited = ({ start, end, label, fields, forecast, more }) => {
    const interval = moments([start, end], clock);
    const shown = forecast ? gateFields(forecast, more) : fields;
    return element("span", {}, interval, " · ", shown ? stateNote(shown.join(" · "), label) : label);
  };
  return element("section", { class: "run-work" },
    element("h2", {}, text.maintenanceForRun),
    element("dl", { class: "run-values" }, value(text.concurrent, work.max_concurrent, text.concurrentHelp),
      finish ? value(text.by, moments([finish.deadline], clock, ` · ${finish.status}`)) : "",
      finish?.end ? value(text.ended, moments([finish.end], clock)) : "",
      finish?.late?.approx > 0 ? value(text.late, timeText(finish.late)) : ""),
    ...campaigns.map(item => element("section", {},
      element("h3", {}, `${item.campaign} · ${item.outcome}`),
      item.end ? element("p", {}, `${text.ended} `, moments([item.end], clock)) : "",
      item.rollback.length ? element("p", {}, text.rollback(item.rollback.join(", "))) : "",
      items(item.stages, stage => element("div", {},
        element("strong", {}, `${text.stage(stage.index)} · `, stage.start ? moments([stage.start], clock) : text.pending),
        element("div", { class: "note" }, stage.gate ? stateNote(text.stageGate(stage.gate.done, timeText(stage.gate.hold)), text.stageGateHelp)
          : tip(element("span", {}, text.scheduled(clock(stage.scheduled))), momentText(stage.scheduled))))))),
    tasks.length ? grid(text.tabs.work, [text.plan, text.element, text.status, text.ended, ...amounts, text.phases, text.waits], tasks.map(task => [
      element("td", {}, element("span", { class: "run-work-name", title: task.plan }, task.plan)),
      element("td", {}, nameText(task.element)),
      element("td", {}, text.workStatus[task.status]), element("td", {}, task.end ? moments([task.end], clock) : "–"),
      amount(task.lost), amount(task.alone),
      element("td", {}, items(task.phases, phase => moments([phase.start, phase.end], clock, ` · ${phase.label}`))),
      element("td", {}, items(task.waits, waited)),
    ])) : "", pages(app, state, work, "work_offset"));
}

function range(data, zoom) {
  const from = input({ value: exactText(data.start, false), name: "from" });
  const to = input({ value: exactText(data.end, false), name: "to" });
  const form = element("form", { class: "run-range", "aria-label": text.range },
    element("label", {}, text.from, from), element("label", {}, text.to, to),
    element("button", { type: "submit" }, text.zoom));
  form.addEventListener("submit", event => {
    event.preventDefault();
    zoom(from.value.trim(), to.value.trim());
  });
  return form;
}

const wireName = ([name, a, b]) => serial([name, ...[a, b].sort()]);

function mapData(data, apply, showVolume) {
  const { element: failures = [], node: nodes = [] } = data.map_losses ?? {};
  const links = new Map(), ends = new Map(nodes.map(row => [row.key, row]));
  for (const row of failures) {
    if (row.key?.link === undefined) continue;
    links.set(row.key.ends ? wireName([row.key.link, ...row.key.ends]) : row.key.link, row);
  }
  const wireLoss = address => links.get(wireName(address)) ?? links.get(address[0]);
  const peak = data.chart.volume.approx;
  function strongest(keys, read) {
    let best;
    for (const key of keys) {
      const row = read(key);
      if (row && (!best || row.volume.approx > best.volume.approx)) best = row;
    }
    return best;
  }
  const measure = (keys, lookup, label) => {
    const row = strongest(keys, lookup);
    return row && { share: row.volume.approx / peak, label: `${label} · ${showVolume(row.volume)}` };
  };
  return {
    bundle: items => measure(items.map(one => one.wire), wireLoss, text.lostWhileDown),
    item: items => measure(items.map(one => one.id), name => ends.get(name), text.lost),
    choose(object) {
      if (!object) return apply(null, null);
      const { kind, address } = object;
      const wires = kind === "wire" ? [address] : kind === "wires" ? address : [];
      const names = kind === "node" ? [address] : kind === "nodes" ? address : [];
      const row = wires.length ? strongest(wires, wireLoss) : strongest(names, name => ends.get(name));
      if (row) {
        const by = wires.length ? "element" : "node";
        apply(by, by === data.breakdown?.participant_by && serial(row.key) === serial(data.breakdown?.participant) ? null : row.key);
      }
    },
  };
}

export function mount(host, app) {
  let map, network, focus, mapError, loaded, several = false;
  let checked, drawnAt = null, named = {};
  const places = placesOf(host);

  async function show(state, visit) {
    checked = null;
    const file = visit.record;
    const project = app.files?.signal;
    // An address without a revision can reopen the same checked file on a new place.
    const staying = drawnAt && (drawnAt.place === app.place || project && drawnAt.project === project &&
      drawnAt.file.id === file?.id && drawnAt.file.revision === file.revision);
    drawnAt = null;
    const place = staying ? readingPlace(host, visit.signal) : null;
    const detailsOpen = (staying ? host.querySelector(".run-details details")?.open : undefined) ?? (state.tab === "work");
    const back = toList(app, state);
    if (staying) places.read(); else places.clear();
    host.replaceChildren(back);
    if (!state.record) {
      host.append(element("p", { class: "empty" }, stateNote(text.none, text.noneHelp)));
      return;
    }
    const loading = element("p", { role: "status" }, text.loading);
    host.append(loading);
    place?.wait();
    const read = await visit(whileReading(visit, async () => {
      const notice = await visit(recordStatus(visit));
      if (notice?.empty) return { notice };
      // Measure the long-run plot before asking the API for one peak per column.
      const plotSize = element("div", { class: "run-plot" });
      const layout = element("div", { class: "run-layout", "aria-hidden": "true" },
        element("section", { class: `run-time run-history ${state.by && state.by !== "element" ? "" : "run-failure-axis"}` }, plotSize));
      host.append(layout);
      const width = Math.floor(plotSize.clientWidth);
      host.removeChild(layout);
      const request = {
        id: file.id, question: state.question, study: query(state.study), run: query(state.run),
        start: state.from, end: state.to, at: state.at, revision: file.revision, offset: query(state.offset), work_offset: query(state.work_offset),
        by: state.by, participant: state.participant, participant_by: state.participant_by, breakdown_offset: query(state.breakdown_offset),
        event_order: state.order ?? "loss",
        work_losses: state.tab === "work",
        pixels: width > 0 ? Math.min(width, 1200) : undefined,
      };
      const data = await visit.request("/screens/run", request);
      return { data, notice, request, width };
    }, reason => {
      place?.clear();
      readingEnds(loading, reason);
    }));
    if (!read) return;
    const { data, notice, request, width } = read;
    if (notice?.empty) {
      host.replaceChildren(back, recordNotice(app, notice));
      return;
    }
    if (data.question_notice) {
      const { name, status, messages } = data.question_notice;
      host.replaceChildren(back, recordNotice(app, notice), element("section", { class: "run-status-notice" },
        element("h3", {}, name), element("p", { role: "status" }, text.questionStatus[status]),
        messages.length ? element("ul", {}, ...messages.map(message => element("li", {}, message))) : ""));
      return;
    }
    if (!data.questions.length) {
      host.replaceChildren(back, notice ? recordNotice(app, notice) : element("p", { class: "empty" }, stateNote(text.noTimedRuns, text.noneHelp)));
      return;
    }
    const address = { record: state.record, question: data.question, study: data.study, run: data.run };
    checked = { state, list: data.list };
    several = data.runs.filter(one => !one.control).length > 1;
    const pinned = { ...state, ...address };
    const change = changes => app.move({ ...address, from: null, to: null, at: null, offset: null, work_offset: null,
      participant: null, participant_by: null, by: null, breakdown_offset: null, node: null, ...changes });
    const zoom = (from, to) => app.move({ ...address, from: from || null, to: to || null, at: null, offset: null,
      breakdown_offset: null });
    const choose = (at, keyboard = false) => app.move({ ...address, at, offset: null, keyboard: keyboard ? 1 : null });
    if (loaded?.id !== file.id || loaded.revision !== data.revision) {
      map?.destroy();
      map = network = mapError = undefined;
      loaded = { id: file.id, revision: data.revision };
    }
    const work = data.work.total || data.work.campaigns.length || data.work.finish;
    const shown = work && state.tab === "work";
    const choices = [
      data.studies.length > 1 ? chooser(text.study, "run-study",
        data.studies.map(item => [String(item.index), item.name || `${text.unnamed} ${item.index + 1}`]), String(data.study),
        study => change({ study, run: null })) : "",
      several ? chooser(text.whole, "run-number", data.runs.map(item => [String(item.index), titleOf(item)]),
        String(data.run), run => change({ run })) : "",
    ];
    const mapRoom = element("aside", { class: "run-map", "aria-label": text.lossMap });
    const isSchedule = data.variant === "schedule";
    const questions = data.record_questions.length > 1 ? segmented(text.question,
      data.record_questions.map(({ name }) => ({ id: name, label: name })), data.question, question => {
        if (question === data.question) return;
        app.open("results", { record: state.record, revision: data.revision, question });
      }) : "";
    const annotations = element("div", { class: "run-moment" });
    const axis = timeOnAxis(data, width < 550 ? 3 : 7);
    const clock = axis.text;
    const showBreakdown = data.breakdown && (!isSchedule || data.traffic_saved && data.breakdown.options.includes("operation"));
    const exportLoss = async event => {
      const control = event.currentTarget;
      control.disabled = true;
      try {
        const { name, content } = await visit(app.download("/screens/run", {
          ...request, question: data.question, study: data.study, run: data.run, by: data.breakdown.by,
          format: "csv",
        }, { signal: visit.signal }));
        const url = URL.createObjectURL(content);
        element("a", { href: url, download: name }).click();
        setTimeout(() => URL.revokeObjectURL(url), 60_000);
      } catch (error) {
        if (!visit.signal.aborted) app.say(error.message);
      } finally {
        control.disabled = false;
      }
    };
    const showVolumeReadings = readableReadingFormatter([data.lost, data.lost_reading?.value, data.excused_reading?.value, ...data.chart.causes.map(row => row.volume),
      ...data.events.rows.map(row => row.lost), data.breakdown?.unknown, data.breakdown?.no_failure,
      ...(data.breakdown?.rows.flatMap(row => [row.lost, row.alone]) ?? []),
      ...data.work.tasks.flatMap(task => [task.lost, task.alone])]);
    const showVolume = value => showVolumeReadings([{ value }])[0];
    const totalLost = showVolumeReadings([data.lost_reading])[0];
    const table = () => eventTable(app, pinned, data, clock, showVolumeReadings);
    const detail = element("div", { class: "run-details", tabindex: "-1" },
      data.scheduled ? element("details", { open: detailsOpen ? "" : null }, element("summary", {}, text.parts),
        work ? tabs(app, "run", sections, { label: text.parts }) : "",
        shown ? maintenance(app, pinned, data.work, showVolume, clock) : table()) : table());
    const share = data.chart.share;
    const zoomed = Boolean(state.from || state.to);
    const shareLabel = zoomed ? text.intervalShare : data.complete ? text.share : text.coveredShare;
    const listLink = toList(app, pinned, data.list);
    const lead = several || state.above ? listLink : "";
    const chart = lossChart(data, zoom, choose, axis, visit.signal);
    const course = isSchedule ? schedule(data, choose, clock, showVolume) : null;
    const timeWithLoss = data.traffic_saved ? data.chart.time_with_loss : null;
    const lossChoices = () => breakdownChoice(app, data.breakdown, data.traffic_saved ? exportLoss : null);
    const finish = data.work.finish;
    const deadline = finish?.deadline;
    const failures = data.studies.find(item => item.index === data.study)?.name || null;
    const compare = comparePicker([], null, versus => {
      if (versus) app.open("study", { record: address.record, revision: data.revision,
        question: address.question, failures, versus });
    });
    const compareSelect = compare.querySelector("select");
    const convergence = () => {
      const reading = data.convergence_reading;
      const [shown] = readableReadingFormatter([reading.value])([reading]);
      return metric("convergence", combinedText(reading, shown, { largest: reading.complete }));
    };
    const interval = zoomed ? span([data.start, data.end], clock) : "";
    const variantKey = state.above ? serial([data.revision, state.above, data.question]) : null;
    if (named.key !== variantKey) named = {};
    const variant = element("p", { class: "variant", hidden: named.said ? null : "" }, named.said ?? "");
    const parts = [element("div", { class: "run-head" }, lead, questions, compare), variant,
      recordNotice(app, notice),
      data.complete ? "" : element("p", { role: "status", class: "note" },
        stateNote(text.incomplete(...readableQuantities([data.covered[1], data.horizon])), data.incomplete_window)),
      zoomed ? element("a", { class: "run-range-chip", title: exactly([data.start, data.end]),
        href: app.href("run", without(pinned, "from", "to", "at", "offset", "breakdown_offset")), "aria-label": text.reset,
        "aria-description": `${text.interval} · ${interval}` },
        element("span", {}, interval), element("span", { "aria-hidden": "true" }, "×")) : "",
      element("div", { class: "figures" },
        metric("lost_volume", combinedText(data.lost_reading, totalLost), { description: zoomed ? text.intervalLost : undefined }),
        data.excused_reading ? metric("excused_volume", combinedText(data.excused_reading, showVolumeReadings([data.excused_reading])[0]),
          { description: zoomed ? text.intervalExcused : undefined }) : "",
        ...isSchedule ? [finish ? metric("work_finish", finish.late?.approx > 0
          ? text.lateBy(timeText(finish.late))
          : finish.slack?.approx > 0 ? text.earlyBy(timeText(finish.slack))
            : text.finishStatus[finish.status], { below: deadline ? tip(element("span", {}, `${text.by} ${clock(deadline)}`), momentText(deadline)) : "" })
          : "", data.scheduled ? "" : convergence()] : [
        metric("run_loss", reading(share, percent(share), gapNote(data.chart.share_reason)),
          { label: shareLabel, description: zoomed ? text.intervalShareHelp : undefined }),
        metric("loss_time", reading(timeWithLoss, readableQuantities([timeWithLoss])[0]),
          { description: zoomed ? text.intervalLossTime : undefined }),
        convergence()]),
      element("div", { class: "run-choices" }, ...choices),
      element("div", { class: `run-layout ${isSchedule ? "run-schedule-layout" : ""}` },
        element("section", { class: `run-time ${isSchedule ? "" : "run-history"} ${data.breakdown?.by === "element" ? "run-failure-axis" : ""}` },
          !isSchedule && showBreakdown ? lossChoices() : "",
          course ? element("div", { class: "run-course" }, course.band, chart, course.tracks, course.finish) : chart,
          course?.navigation ?? "",
          course?.legend ?? "",
          course?.omitted ?? "",
          !isSchedule && showBreakdown ? lossBreakdown(app, pinned, data.breakdown, showVolume) : "",
          lossLegend(data.chart, showVolume, zoomed ? text.range : text.whole,
            !isSchedule && data.breakdown?.by === "element" && data.breakdown.rows.some(row => row.bands.length)),
          data.traffic_saved ? disclosure("run-time-range", text.range, element("div", {},
            range(data, zoom),
            element("dl", { class: "run-values" }, value(text.covered, moments(data.covered, clock)),
              precise(text.peak, data.chart.peak, readableQuantities([data.chart.peak])[0]),
              data.stable_from == null ? value(text.stable, gapNote(data.stable_reason)) : precise(text.stable, data.stable_from, clock(data.stable_from))))) : ""),
        mapRoom, isSchedule ? annotations : "", isSchedule && showBreakdown ? element("div", { class: "run-schedule-loss" },
          lossChoices(), lossBreakdown(app, pinned, data.breakdown, showVolume)) : "", detail),
      several || state.above ? "" : listLink];
    places.unfold(parts);
    replaceParts(host, parts);
    place?.restore();
    if (state.keyboard) chart.querySelector("[role=slider]")?.focus({ preventScroll: true });
    places.scroll();
    drawnAt = { place: app.place, project, file };
    if (variantKey && named.key !== variantKey) {
      void nameVariant({ above: state.above, revision: data.revision, question: data.question }, visit, variantKey, variant);
    }
    // A folder may list a study in place of its individual runs.
    try {
      const { files } = await visit.request("/results", { model: null });
      const opener = list(state);
      const own = opener.page === "study" ? opener.state.record : address.record;
      const others = files.filter(one => one.name !== address.record && one.name !== own);
      const names = savedFileLabels(others, { stem: true });
      const options = others.map(one => element("option", { value: one.name }, names.get(one.name) ?? one.name));
      compareSelect.options[0].textContent = options.length ? text.chooseCompare : text.noCompare;
      compareSelect.append(...options);
      nameSavedFiles(visit, others, differences => {
        const names = savedFileLabels(others, { stem: true, differences });
        for (const option of options) {
          option.textContent = names.get(option.value) ?? option.value;
        }
      });
    } catch (error) {
      if (error.name === "AbortError" || error.code === "record_changed") throw error;
    }

    const mapNotice = (state, explanation) => element("p", { class: "note", role: "status" }, stateNote(state, explanation), " ",
      button(text.mapTable, () => {
        const table = host.querySelector(".run-details");
        table?.focus();
        table?.scrollIntoView();
      }, { class: "quiet" }));
    if (!map && !mapError) {
      try {
        network = recordNetworkOf(await visit.request("/screens/record", { id: file.id, revision: data.revision, view: "record_map" }));
        map = createMap(element("div", {}), { network, layers: { ...resultOverlays(), ...isSchedule ? { defaultColor: "utilization" } : { color: null } },
          shortFailureCounts: isSchedule, legendBelow: isSchedule,
          drawingFallback: () => mapNotice(text.mapTooLarge, text.mapTooLargeHelp), onSelect: (selected, _drawn, links) => focus?.(selected, links),
          onOpen: () => host.querySelector(".run-link-card")?.replaceChildren() });
      } catch (error) {
        if (error.name === "AbortError" || error.code === "record_changed") throw error;
        if (error.code === "too_large") mapError = text.mapTooLarge;
        else { mapRoom.replaceChildren(mapNotice(error.message)); return; }
      }
    }
    if (!map) { mapRoom.replaceChildren(mapNotice(mapError, text.mapTooLargeHelp)); return; }
    focus = null;
    map.measure(null);
    map.show(null);
    mapRoom.replaceChildren(map.node);
    const momentOf = instant => visit.request("/screens/record", { id: file.id, revision: data.revision,
      view: "failure_moment", question: data.question, study: data.study, run: data.run, at: instant.at.exact });
    if (isSchedule && data.instant) {
      try {
        const moment = await visit(momentOf(data.instant));
        const select = node => app.move({ node, at: data.instant.at.exact });
        const linkCard = element("div", { class: "run-link-card", "aria-live": "polite" });
        focus = (picked, links) => {
          linkCard.replaceChildren(...links?.some ? [element("h2", {}, links.title), element("p", {}, links.some)] : []);
          if (!picked || picked.kind === "node") select(picked?.address ?? null);
        };
        map.show(moment);
        map.select(state.node ? { kind: "node", address: state.node } : null);
        const nodes = moment.nodes?.slice(0, 50) ?? [];
        const head = label => element("th", { scope: "col", class: "number" }, text.withUnit(label, unitText(network.units.rate)));
        places.read();
        annotations.append(linkCard, element("h2", {}, text.nodesAtTime), nodes.length ? grid(text.nodesAtTime, [text.node, head(text.delivered), head(text.offered)],
          nodes.map(row => [element("td", {}, element("a", {
            href: app.href("run", { ...pinned, at: data.instant.at.exact, node: state.node === row.node ? null : row.node }),
            "aria-current": state.node === row.node ? "true" : null,
          }, row.node)),
          element("td", { class: row.loss_share > 0 ? "number run-losing" : "number", title: tooltipQuantityText(row.delivered_rate) }, quantityText(row.delivered_rate)),
          element("td", { class: "number", title: tooltipQuantityText(row.offered_rate) }, quantityText(row.offered_rate))])) : element("p", { class: "note" },
          moment.nodes == null ? notRecorded : stateNote(text.noDestination, text.noDestinationHelp)),
          moment.nodes?.length > nodes.length ? element("p", { class: "note" }, text.omitted(moment.nodes.length - nodes.length)) : "");
        places.scroll();
      } catch (error) {
        if (error.name === "AbortError" || error.code === "record_changed") throw error;
        mapRoom.append(mapNotice(error.message));
      }
      return;
    }
    // The sizes on this map are of the whole range, and what is down is of the chosen moment.
    if (data.instant) {
      try {
        const { down } = await visit(momentOf(data.instant));
        map.show({ down });
      } catch (error) {
        if (error.name === "AbortError" || error.code === "record_changed") throw error;
        mapRoom.append(mapNotice(error.message));
      }
    }
    let map_losses;
    if (data.chart.has_loss) {
      try {
        ({ map_losses } = await visit.request("/screens/run", { ...request, revision: data.revision, map_losses_only: true }));
      } catch (error) {
        if (error.name === "AbortError" || error.code === "record_changed") throw error;
        mapRoom.append(error.code === "too_large" ? mapNotice(text.colorsTooLarge, text.colorsTooLargeHelp) : mapNotice(error.message));
      }
    }
    if (map_losses?.element.length || map_losses?.node.length) mapRoom.append(element("p", { class: "note run-map-legend" },
      map_losses.element.length ? `${text.mapLines} · ${text.lostWhileDown}` : "",
      map_losses.element.length && map_losses.node.length ? " · " : "",
      map_losses.node.length ? `${text.mapNodes} · ${text.lost}` : ""));
    const current = mapData({ ...data, map_losses }, (by, key) => app.move({ ...address, revision: data.revision,
      by: by ?? data.breakdown?.by, participant_by: key === null ? null : by,
      participant: key === null ? null : serial(key), offset: null, breakdown_offset: null }), showVolume);
    const selected = data.breakdown?.participant;
    const wire = selected?.link && network.links.find(one => one.id === selected.link
      && (!selected.ends || wireName(one.wire) === wireName([selected.link, ...selected.ends])));
    const selection = wire ? { kind: "wire", address: wire.wire }
      : state.participant && data.breakdown?.participant_by === "node" ? { kind: "node", address: selected } : null;
    focus = current.choose;
    map.select(selection);
    map.measure(current);
  }
  /** Say which run of the study this is. The numbers do not wait for the records of the others. */
  async function nameVariant(run, visit, key, place) {
    try {
      const said = await visit(runAbove(run, visit, name => app.files.find(name, visit))) ?? "";
      named = { key, said };
      place.textContent = said;
      place.hidden = !said;
    } catch (error) {
      if (error.name !== "AbortError") app.say(error.message);
    }
  }
  return { show, up: state => up(state, checked?.state === state ? checked.list : null), drawing: () => map?.node };
}
