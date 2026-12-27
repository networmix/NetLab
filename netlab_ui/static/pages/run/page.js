// The checked run at the project-relative address shared with Case.
import { chooser, exactText } from "../../dom.js";
import { isLong, nameText, quantityText, readableQuantities, readableQuantityFormatter, timeText, timeTexts } from "../../quantity.js";
import { percent } from "../../metrics/values.js";
import { button, element, focusOn, input, segmented } from "../../frame/controls.js";
import { recordNotice, recordStatus } from "../../frame/record.js";
import { tabs, upLink, without } from "../../frame/tabs.js";
import { createMap } from "../../map/map.js";
import { recordNetworkOf } from "../../map/network.js";
import { lossChart, lossLegend, timeOnAxis } from "./chart.js";
import { text } from "./text.js";

const sections = Object.entries(text.tabs).map(([id, label]) => ({ id, label }));
const volume = quantity => readableQuantities([quantity])[0];
const recordedVolume = quantity => quantity == null ? text.notRecorded : volume(quantity);
const precise = (label, amount, shown, tooltip = null) => value(label,
  amount ? element("span", { title: tooltip ?? exactText(amount) }, amount.approx === 0 ? "0" : shown) : text.notRecorded);
const value = (label, amount) => element("div", { role: "group", "aria-label": label },
  element("dt", {}, label), element("dd", { role: "status" }, amount));
const span = bounds => timeTexts(bounds).join(" – ");
function duration(amount, short) {
  if (!isLong(amount)) return short;
  const minute = amount.unit === "ms" ? 60000 : 60;
  const approx = minute * Math.round(amount.approx / minute);
  return timeText({ ...amount, approx, exact: `${approx}/1` });
}
const query = value => value == null || !/^\d+$/.test(value) ? value : Number(value);
/** The name of a run, as in the list of the results. */
const titleOf = ({ index, draw, control }) => control ? text.noFailureRun
  : draw ? text.drawn(index, draw.number === null ? text.mean : text.draw(draw.number)) : text.title(index);
const serial = value => JSON.stringify(value);

const results = state => ({ page: "results", state: { record: state.record, question: state.question, study: state.study, list: 1 } });
export const up = state => state.from || state.to || state.at || state.participant
  ? { page: "run", state: without(state, "from", "to", "at", "participant", "participant_by", "offset", "breakdown_offset") }
  : results(state);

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

function eventTable(app, state, events, instant, saved, clock, showVolume) {
  const current = events.rows.findIndex(row => row.index === instant?.period);
  const durations = readableQuantities(events.rows.map(row => row.duration));
  const cell = (item, shown, className = "run-number", missing = text.notRecorded) => element("td", {
    class: className, title: item && exactText(item),
  }, item == null ? missing : item.approx === 0 ? "0" : shown);
  const { record, question, study, run, from, to, revision, by, participant, participant_by } = state;
  const caseAddress = { record, question, study, run, from, to, revision, by, participant, participant_by, order: state.order };
  const eventText = event => `${clock(event.at)} · ${event.label}`;
  const open = ([first, ...others]) => first ? element("a", {
    href: app.href("case", { ...caseAddress, event: first.at.exact }),
    title: [first, ...others].map(eventText).join("\n"),
    class: `run-event-link${first.at.exact === instant?.at.exact ? " run-at" : ""}`,
  }, element("span", {}, first.label), others.length ? element("span", {}, ` +${others.length}`) : "") : "";
  const rows = events.rows.map((row, index) => [
    element("td", {}, open(row.events)),
    element("td", {},
      element("a", { class: "run-event-time", title: span([row.start, row.end]),
        href: app.href("run", { ...state, from: row.start.exact, to: row.end.exact, offset: null, breakdown_offset: null }) }, clock(row.start)),
      index === current ? element("div", { class: "run-at", title: exactText(instant.at) }, text.at(timeText(instant.at))) : ""),
    ...events.convergence && saved ? [
      cell(row.peak_during, quantityText(row.peak_during, "percent")),
      cell(row.peak_after, quantityText(row.peak_after, "percent"), "run-number run-extra", row.unfinished ? text.notSettled : text.notRecorded),
    ] : [],
    ...events.convergence ? [cell(row.duration, durations[index], "run-number run-extra", row.unfinished ? text.notSettled : text.notRecorded)] : [],
    ...saved ? [cell(row.lost, showVolume(row.lost))] : [],
  ]);
  const head = (order, label) => {
    if (!events.convergence) return label;
    const active = order === (state.order ?? "loss"), ascending = order === "time";
    return element("th", { scope: "col", "aria-sort": active ? ascending ? "ascending" : "descending" : null },
      button(element("span", {}, label, active ? element("span", { "aria-hidden": "true" }, ascending ? " ↑" : " ↓") : ""),
        () => app.move({ order, offset: null }), { class: "run-event-sort", "data-action": `run-sort-${order}` }));
  };
  return element("section", { class: "run-events" },
    element("h2", {}, text.periods(events.count, events.convergence_periods ?? events.total, events.convergence)),
    rows.length ? grid(text.eventTable, [text.event, head("time", text.time),
      ...events.convergence && saved ? [head("during", text.during), head("after", text.after)] : [],
      ...events.convergence ? [head("convergence", text.convergence)] : [], ...saved ? [head("loss", text.lost)] : []], rows, current) : "",
    events.ended.length ? element("section", { "aria-label": text.atEnd },
      element("h3", {}, text.atEnd), element("ul", { class: "run-items" },
        ...events.ended.map(event => element("li", {}, eventText(event))))) : "",
    pages(app, state, events, "offset"));
}

const bars = (bands, type, reason) => element("div", { class: "run-lane", "data-reason": reason, "aria-hidden": "true" },
  ...bands.map(band => {
    const item = element("span", { class: "run-band", "data-kind": type ?? band.kind,
      title: band.text ? `${band.period} · ${band.text}` : [band.start, band.end].map(amount => exactText(amount)).join(" – ") });
    item.style.left = `${100 * band.left.approx}%`;
    item.style.width = `${100 * (band.right.approx - band.left.approx)}%`;
    return item;
  }));

function breakdownChoice(app, { by, options, participant_by }) {
  return element("div", { class: "run-breakdown-choice" }, element("span", {}, text.groupLoss),
    segmented(text.groupLoss, options.map(key => ({ id: key, label: text.breakdown[key] })), by,
      by => app.move({ by, participant_by, breakdown_offset: null, offset: null })));
}

function lossBreakdown(app, state, data, showVolume) {
  const { by, rows, unknown, unknown_bgp: unknownBgp, no_failure: noFailure, participant, participant_by, participant_label, recovery_saved: recoverySaved } = data;
  const unknownReason = unknownBgp?.exact === unknown?.exact ? text.unknownBgp
    : recoverySaved ? text.unknownRecovery : text.unknownUnrecorded;
  const groupName = text.breakdown[by];
  const failures = by === "element";
  const allTraffic = participant_by === undefined ? "" : `${text.wholeSelection} · `;
  const clear = without(state, "participant", "participant_by", "offset", "breakdown_offset");
  const durations = readableQuantities(rows.map(row => row.down_time));
  const figures = rows.map((row, index) => {
    const key = serial(row.key), selected = by === participant_by && key === serial(participant);
    const chose = { ...state, participant_by: by, participant: key, offset: null, breakdown_offset: null };
    const name = row.label ?? nameText(row.key);
    const reading = (label, item, shown, className) => {
      const value = item?.approx === 0 ? "0" : shown;
      return element("span", { class: className, title: item && exactText(item), "aria-label": `${label}: ${value}` }, value);
    };
    return element("li", {},
      element("a", { class: "run-participant", href: app.href("run", selected ? clear : chose),
        "aria-current": selected ? "true" : null, "aria-label": name },
        element("span", { class: "run-participant-name", title: nameText(row.key) }, name),
        ...failures ? [bars(row.bands, "failed"),
          reading(text.breakdown.element, null, row.failures, "run-extra-reading"),
          reading(text.downTime, row.down_time, duration(row.down_time, durations[index]), "run-extra-reading"),
          reading(text.alone, row.alone, row.alone == null ? text.notRecorded : showVolume(row.alone), "run-extra-reading")] : [],
        reading(text.lost, row.lost, row.lost == null ? text.notRecorded : showVolume(row.lost), "run-participant-lost")));
  });
  const list = rows => element("ul", { class: `run-participants ${failures ? "failures" : ""}` }, ...rows);
  return element("section", { class: "run-breakdown", "aria-label": text.groupLoss },
    figures.length ? element("div", { class: `run-roster ${failures ? "failures" : ""}` },
      element("div", { class: "run-participant run-participant-head", "aria-hidden": "true" }, element("span", {}, groupName),
        ...failures ? [element("span", { class: "run-lane" }), ...[text.breakdown.element, text.downTime, text.alone]
          .map(label => element("span", { class: "run-extra-reading" }, label))] : [],
        element("span", {}, text.lost)),
      list(figures.slice(0, 6)),
      figures.length > 6 ? element("details", {}, element("summary", {}, text.more(figures.length - 6)), list(figures.slice(6))) : "")
      : unknown?.approx > 0 ? "" : element("p", { class: "note" }, text.noParticipantLoss),
    participant_by === undefined ? "" : element("p", {}, `${text.breakdown[participant_by]} · ${participant_label ?? nameText(participant)}`, " ",
      element("a", { href: app.href("run", clear) }, text.wholeSelection)),
    unknown?.approx > 0 ? element("p", { class: "note" }, `${allTraffic}${text.unknown} `,
      element("span", { title: `${exactText(unknown)} · ${unknownReason}` }, showVolume(unknown))) : "",
    noFailure?.approx > 0 ? element("p", { class: "note" }, `${allTraffic}${text.noFailure} `, element("span", { title: exactText(noFailure) }, showVolume(noFailure))) : "",
    pages(app, state, data, "breakdown_offset"));
}

function schedule(data, choose) {
  const reason = kind => kind === "failed" ? "failed" : ["held", "drained", "unhealthy"].includes(kind) ? "health" : "work";
  const legend = (kind, label) => element("li", {}, element("i", { "data-kind": kind }), label);
  const { instant } = data;
  const points = data.chart.positions;
  const next = points.find(one => one.position.approx > instant?.position.approx);
  const previous = points.findLast(one => one.position.approx < instant?.position.approx);
  const move = (point, label, name) => button(label, () => choose(point.at.exact), {
    class: "quiet", disabled: point ? null : "", "aria-label": name,
  });
  const tracks = data.tracks.map(({ name, bars: lanes }) => {
    const readings = lanes.map(lane => element("li", {},
      button(`${lane.period} · ${lane.text}`, () => choose(lane.start.exact), { class: "quiet" })));
    const lines = ["failed", "work", "health"].map(kind => [kind, lanes.filter(lane => reason(lane.kind) === kind)]);
    return element("div", { class: "run-track" },
      element("details", {}, element("summary", { title: text.trackPeriods(name) }, name),
        element("ul", { class: "run-items" }, ...readings)),
      element("div", { class: "run-track-lanes" }, ...lines.filter(([, items]) => items.length)
        .map(([kind, items]) => bars(items, undefined, kind))));
  });
  return element("section", { class: "run-tracks", "aria-label": text.schedule },
    ...tracks,
    instant?.span ? element("div", { class: "run-moment-nav" },
      move(previous, "‹", text.previousTime),
      element("strong", { role: "status", title: exactText(instant.at) }, span(instant.span)),
      instant.share == null ? "" : `${text.share} ${percent(instant.share.approx)}`,
      move(next, "›", text.nextTime)) : "",
    data.tracks.length ? element("ul", { class: "run-legend run-track-key" },
      legend("failed", text.failure), legend("work", text.plannedWork), legend("health", text.automation),
      legend("down", text.down), legend("drained", text.trafficMoved), legend("wait", text.waiting)) : "",
    data.tracks_omitted ? element("p", { class: "note" }, text.omitted(data.tracks_omitted)) : "");
}

function maintenance(app, state, work) {
  const { campaigns, tasks, finish } = work;
  const items = (entries, content) => element("ul", { class: "run-items" }, ...entries.map(entry =>
    element("li", {}, content(entry))));
  return element("section", { class: "run-work" },
    element("h2", {}, text.maintenanceForRun),
    element("dl", { class: "run-values" }, value(text.concurrent, work.max_concurrent),
      finish ? value(text.by, `${timeText(finish.deadline)} · ${finish.status}`) : "",
      finish?.end ? value(text.ended, timeText(finish.end)) : "",
      finish?.late?.approx > 0 ? value(text.late, timeText(finish.late)) : ""),
    ...campaigns.map(item => element("section", {},
      element("h3", {}, `${item.campaign} · ${item.outcome}`),
      item.end ? element("p", {}, `${text.ended} ${timeText(item.end)}`) : "",
      item.rollback.length ? element("p", {}, text.rollback(item.rollback.join(", "))) : "",
      items(item.stages, stage => element("div", {},
        element("strong", {}, `${text.stage(stage.index)} · ${stage.start ? timeText(stage.start) : text.pending}`),
        element("div", { class: "note" }, stage.gate ? text.stageGate(stage.gate.done, timeText(stage.gate.hold))
          : text.scheduled(timeText(stage.scheduled))))))),
    tasks.length ? grid(text.tabs.work, [text.plan, text.element, text.status, text.ended, text.phases, text.waits], tasks.map(task => [
      element("td", {}, task.plan), element("td", {}, nameText(task.element)),
      element("td", {}, text.workStatus[task.status]), element("td", {}, task.end ? timeText(task.end) : "–"),
      element("td", {}, items(task.phases, phase => `${span([phase.start, phase.end])} · ${phase.label}`)),
      element("td", {}, items(task.waits, wait => `${span([wait.start, wait.end])} · ${wait.label}`)),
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

  async function show(state, visit) {
    const sortControl = host.querySelector(".run-event-sort:focus");
    const back = upLink(app, results(state), text.back);
    host.replaceChildren(back);
    if (!state.record) {
      host.append(element("p", { class: "empty" }, text.none));
      return;
    }
    const reading = element("p", { role: "status" }, text.loading);
    host.append(reading);
    const file = visit.record;
    const notice = await visit(recordStatus(visit));
    if (notice?.empty) {
      host.replaceChildren(back, recordNotice(app, notice));
      return;
    }
    // Measure the long-run plot before asking the API for one peak per column.
    const plotSize = element("div", { class: "run-plot" });
    const layout = element("div", { class: "run-layout", "aria-hidden": "true" },
      element("section", { class: `run-time run-history ${state.by && state.by !== "element" ? "" : "run-failure-axis"}` }, plotSize));
    host.append(layout);
    const width = Math.floor(plotSize.clientWidth);
    host.replaceChildren(back, reading);
    const request = {
      id: file.id, question: state.question, study: query(state.study), run: query(state.run),
      start: state.from, end: state.to, at: state.at, revision: file.revision, offset: query(state.offset), work_offset: query(state.work_offset),
      by: state.by, participant: state.participant, participant_by: state.participant_by, breakdown_offset: query(state.breakdown_offset),
      event_order: state.order ?? "loss",
      pixels: width > 0 ? Math.min(width, 1200) : undefined,
    };
    const data = await visit.request("/screens/run", request);
    if (data.question_notice) {
      const { name, status, messages } = data.question_notice;
      host.replaceChildren(back, recordNotice(app, notice), element("section", { class: "run-status-notice" },
        element("h3", {}, name), element("p", { role: "status" }, text.questionStatus[status]),
        messages.length ? element("ul", {}, ...messages.map(message => element("li", {}, message))) : ""));
      return;
    }
    if (!data.questions.length) {
      host.replaceChildren(back, notice ? recordNotice(app, notice) : element("p", { class: "empty" }, text.none));
      return;
    }
    const address = { record: state.record, question: data.question, study: data.study, run: data.run };
    several = data.runs.filter(one => !one.control).length > 1;
    const pinned = { ...state, ...address };
    const change = changes => app.move({ ...address, from: null, to: null, at: null, offset: null, work_offset: null,
      participant: null, participant_by: null, by: null, breakdown_offset: null, ...changes });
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
    const axis = timeOnAxis(data.chart);
    const showVolume = readableQuantityFormatter([data.lost, ...data.chart.causes.map(row => row.volume),
      ...data.events.rows.map(row => row.lost), data.breakdown?.unknown, data.breakdown?.no_failure,
      ...(data.breakdown?.rows.flatMap(row => [row.lost, row.alone]) ?? [])]);
    const table = () => eventTable(app, pinned, data.events, data.instant, data.traffic_saved, axis.clock, showVolume);
    const detail = element("div", { class: "run-details", tabindex: "-1" },
      data.scheduled ? element("details", {}, element("summary", {}, text.parts),
        work ? tabs(app, "run", sections, { label: text.parts }) : "",
        shown ? maintenance(app, pinned, data.work) : table()) : table());
    const share = data.chart.share;
    const zoomed = Boolean(state.from || state.to);
    const smallShare = share?.approx > 0 && share.approx < 0.00005;
    const shareText = smallShare ? `${Number((share.approx * 100).toPrecision(2))}%` : percent(share?.approx);
    const shareInVolume = !zoomed && smallShare && !isSchedule;
    const lead = several ? upLink(app, results(address), text.back) : "";
    const chart = lossChart(data, zoom, choose, axis, showVolume);
    const timeWithLoss = data.traffic_saved ? data.chart.time_with_loss : null;
    host.replaceChildren(lead, isSchedule ? element("h1", { title: data.question }, text.schedule) : "",
      recordNotice(app, notice),
      data.complete ? "" : element("p", { role: "status", class: "note" }, text.incomplete),
      zoomed ? element("p", { class: "note" }, `${text.interval} · ${span([data.start, data.end])}`) : "",
      element("dl", { class: "run-values" },
        precise(text.lost, data.lost, showVolume(data.lost),
          shareInVolume ? `${exactText(data.lost)} · ${text.share} ${shareText}` : null),
        ...isSchedule ? [data.work.finish ? value(text.by, data.work.finish.late?.approx > 0
          ? text.lateBy(timeText(data.work.finish.late))
          : data.work.finish.slack?.approx > 0 ? text.earlyBy(timeText(data.work.finish.slack))
            : text.finishStatus[data.work.finish.status]) : ""] : [
        shareInVolume ? "" : precise(zoomed ? text.intervalShare : text.share, share, shareText),
        precise(text.timeWithLoss, timeWithLoss, readableQuantities([timeWithLoss])[0]),
        precise(text.convergence, data.convergence_time, data.convergence_time
          ? (data.convergence_at_least ? text.atLeast : text.upTo)(readableQuantities([data.convergence_time])[0]) : "")]),
      element("div", { class: "run-choices" }, questions, ...choices),
      element("div", { class: `run-layout ${isSchedule ? "run-schedule-layout" : ""}` },
        element("section", { class: `run-time ${isSchedule ? "" : "run-history"} ${data.breakdown?.by === "element" ? "run-failure-axis" : ""}` },
          !isSchedule && data.breakdown ? breakdownChoice(app, data.breakdown) : "",
          chart,
          !isSchedule && data.breakdown ? lossBreakdown(app, pinned, data.breakdown, showVolume) : "",
          !isSchedule ? lossLegend(data.chart, showVolume, data.breakdown?.by === "element" && data.breakdown.rows.length > 0) : "",
          state.from || state.to ? element("a", { href: app.href("run", without(pinned, "from", "to", "at", "offset", "breakdown_offset")) }, text.reset) : "",
          data.traffic_saved ? element("details", { class: "run-range-options" }, element("summary", {}, text.range),
            range(data, zoom),
            element("dl", { class: "run-values" }, value(text.covered, span(data.covered)),
              precise(text.peak, data.chart.peak, recordedVolume(data.chart.peak)),
              data.stable == null ? value(text.stable, text.notSettled) : precise(text.stable, data.stable, timeText(data.stable)))) : "",
          isSchedule ? schedule(data, choose) : ""),
        mapRoom, isSchedule ? annotations : "", detail),
      several ? "" : upLink(app, results(address), text.back));
    if (state.keyboard) chart.querySelector("[role=slider]")?.focus({ preventScroll: true });
    if (sortControl) focusOn(sortControl, host);

    const mapNotice = explanation => element("p", { class: "note", role: "status" }, explanation, " ",
      button(text.mapTable, () => {
        const table = host.querySelector(".run-details");
        table?.focus();
        table?.scrollIntoView();
      }, { class: "quiet" }));
    if (!map && !mapError) {
      try {
        network = recordNetworkOf(await visit.request("/screens/record", { id: file.id, revision: data.revision, view: "record_map" }));
        map = createMap(element("div", {}), { network, layers: isSchedule ? {} : { color: null },
          drawingFallback: () => mapNotice(text.mapTooLarge), onSelect: selected => focus?.(selected) });
      } catch (error) {
        if (error.name === "AbortError" || error.code === "record_changed") throw error;
        if (error.code === "too_large") mapError = text.mapTooLarge;
        else { mapRoom.replaceChildren(mapNotice(error.message)); return; }
      }
    }
    if (!map) { mapRoom.replaceChildren(mapNotice(mapError)); return; }
    focus = null;
    map.measure(null);
    map.show(null);
    mapRoom.replaceChildren(map.node);
    if (isSchedule && data.instant) {
      try {
        const moment = await visit.request("/screens/record", { id: file.id, revision: data.revision,
          view: "failure_moment", question: data.question, study: data.study, run: data.run, at: data.instant.at.exact });
        map.show(moment);
        const nodes = moment.nodes?.slice(0, 50) ?? [];
        const quantities = readableQuantities(nodes.flatMap(row => [row.delivered_rate, row.offered_rate]));
        annotations.append(element("h2", {}, text.nodesAtTime), nodes.length ? grid(text.nodesAtTime, [text.node, text.delivered, text.offered],
          nodes.map((row, i) => [element("td", {}, row.node),
            element("td", { class: row.loss_share > 0 ? "run-losing" : "", title: exactText(row.delivered_rate) }, quantities[i * 2]),
            element("td", { title: exactText(row.offered_rate) }, quantities[i * 2 + 1])])) : element("p", { class: "note" },
          moment.nodes == null ? text.notRecorded : text.noDestination),
          moment.nodes?.length > nodes.length ? element("p", { class: "note" }, text.omitted(moment.nodes.length - nodes.length)) : "");
      } catch (error) {
        if (error.name === "AbortError" || error.code === "record_changed") throw error;
        mapRoom.append(mapNotice(error.message));
      }
      return;
    }
    let map_losses;
    if (data.chart.has_loss) {
      try {
        ({ map_losses } = await visit.request("/screens/run", { ...request, revision: data.revision, map_losses_only: true }));
      } catch (error) {
        if (error.name === "AbortError" || error.code === "record_changed") throw error;
        mapRoom.append(mapNotice(error.code === "too_large" ? text.colorsTooLarge : error.message));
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
  return { show, up };
}
