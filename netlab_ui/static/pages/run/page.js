// The checked run at the project-relative address shared with Case.
import { chooser, exactText } from "../../dom.js";
import { nameText, quantityText, timeText, timeTexts } from "../../quantity.js";
import { button, element, input } from "../../frame/controls.js";
import { recordNotice, recordStatus } from "../../frame/record.js";
import { tabs, upLink, without } from "../../frame/tabs.js";
import { createMap } from "../../map/map.js";
import { recordNetworkOf } from "../../map/network.js";
import { lossChart } from "./chart.js";
import { text } from "./text.js";

const sections = Object.entries(text.tabs).map(([id, label]) => ({ id, label }));
const volume = quantity => quantityText(quantity, "number", true);
const recordedVolume = quantity => quantity == null ? text.notRecorded : volume(quantity);
const value = (label, amount) => element("div", { role: "group", "aria-label": label },
  element("dt", {}, label), element("dd", { role: "status" }, amount));
const span = bounds => timeTexts(bounds).join(" – ");
const query = value => value == null || !/^\d+$/.test(value) ? value : Number(value);
/** The name of a run, as in the list of the results. */
const titleOf = (run, draw) => draw ? text.drawn(run, draw.number === null ? text.mean : text.draw(draw.number)) : text.title(run);
const serial = value => JSON.stringify(value);

export const up = state => state.from || state.to
  ? { page: "run", state: without(state, "from", "to", "offset", "breakdown_offset") }
  : { page: "results", state: { record: state.record, question: state.question, study: state.study, list: 1 } };

function grid(label, headers, rows, current = -1) {
  return element("div", { class: "run-scroll", tabindex: "0", "aria-label": label },
    element("table", { class: "rows", "aria-label": label }, element("thead", {}, element("tr", {},
      ...headers.map(label => element("th", { scope: "col" }, label)))),
    element("tbody", {}, ...rows.map((cells, index) => element("tr", { "aria-current": index === current ? "time" : null }, ...cells)))));
}

function pages(app, state, window, field) {
  const label = (name, offset) => offset == null ? "" : element("a", {
    href: app.href("run", { ...state, [field]: offset }),
  }, name);
  return window.previous == null && window.next == null ? "" : element("nav", { class: "run-pages", "aria-label": text.pages },
    label(text.previous, window.previous), label(text.next, window.next));
}

function eventTable(app, state, events, instant) {
  const current = instant?.period == null ? -1 : instant.period - events.offset;
  const cell = item => element("td", { class: "run-number", title: item && exactText(item) }, recordedVolume(item));
  const { record, question, study, run, from, to, revision, by, participant } = state;
  const caseAddress = { record, question, study, run, from, to, revision, by, participant };
  const eventText = event => `${timeText(event.at)} · ${event.label}`;
  const rows = events.rows.map((row, index) => [
    element("td", {},
      element("a", { href: app.href("run", { ...state, from: row.start.exact, to: row.end.exact, offset: null, breakdown_offset: null }) },
        span([row.start, row.end])),
      index === current ? element("div", { class: "run-at", title: exactText(instant.at) }, text.at(timeText(instant.at))) : ""),
    element("td", {}, ...row.events.map(event =>
      element("div", {}, element("a", { href: app.href("case", { ...caseAddress, at: event.at.exact }),
        class: event.at.exact === instant?.at.exact ? "run-at" : null },
        eventText(event))))),
    ...(events.convergence ? [cell(row.during), cell(row.after)] : []), cell(row.lost),
  ]);
  return element("section", { class: "run-events" },
    element("h2", {}, text.periods(events.count, events.total, events.convergence)),
    rows.length ? grid(text.eventTable, [text.time, text.events, ...(events.convergence ? [text.during, text.after] : []), text.lost], rows, current) : "",
    events.ended.length ? element("section", { "aria-label": text.atEnd },
      element("h3", {}, text.atEnd), element("ul", { class: "run-items" },
        ...events.ended.map(event => element("li", {}, eventText(event))))) : "",
    pages(app, state, events, "offset"));
}

function lossBreakdown(app, state, data) {
  const { by, options, rows, unknown, no_failure: noFailure, participant } = data;
  const select = chooser(text.groupLoss, "loss-by", options.map(key => [key, text.breakdown[key]]), by,
    by => app.move({ by, participant: null, breakdown_offset: null, offset: null }));
  const cell = item => element("td", { class: "run-number", title: item && exactText(item) }, volume(item));
  const groupName = text.breakdown[by];
  const failures = by === "element";
  const allTraffic = participant === undefined ? "" : `${text.wholeSelection} · `;
  return element("section", { class: "run-breakdown" },
    element("h2", {}, text.participantLoss), select,
    state.participant === undefined ? "" : element("p", {}, `${groupName} · ${nameText(participant)}`, " ",
      element("a", { href: app.href("run", without(state, "participant", "offset")) }, text.wholeSelection)),
    unknown?.approx > 0 ? element("p", { class: "note" }, `${allTraffic}${text.unknown} ${volume(unknown)}`) : "",
    noFailure?.approx > 0 ? element("p", { class: "note" }, `${allTraffic}${text.noFailure} ${volume(noFailure)}`) : "",
    rows.length ? grid(text.participantLoss, [groupName, text.lost, ...failures ? [text.alone] : [], text.worst], rows.map(row => {
      const key = serial(row.key), selected = key === state.participant;
      const [from, to] = row.worst;
      const chose = { ...state, by, participant: key, offset: null };
      const linked = selected || state.participant === undefined;
      const name = nameText(row.key), worst = span(row.worst), title = volume(row.worst_lost);
      return [element("td", {}, linked
        ? element("a", { href: app.href("run", chose), "aria-current": selected ? "true" : null }, name)
        : name),
      cell(row.lost), ...failures ? [cell(row.alone)] : [], element("td", {}, linked
        ? element("a", { href: app.href("run", { ...chose, from: from.exact, to: to.exact, breakdown_offset: null }), title }, worst)
        : element("span", { title }, worst))];
    })) : element("p", { class: "note" }, text.noParticipantLoss),
    pages(app, state, data, "breakdown_offset"));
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

function range(app, state, data, zoom) {
  const from = input({ value: exactText(data.start, false), name: "from" });
  const to = input({ value: exactText(data.end, false), name: "to" });
  const form = element("form", { class: "run-range", "aria-label": text.range },
    element("label", {}, text.from, from), element("label", {}, text.to, to),
    element("button", { type: "submit" }, text.zoom),
    state.from || state.to ? element("a", { href: app.href("run", without(state, "from", "to", "offset", "breakdown_offset")) }, text.reset) : "");
  form.addEventListener("submit", event => {
    event.preventDefault();
    zoom(from.value.trim(), to.value.trim());
  });
  return form;
}

function mapData(data, apply) {
  const { element: failures = [], node: nodes = [] } = data.map_losses ?? {};
  const links = new Map(), ends = new Map(nodes.map(row => [row.key, row]));
  for (const row of failures) {
    const name = row.key?.link;
    if (name !== undefined && !links.has(name)) links.set(name, row);
  }
  const peak = data.chart.volume.approx;
  function strongest(keys, lookup) {
    let best;
    for (const key of keys) {
      const row = lookup.get(key);
      if (row && (!best || row.volume.approx > best.volume.approx)) best = row;
    }
    return best;
  }
  const measure = (keys, lookup) => {
    const row = strongest(keys, lookup);
    return row && { share: row.volume.approx / peak, label: `${text.lost} · ${volume(row.volume)}` };
  };
  return {
    bundle: items => measure(items.map(one => one.id), links),
    item: items => measure(items.map(one => one.id), ends),
    choose(object) {
      if (!object) return apply(null, null);
      const { kind, address } = object;
      const wires = kind === "wire" ? [address] : kind === "wires" ? address : [];
      const names = kind === "node" ? [address] : kind === "nodes" ? address : [];
      const row = wires.length ? strongest(wires.map(([name]) => name), links) : strongest(names, ends);
      if (row) apply(wires.length ? "element" : "node", row.key);
    },
  };
}

export function mount(host, app) {
  let map, network, focus, mapError, loaded;

  async function show(state, visit) {
    const back = upLink(app, up(without(state, "from", "to")), text.back);
    host.replaceChildren(back);
    if (!state.record) {
      host.append(element("p", { class: "empty" }, text.none));
      return;
    }
    host.append(element("p", { role: "status" }, text.loading));
    const file = visit.record;
    const notice = await visit(recordStatus(visit));
    if (notice?.empty) {
      host.replaceChildren(back, recordNotice(app, notice));
      return;
    }
    const request = {
      id: file.id, question: state.question, study: query(state.study), run: query(state.run),
      start: state.from, end: state.to, at: state.at, revision: file.revision, offset: query(state.offset), work_offset: query(state.work_offset),
      by: state.by, participant: state.participant, breakdown_offset: query(state.breakdown_offset),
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
    const pinned = { ...state, ...address };
    const change = changes => app.move({ ...address, from: null, to: null, at: null, offset: null, work_offset: null,
      participant: null, by: null, breakdown_offset: null, ...changes });
    const zoom = (from, to) => app.move({ ...address, from: from || null, to: to || null, offset: null,
      breakdown_offset: null });
    if (loaded?.id !== file.id || loaded.revision !== data.revision) {
      map?.destroy();
      map = network = mapError = undefined;
      loaded = { id: file.id, revision: data.revision };
    }
    const work = data.work.total || data.work.campaigns.length || data.work.finish;
    const shown = work && state.tab === "work";
    const choices = [
      data.questions.length > 1 ? chooser(text.question, "run-question", data.questions.map(key => [key, key]), data.question,
        question => change({ question, study: null, run: null })) : "",
      data.studies.length > 1 ? chooser(text.study, "run-study",
        data.studies.map(item => [String(item.index), item.name || `${text.unnamed} ${item.index + 1}`]), String(data.study),
        study => change({ study, run: null })) : "",
      data.runs.length > 1 ? chooser(text.whole, "run-number", data.runs.map(item => [String(item.index), titleOf(item.index, item.draw)]),
        String(data.run), run => change({ run })) : "",
    ];
    const mapRoom = element("aside", { class: "run-map", "aria-label": text.lossMap });
    const detail = element("div", { class: "run-details", tabindex: "-1" }, data.breakdown ? lossBreakdown(app, pinned, data.breakdown) : "",
      work ? tabs(app, "run", sections, { label: text.parts }) : "",
      shown ? maintenance(app, pinned, data.work) : eventTable(app, pinned, data.events, data.instant));
    host.replaceChildren(back, element("h1", {}, titleOf(data.run, data.draw)),
      recordNotice(app, notice),
      element("div", { class: "run-choices" }, ...choices),
      data.complete ? "" : element("p", { role: "status", class: "note" }, text.incomplete),
      element("dl", { class: "run-values" },
        value(state.from || state.to ? text.interval : text.covered, span([data.start, data.end])),
        value(text.lost, recordedVolume(data.lost)),
        data.chart.share ? value(text.share, quantityText(data.chart.share, "percent")) : "",
        data.traffic_saved ? value(text.timeWithLoss, timeText(data.chart.time_with_loss)) : "",
        data.stable ? value(text.stable, timeText(data.stable)) : ""),
      element("div", { class: "run-layout" },
        element("section", { class: "run-time" }, data.traffic_saved ? lossChart(data, zoom) : element("p", { class: "note" }, text.noTraffic),
          range(app, pinned, data, zoom)),
        mapRoom, detail));

    const mapNotice = explanation => element("p", { class: "note", role: "status" }, explanation, " ",
      button(text.mapTable, () => {
        const table = host.querySelector(".run-details");
        table?.focus();
        table?.scrollIntoView();
      }, { class: "quiet" }));
    if (!map && !mapError) {
      try {
        network = recordNetworkOf(await visit.request("/screens/record", { id: file.id, revision: data.revision, view: "record_map" }));
        map = createMap(element("div", {}), { network,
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
    mapRoom.replaceChildren(map.node);
    let map_losses;
    if (data.chart.has_loss) {
      try {
        ({ map_losses } = await visit.request("/screens/run", { ...request, revision: data.revision, map_losses_only: true }));
      } catch (error) {
        if (error.name === "AbortError" || error.code === "record_changed") throw error;
        mapRoom.append(mapNotice(error.code === "too_large" ? text.colorsTooLarge : error.message));
      }
    }
    const current = mapData({ ...data, map_losses }, (by, key) => app.move({ ...address, revision: data.revision,
      by: by ?? data.breakdown?.by, participant: key === null ? null : serial(key), offset: null, breakdown_offset: null }));
    const selected = data.breakdown?.participant;
    const wire = selected?.link && network.links.find(one => one.id === selected.link);
    const selection = wire ? { kind: "wire", address: wire.wire }
      : state.participant && data.breakdown?.by === "node" ? { kind: "node", address: selected } : null;
    focus = selected == null ? current.choose : () => map.select(selection);
    map.select(selection);
    map.measure(current);
  }
  return { show, up };
}
