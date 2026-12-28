// One failure of a record, or the network without failures at the largest scale that fits, which a question about that
// scale names without a case or a run. A failure is shown before it, during convergence and after it. The map, the course
// of the loss over time and the parts beside them all show the same time. Address: record, question, study, case or run (the failure), at (before,
// after or an exact time of the run), event (in a run with several: a time of the event that before and after mean, or the
// event to look at, when a convergence period has more than one),
// tab, node (its forwarding table), node_group (a list of nodes), place (its nodes), cable (its links),
// demand and demand_part (the path of one expansion), whole_demand (the sum of its expansions),
// failure_group (its elements are marked), wire (the selected link identity),
// layer (the color of the map), show and stacked (what lies over the map),
// loads (compute them), late (find the demands that miss a limit of the delay), find (words to look for in the tables), all (every demand that loses traffic), above (the
// address of the page above, such as a table of a study), run_above (the parent of Run when this Case shows one of its events),
// versus with its revision (the record that Results sets beside this one).
import { notRecorded } from "../../metrics/text.js";
import { button, element, input, keepFocus, segmented } from "../../frame/controls.js";
import { enterCard, nameCard } from "../../frame/focus.js";
import { leaveNow, settle } from "../../frame/stale.js";
import { readAddress } from "../../frame/address.js";
import { recordNotice, recordStatus } from "../../frame/record.js";
import { tupleKey } from "../../identity.js";
import { exactText, svgElement } from "../../dom.js";
import { tip } from "../../frame/tips.js";
import { readingEnds, whileReading } from "../../frame/visit.js";
import { chosenTab, tabs, upLink, without } from "../../frame/tabs.js";
import { createMap } from "../../map/map.js";
import { chosenOverlays, resultOverlays } from "../../map/layers.js";
import { placeOf } from "../../map/objects.js";
import { readWireKey, recordNetworkOf, wireKey } from "../../map/network.js";
import { metric, metricName } from "../../metrics/metric.js";
import { placedTraffic } from "../../metrics/text.js";
import { apart, exactEnd, lackingTip, numberOf, readingText } from "../../metrics/reading.js";
import { amount, exactNumber, ticks, time, volumeExactly } from "../../metrics/values.js";
import { momentText, percent, quantityText, readableReadingFormatter, runClock } from "../../quantity.js";
import { demandAddress, demandChoice, sameDemand } from "./demand.js";
import { demandsPanel, flowName, flowOf, limitPanel, limitsPanel, linksPanel, lossPanel, nodesPanel, note, pathPanel, verdictOf } from "./panels.js";
import { createFinder } from "./finder.js";
import { addresses, namesOf, tipOf } from "./names.js";
import { isCable, nodesAt, readNodeGroup, readWireGroup, sharedName, wireAddress } from "./objects.js";
import { caseName, caseWord, causeName, failureName } from "../results/page.js";
import { text as resultsText } from "../results/text.js";
import { text as runText } from "../run/text.js";
import { simulate } from "./simulate.js";
import { studyWalk } from "./study-walk.js";
import { runAbove, saidOf } from "../study/run-of.js";
import { text } from "./text.js";
import { createTimeline, eventFields } from "./timeline.js";

const few = 12, every = 1000;  // A table that is short needs no search.
const listed = tabs => Object.entries(tabs).map(([id, label]) => ({ id, label })), usualParts = listed(text.tabs), scaleParts = listed(text.scaleTabs);
const object = ["node", "node_group", "wire", "wire_group", "place", "cable"];
const own = ["at", "event", "tab", ...object, "demand", "demand_part", "whole_demand", "failure_group", "layer", "show", "stacked", "loads", "late", "find", "all", "above", "run_above", "case_walk", "link_offset"];

/** The metric of what is lost without this failure, by what else there is then. */
const references = { before: "loss_before_event", outages: "loss_outages", works: "loss_works", outages_works: "loss_outages_works" };
const isWord = at => at === "before" || at === "after";
/** Whether two exact times are equal, such as 12 and 12/1. */
const isSame = (one, other) => exactNumber(one) === exactNumber(other);
/** The run that a moment belongs to, at that time. A word is a time of the run only through its event. */
const runOf = state => {
  const at = !state.at || isWord(state.at) ? state.event : state.at, run = without(state, "case", ...own);
  if (state.run_above) run.above = state.run_above;
  return { page: "run", state: at ? { ...run, at } : run };
};
/** One level up: from a node or a link to all of them, from a moment of a run to the run, and from another case to the results. */
const holds = state => object.some(name => state[name]);
export const up = state => holds(state) ? { page: "case", state: without(state, ...object) }
  : back(state) ? back(state)
  : state.run !== undefined && (state.at || state.event) ? runOf(state)
  : recordResults(state);

const recordResults = state => ({ page: "results", state: state.run === undefined
  ? without(state, "case", ...own)
  : { ...without(state, "case", "run", "question", "study", ...own), list: 1 } });

/** The page that opened this case, when its address says so: a table or a study with all that is chosen there. */
const back = state => state.above ? readAddress(state.above) : null;

/** The record that stands beside this one in the list of failures. */
const compared = ["versus", "versus_revision"];
/** What belongs to one failure, or to one event of a run. */
const ofFailure = ".case-top > :not(.case-way, .run-status-notice), .case-way > .walk, .course, .side-body";
/** What the part below the tabs is of, besides the failure and the time. */
const ofPanel = ["tab", ...object, "demand", "demand_part", "whole_demand", "find", "all", "late", "loads", "link_offset"];
const leaving = 150;  // As long as the numbers before stay in style/frame.css, so that a fast answer does not blink.
/** What stays chosen on the way to the next failure. */
const kept = ["above", "tab", "layer", "show", "stacked", ...object, "demand", "demand_part", "whole_demand", "find", "all", ...compared];
const nameOf = (causes, names) => causes.map(one => causeName(names.cause(one))).join(" + ");
const withNames = (row, names) => ({ ...row, causes: row.causes.map(names.cause) });
/** The name of an event in a draw of the demand has the number of the draw. */
const inDraw = ({ draw }, name) => draw && draw.number !== null ? resultsText.draw.both(draw.number, name) : name;
const eventName = (one, names) => [nameOf([one], names), text.changes[one.event]].filter(Boolean).join(" ");
const named = 3;  // A heading names so many events, and the list below it has them all.
/** What changes in a part of a run with several events, in the order of time. */
function eventsOf({ events }, names) {
  const said = events.slice(0, named).map(one => eventName(one, names));
  if (events.length > named) said.push(text.moreEvents(events.length - named));
  return said.join(", ") || text.quiet;
}
/** What the address says about the failure, as numbers. */
const asks = state => ({ question: state.question, study: Number(state.study ?? 0), ...state.run !== undefined ? { run: Number(state.run) } : state.case !== undefined ? { case: Number(state.case) } : {} });
/** Which failure an address means. What the page shows and what it does belong to one of them. */
export const failureKey = state => JSON.stringify([state.record, state.revision, asks(state), state.failure_group ?? null]);
const pick = (state, names) => Object.fromEntries(names.map(name => [name, state[name]]));
const place = ({ question, study, case: one, run }) => ({ question, study: study || null, case: one, run });

/** The instant before or after a time, which need not be one of them. There is none past the ends. */
export function beside(instants, exact, by) {
  const at = exactNumber(exact), place = instants.findIndex(one => one.exact === exact || one.at === at), later = instants.findIndex(one => one.at > at), next = later < 0 ? instants.length : later;
  return instants[place >= 0 ? place + by : by < 0 ? next - 1 : next];
}

/** What the map draws: numbers that the answer does not have are left out. */
export function drawn(moment, demand, names = addresses) {
  // Without paths the ends of a demand are still known.
  const picked = moment.demands?.chosen;
  const flow = !moment.path && demand && (sameDemand(picked?.leaf, demand) ? picked : moment.demands?.rows.find(one => sameDemand(one.leaf, demand)));
  const way = flow ? { steps: [], ends: [...flow.from, ...flow.to], title: flowName(flow, names) }
    : moment.path ? { steps: moment.path.steps, ends: [moment.path.from, moment.path.to], title: flowName(flowOf(moment.path), names) } : null;
  return { down: moment.down, ...moment.nodes ? { nodes: moment.nodes } : {}, ...moment.loads ? { loads: moment.loads } : {}, ...way ? { path: way } : {} };
}

/** The parts beside the map: those that the answer can have. The path of the demand that waited longest opens first. At the
 * largest scale nothing is lost, and what limits the scale comes first. */
export function partsOf({ scale, time: course }) {
  if (scale) return scaleParts;
  const has = { demands: Boolean(course), path: Boolean(course?.routes), fib: Boolean(course?.routes) };
  return usualParts.filter(({ id }) => has[id] ?? true).map(one => one.id === "path" && course.last_updates.length ? { ...one, usual: true } : one);
}
/** The links that limit the scale. */
export const limiting = failure => (failure.scale?.bottleneck?.boundary?.corridors ?? []).flatMap(one => one.wires);

export function mount(host, app) {
  let known = {}, map = null, timeline = null, looks = {}, waiting = null, fading = null, typing = null, scene = null;
  let finder = null;
  let shown = null;  // The visit of the page as it is now. What a button asks for ends with it.

  /** Whether the page shows another failure than its address says. Its action is off then. */
  function waits(other) {
    if (other) host.setAttribute("aria-busy", "true"); else host.removeAttribute("aria-busy");
    if (known.follow) known.follow.disabled = other;
  }

  function clear() {
    host.removeAttribute("aria-busy");
    clearTimeout(waiting);
    clearTimeout(fading);
    clearTimeout(typing);
    timeline?.destroy();
    map?.destroy();
    known = {};
    finder?.close();
    map = timeline = scene = finder = null;
  }

  // Times ------------------------------------------------------------------------------------------------------------
  const instants = () => known.failure.time?.instants ?? [];
  const several = () => Boolean(known.failure?.time?.several_events);
  /** The time from which the page counts: the start of an event in a run with several. */
  const origin = () => known.failure.time?.part ? known.failure.time.start : 0;
  /** An exact time such as 1/3, or a number, as a quantity of the run. */
  const instant = at => typeof at === "number" ? { approx: at, unit: known.failure.units.time } : { exact: at.includes("/") ? at : `${at}/1`, approx: exactNumber(at), unit: known.failure.units.time };
  /** A time from the start of the run, in the form of the run. */
  const inRun = at => known.run.text(instant(at));
  /** The same with the exact time in a tooltip. */
  const withExact = at => element("span", { title: momentText(instant(at)) }, inRun(at));
  /** How long the run is. */
  const lasts = at => known.run.duration(instant(at));
  /** The clock of the run, which tells all its events apart. */
  const runOfTimes = ({ time: course }) => runClock(instant(simulated(course)), [...course.history.rows, ...course.events, ...(course.works ?? []).flatMap(row => row.events)].map(one => instant(one.at)));
  /** Whether the page counts from the start of the run: it has several events, and none of them alone is shown. */
  const alongRun = () => several() && !known.failure.time.part;
  /** What the time chart shows: the time since the event with a unit of its own, or that of the run. */
  function axis() {
    const { units } = known.failure, from = origin();
    return alongRun() ? { unit: known.run.unit, text: inRun, ticks: known.run.ticks }
      : { unit: units.time, text: at => time(exactNumber(at) - from, units.time), ticks: (start, end, most) => ticks(end - start, most).filter(one => start + one <= end).map(one => ({ at: start + one, text: time(start + one - from) })) };
  }
  /** An exact time as the time chart has it. */
  const clock = at => known.axis.text(at);
  /** The event of a run with several, for the times that are words. */
  const event = () => known.failure.time?.part ? known.failure.time.instants[0].exact : null;

  /** Whether a convergence period of this run has several events, so that one is not the other. */
  const crowded = () => { const whole = known.failure.time?.whole_run; return Boolean(whole) && whole.events > whole.total; };
  /** The time of the event that the address names, in a period with others. */
  function pointed(event) {
    const events = known.failure.time?.events ?? [], first = exactNumber(events[0]?.at ?? 0);
    return event && events.some(one => exactNumber(one.at) !== first) ? events.find(one => isSame(one.at, event))?.at : undefined;
  }

  /** The time to look at when the address names none: after convergence, or the greatest loss when it heals. */
  function usual() {
    const { row, time: course, is_healthy: healthy } = known.failure;
    // A run that was stopped at its start shows only the network that the failure finds.
    if (healthy || course && !instants().length) return "before";
    if (!course) return "after";
    // A run that ended before convergence has nothing after it, and an event can come as soon as the routes are at rest.
    if (!course.after_at) return row.during?.lost > 0 || row.readings.during?.gap?.kind === "not_recorded" ? worst() : instants().at(-1).exact;
    const last = row.simulated ?? row.after;
    if (last?.lost > 0) return row.after ? "after" : worst();
    return row.during?.lost > 0 ? worst() : "after";
  }
  const momentOf = state => known.failure.scale && state.at === "before"
    ? usual() : state.at ?? pointed(state.event) ?? usual();
  const worst = () => known.failure.time.worst_at ?? instants()[0].exact;
  /** The last instant at which something changed, up to a time. The network stays as it was then. */
  const before = when => (instants().findLast(one => one.at <= when) ?? instants()[0]).exact;
  /** A time as a number of the axis, or null before the failure. */
  function onAxis(at) {
    const course = known.failure.time;
    if (!course || at === "before") return null;
    return at === "after" ? course.after ?? course.end : exactNumber(at);
  }
  const choose = (at, options) => app.move({ at, event: isWord(at) ? event() : null }, options);
  function step(by, now) {
    const next = beside(instants(), now === "after" ? known.failure.time.after_at : now, by);
    if (next) choose(next.exact, { replace: true });
  }

  /** Whether nothing fails and nothing converges in this draw of the demand. */
  const stands = () => { const { row, time: course } = known.failure; return Boolean(row.draw) && !row.causes.length && !row.standing && !course?.has_convergence; };

  /** The run of a measured failure, even when Case was opened by its placement address. */
  function recordedRun(state, course) {
    return runOf({ ...state, question: course.question, study: course.study || null, run: course.run });
  }

  /** The time that is shown. Nobody knows the phase of a time that the server is still asked for, unless it is a word. */
  function phases(now) {
    const { time: course, is_healthy: healthy, row, scale } = known.failure;
    const run = row.failure && course && !several() ? recordedRun(app.state, course) : null;
    const open = run ? element("a", { href: app.href(run.page, run.state) }, text.openRun) : "";
    if (healthy || scale || row.failure && !course) return open;
    // The words mean one event. A run that has not kept its events apart only has its times.
    const whole = several() && !course.part;
    const phase = now === known.seen && known.moment ? known.moment.phase : isWord(now) ? now : null, choices = whole ? [] : [...known.failure.has_before ? [["before", known.failure.before_mean_demand ? text.when.mean : course?.part ? text.when.beforeEvent : text.when.before]] : [], ...course?.has_convergence && instants().length ? [["during", text.when.during]] : [], ...course && !course.after_at ? [] : [["after", stands() ? text.when.draw : text.when.after]]];
    const walk = (by, sign, label) => button(sign, () => step(by, now), { class: "icon", "aria-label": label, title: label, disabled: beside(instants(), now === "after" ? course.after_at : now, by) ? null : "" });
    return element("div", { class: "when" }, choices.length ? segmented(text.when.title, choices.map(([id, label]) => ({ id, label })), phase, id => choose(id === "during" ? worst() : id)) : "",
      course && phase !== "before" ? element("div", { class: "walk" }, walk(-1, "‹", text.earlier), element("output", alongRun() && !isWord(now) ? { title: momentText(instant(now)) } : {}, known.axis.text(onAxis(now))), walk(1, "›", text.later)) : "",
      open);
  }

  /** What the run tells of the time in the address, when it has not kept its parts. */
  const told = ({ history: { rows } }) => rows.filter(one => app.state.at && !isWord(app.state.at) && exactNumber(one.at) === exactNumber(app.state.at));

  // The parts --------------------------------------------------------------------------------------------------------
  /** The address of another part of the same run, with what is chosen here. */
  const toEvent = at => app.href("case", { ...app.state, at: null, event: at });

  const kindOf = failure => app.state.case_walk ? "case" : caseWord(failure.kind);
  /** The link to what the chosen failure belongs to. */
  function wayUp() {
    const { failure } = known, above = back(app.state) ?? results();
    return upLink(app, above, failure.scale && above.page === "results" ? text.scale.back : above.page === "study" && above.state.tab === "cases" ? text.back.case : text.from[above.page] ?? text.back[kindOf(failure)]);
  }

  function head() {
    const { failure, names = addresses } = known, { row, is_healthy: healthy, time: course, units, scale, group, limits } = failure;
    const { rank, failures, previous, next } = app.state.case_walk ? known.walk ?? { rank: null } : failure;
    const to = one => one.page === "run" ? app.href("run", one.state)
      : app.href("case", { record: app.state.record, ...place(one.state ?? one), ...pick(app.state, kept), ...one.state });
    const go = (href, sign, label) => href ? element("a", { class: "go", href, "aria-label": label, title: label }, sign) : element("span", { class: "go" }, sign);
    const walk = (label, before, said, after) => element("nav", { class: "walk", "aria-label": label }, go(...before), element("span", {}, said), go(...after));
    const at = several() && !course.part ? told(course) : [];
    const said = names => {
      if (course?.part) return inDraw(row, eventsOf(course, names));
      if (several()) return at.map(one => one.text).join(", ") || text.runName(course.run);
      const name = caseName(withNames(row, names));
      const title = healthy || !row.causes.length ? name : text.title(name, row.cause_sets ? 1 : row.causes.length);
      return scale?.factor ? resultsText.scale(quantityText(scale.factor, "ratio"), scale.fit, healthy ? undefined : title) : title;
    };
    // The list of a study names what failed, a cable by its ends, and the page that it opens says the same.
    const listed = app.state.case_walk && known.walk?.name && row.causes.length && !(healthy || scale || several() || course?.part || row.draw);
    const shown = listed ? text.title(known.walk.name, row.cause_sets ? 1 : row.causes.length) : said(names);
    const title = at.some(one => one.display)
      ? element("h1", {}, ...at.flatMap((one, index) => [index ? ", " : "",
        one.display ? tip(eventFields(one), one.text) : one.text]))
      : element("h1", { title: tipOf(said(addresses), shown) }, shown);
    const mark = group ? element("p", { class: "group" }, `${text.group.title}: `, element("strong", {}, group.label), ` · ${text.group.members(group.members)} `, element("a", { href: link({ failure_group: null }) }, text.group.clear)) : "";
    const one = kindOf(failure), whole = course?.whole_run;
    const place_in = whole ? walk(text.whole, [whole.previous && toEvent(whole.previous), "‹", text.previous(text.event)], text.nth(whole.position === null ? null : whole.position + 1, whole.total, crowded() ? text.period : text.event), [whole.next && toEvent(whole.next), "›", text.next(text.event)])
      : rank === null || several() ? "" : walk(app.state.case_walk ? text.studyList : text.back[one], [previous && to(previous), "‹", text.previous(one)], text.place(rank + 1, failures, one), [next && to(next), "›", text.next(one)]);
    return [whole ? strip(whole, course) : "", element("div", { class: "case-way" }, wayUp(), place_in), mark,
      element("div", { class: "head" }, title, course?.part ? element("span", { class: "since" }, withExact(event())) : ""),
      ofStudy(app.state.case_walk && known.walk || known.variant),
      course?.part && course.events.length > 1 ? eventList(course, names) : "",
      ...limits?.verdict ? verdictOf(limits).map(said => element("p", { class: `verdict ${limits.verdict}` }, said)) : []];
  }
  /** The variant of the study that has this case, and the seed of its draws. */
  const ofStudy = run => { const said = saidOf(run); return said ? element("p", { class: "variant" }, said) : ""; };
  /** The events of one part of a run, each with its time in the run and from the first. */
  const eventList = ({ events }, names) => element("ul", { class: "events", "aria-label": text.history.name }, ...events.map(one =>
    element("li", {}, element("a", { href: link({ at: one.at }), "aria-current": isSame(known.now, one.at) ? "true" : null }, eventName(one, names)), element("small", {}, withExact(one.at), exactNumber(one.at) > origin() ? ` (+${clock(one.at)})` : ""))));

  /** All volumes of the page in one unit. */
  function volumes() {
    const { time: course, units } = known.failure, volume = numberOf(course.volume);
    return readableReadingFormatter([volume === null ? null : { approx: volume, unit: [units.rate, units.time] },
      ...(course.works ?? []).flatMap(row => [row.lost, row.alone]), course.work_unknown]);
  }

  function workReadings(works, unknown) {
    if (!works.length && !(unknown?.approx > 0)) return "";
    const format = volumes(), show = value => format([{ value }])[0];
    const why = known.failure.time?.no_delivery_reason;
    const amount = item => element("td", { class: "number", title: item && exactText(item) },
      item == null ? why ? tip(element("span", {}, why.state), why.message) : notRecorded : show(item));
    return element("section", { class: "event-works" },
      works.length ? element("h3", {}, text.workReadings) : "",
      works.length ? element("table", { class: "facts", "aria-label": text.workReadings },
        element("thead", {}, element("tr", {}, ...[runText.plan, runText.lost, runText.alone].map((label, index) =>
          element("th", { scope: "col", class: index ? "number" : null }, index === 1 ? tip(element("span", {}, label), text.sharedLoss) : label)))),
        element("tbody", {}, ...works.map(row => element("tr", {},
          element("td", {}, row.label, row.events.length ? element("div", {},
            element("small", {}, row.events.map(({ at, kind }) =>
              [inRun(at), text.changes[kind]].filter(Boolean).join(" ")).join(", "))) : ""),
          amount(row.lost), amount(row.alone))))) : "",
      unknown?.approx > 0 ? element("p", { class: "note" }, `${runText.unknown} `,
        element("span", { title: exactText(unknown) }, show(unknown))) : "");
  }

  /** The loss of the whole run in small, with the part that the page shows. A click opens the part at that time. */
  function strip({ start, end, peaks }, course) {
    const most = Math.max(0, ...peaks ?? []), count = peaks?.length ?? 1, height = 26, x = at => (at - start) / (end - start) * count;
    const node = svgElement("svg", { class: "strip", viewBox: `0 0 ${count} ${height}`, preserveAspectRatio: "none", role: "img", "aria-label": text.whole },
      svgElement("rect", { class: "part", x: x(course.start), width: Math.max(1, x(course.end) - x(course.start)), height }),
      svgElement("path", { class: "peaks", d: (peaks ?? []).map((share, i) => share > 0 ? `M${i} ${height}v${-Math.max(2, share / most * (height - 2))}h1V${height}Z` : "").join("") }),
      svgElement("path", { class: "here", d: `M${x(course.start)} 0V${height}`, "vector-effect": "non-scaling-stroke" }));
    node.addEventListener("click", ({ clientX }) => {
      const box = node.getBoundingClientRect();
      app.move({ at: null, event: String(Math.max(start, Math.min(end, Math.floor(start + (clientX - box.left) / box.width * (end - start))))) });
    });
    const marks = known.run.ticks(start, end, host.clientWidth < 600 ? 3 : 6).filter(one => one.at < end).map(one => {
      const mark = element("span", {}, one.text);
      mark.style.setProperty("left", `${(one.at - start) / (end - start) * 100}%`);
      return mark;
    });
    return element("div", { class: "whole-run" }, node, element("div", { class: "scale", "aria-hidden": "true" }, ...marks, element("span", { class: "unit" }, text.chart.time(known.run.unit))));
  }
  /** What each drawn demand offers in this draw, against its mean. */
  const drawnDemands = ({ total, rows }) => element("section", {}, element("h3", {}, text.factors.title(total)),
    element("table", { class: "facts", "aria-label": text.factors.title(total) }, element("thead", {}, element("tr", {}, element("th", {}, text.factors.demand), element("th", { class: "number" }, text.factors.factor))),
      element("tbody", {}, ...rows.map(one => element("tr", {}, element("td", {}, one.address), element("td", { class: "number" }, quantityText(one.factor, "ratio")))))),
    total > rows.length ? note(text.factors.first(rows.length, total), text.factors.firstTip) : "");
  /** The list that this failure belongs to, or the Run that opened this event. */
  function results() {
    const { state } = app, { failure } = known, { record } = state;
    if (failureKey(state) !== known.key) return up(without(state, "above", ...object));
    if (failure.scale) return { page: "results", state: { record, ...pick(state, compared) } };
    if (several() || state.run_above) return failure.row.failure && failure.time ? recordedRun(state, failure.time) : runOf({ ...state, run: state.run ?? failure.run });
    return { page: "results", state: { record, question: failure.list.question, study: failure.list.study || null, ...pick(state, compared) } };
  }

  /** The value of a figure. A state that stands where there is no number is small. */
  const small = (reading, shown) => numberOf(reading) === null ? element("small", {}, shown) : shown;
  /** The same with what the reading lacks in a tooltip. */
  const figure = (reading, shown) => tip(element("span", {}, small(reading, shown)), ...lackingTip(reading));
  function figures(now) {
    const { row, healthy, reference, time: course, units, is_healthy: whole } = known.failure, base = reference?.loss?.share ?? 0, { after, simulated, readings } = row, last = simulated ?? after;
    if (row.failure && !course) return element("p", { class: "note", role: "status" }, row.failure);
    const placed = highest(now), least = calmName(whole ? healthy?.held : reference?.kind);
    const calm = base > 0 ? [reference.reading] : [], share = reading => figure(reading, readingText(reading));
    const placedLoss = row.failure ? tip(element("small", { class: "placement-reason" }, text.notCalculated), row.failure) : share(readings.after);
    if (whole && !row.failure) return element("div", { class: "figures" }, metric(least, placedLoss), placed);
    // While traffic is still lost at the end, the volume grows with the time of the simulation, which stands below it. An event of
    // a run begins with it, and so does a simulated case of a study, which had this volume in its list.
    const amiss = numberOf(course?.volume), first = course?.whole_run || ofStudyOverTime(), lost = (ofStudyOverTime() ? amiss !== null : amiss > 0 && !(last?.lost > 0)) ? metric("lost_volume", element("span", { title: volumeExactly(amiss, units.rate, units.time) },
      readingText(course.volume, { format: volumes(), unit: [units.rate, units.time] })), { below: course.whole_run ? null : text.volumeIn(lasts(course.duration)) }) : "";
    const [lacks, { lines = [], scroll }] = lackingTip(readings.after), settled = metric("loss_after", row.failure ? placedLoss : tip(element("span", {}, small(readings.after, readingText(readings.after))),
      [lacks, row.traffic_changes === false ? null : placedTraffic(row.traffic_changes)].filter(Boolean).join(" "), { lines: [...lines, ...exactEnd(readings.after, readings.simulated)], scroll }));
    const during = stands() && !course ? "" : metric("loss_before", known.failure.ask && (!row.failure || !course) ? known.follow = followButton() : share(readings.during));
    // An event of a run is told in the order of time, and a failure by what it leaves.
    return element("div", { class: "figures" }, ...first ? [lost, during, settled] : [settled, during],
      differs(row) ? metric("loss_simulated", share(readings.simulated)) : "",
      course ? metric("convergence", figure(readings.convergence, readingText(readings.convergence, { write: one => time(one, units.time), unit: units.time })), { below: lastChange(course.last_change) }) : "", ...ofStudyOverTime() ? [] : calm.map(one => metric(least, share(one))),
      first ? "" : lost, after?.excused > 0 ? metric("excused", amount(after.excused, units.rate)) : "", placed, app.state.case_walk && !ofStudyOverTime() ? frequency(known.walk?.often) : "");
  }
  /** Whether this is a simulated case out of the list of a study, not an event of a run. */
  const ofStudyOverTime = () => Boolean(app.state.case_walk && known.failure.time && !known.failure.time.whole_run);
  /** What the loss is called that this case is compared with. */
  const calmName = kind => references[kind] ?? (known.failure.row.draw ? "loss_mean_demand" : "loss_healthy");
  /** Up to where a run that was stopped has the numbers above. */
  function stopped() {
    const { time: course } = known.failure;
    return !course || course.complete ? "" : element("p", { class: "note stopped" }, text.stopped(lasts(simulated(course)), lasts(course.horizon)));
  }
  /** The time that a run covers, also when the page shows one event of it. */
  const simulated = course => course.whole_run ? course.whole_run.end - course.whole_run.start : course.duration;
  /** How often the variant has this case, over all its runs, as the list of the study counts it. */
  const frequency = often => often ? element("div", { class: "metric", role: "group", "aria-label": text.often.title },
    element("div", { class: "metric-name" }, oftenName(often, { class: "metric-label" })),
    element("output", { class: "metric-value" }, oftenText(often))) : "";
  const oftenText = often => [often.total ? text.often.of(often.times, often.total, often.together) : percent(often.share),
    often.kindCount > 1 && text.often.kinds(often.kindCount)].filter(Boolean).join(" · ");
  /** Its name says in the tooltip which kinds of failure are counted together, and how often this run alone has the case. */
  const oftenName = ({ kinds, runs }, options = {}) => {
    const { weight } = known.failure;
    return tip(element("span", options, text.often.title), text.often.tip(runs), { lines: [...kinds.length ? [[text.often.kind, kinds.join(", ")]] : [], ...runs > 1 && weight?.kind === "occurrences" ? [[text.often.run, text.weight.draws(weight.amount, weight.total)]] : []] });
  };
  /** Whether the simulation ended with another loss than the placement has, as far as a page writes that. */
  const differs = ({ simulated, after, readings }) => Boolean(simulated) && (!after || apart(readings.simulated, readings.after));

  /** What else is known of this case. It opens on demand and stays open. */
  function more() {
    const { row, reference, time: course, units, weight, same_loss: same, demand_factors: factors, kind, stretch_share: share } = known.failure, one = caseWord(kind);
    if (row.failure && !course) return "";
    const to = found => app.href("case", { record: app.state.record, ...place(found), ...pick(app.state, kept) });
    const span = ({ start, end }) => text.span(known.axis.text(start), known.axis.text(end));
    const often = ofStudyOverTime() ? known.walk?.often : null;
    const facts = [
      ...ofStudyOverTime() && reference?.loss?.share > 0 ? [[metricName(calmName(reference.kind)), readingText(reference.reading)]] : [],
      ...often ? [[oftenName(often), oftenText(often)]] : [],
      ...weight ? [[tip(element("span", {}, text.weight.title), text.weight.tip), [weight.kind === "occurrences" ? text.weight.draws(weight.amount, weight.total) : percent(weight.share), weight.study].filter(Boolean).join(" ")]] : [],
      ...row.stretch ? [[metricName("case_stretch", { share }), text.times(row.stretch)]] : [],
      ...row.during?.interval ? [[metricName("loss_before"), span(row.during.interval)]] : [],
      ...row.after?.interval ? [[metricName("loss_after"), span(row.after.interval)]] : [],
      ...row.simulated && !differs(row) ? [[metricName("loss_simulated"), figure(row.readings.simulated, readingText(row.readings.simulated))]] : [],
      ...course ? [[text.simulatedTime, course.complete ? lasts(simulated(course)) : text.ofTime(lasts(simulated(course)), lasts(course.horizon))]] : [],
      ...course?.static?.after ? [[text.when.after, element("a", { href: app.href("case", { record: app.state.record, ...place(course.static), ...pick(app.state, compared) }) }, text.twin(course.static.question, percent(course.static.after.share)))]] : [],
      ...factors?.total === 1 ? [[text.factors.demand, text.factors.of(factors.rows[0].address, quantityText(factors.rows[0].factor, "ratio"))]] : row.draw?.traffic ? [[text.factors.demand, text.factors.traffic(quantityText(row.draw.traffic, "ratio"))]] : [],
      ...same?.next && !app.state.case_walk ? [[text.same, element("a", { href: to(same.next) }, text.sameLoss(same.failures, one))]] : [],
    ];
    const parts = [...facts.length ? [element("dl", { class: "object" }, ...facts.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)]))] : [], ...factors?.total > 1 ? [drawnDemands(factors)] : [], ...course?.history.total ? [history(course)] : []];
    if (!parts.length) return "";
    const node = element("details", { class: "more", open: known.opened ? "" : null }, element("summary", {}, text.more), ...parts);
    node.addEventListener("toggle", () => { known.opened = node.open; });
    return node;
  }
  /** While its simulation runs, the button says so and does nothing. */
  function followButton() {
    const going = Boolean(app.running) && known.going === known.key;
    return button(going ? text.simulate.going : text.simulate.run, follow, { disabled: going ? "" : null });
  }
  async function started() {
    const { key } = known, visit = shown;
    known.going = key;
    known.follow?.replaceWith(known.follow = followButton());
    try { await visit(app.ended()); } catch { return; }  // The page shows another failure, or shows this one anew.
    known.going = null;
    if (known.follow?.isConnected) known.follow.replaceWith(known.follow = followButton());
  }
  /** Asks for the question over time about this failure, and shows it before anything is written. */
  function follow() {
    const { key } = known, still = () => key === failureKey(app.state);
    if (!still()) return null;
    const { row, asked_set: one } = known.failure, called = withNames(row, known.names ?? addresses), title = failureName(one ? { ...called, cause_sets: [one] } : called);
    return simulate(app, { ...known.failure, still, started, equal: one ? row.cause_sets.length : 0 }, `${text.simulate.run}: ${title}`, shown).catch(error => { if (error.name !== "AbortError") app.say(error.message); });
  }
  /** What a loss of this case is compared with: its name in a column and beside the dashed line. */
  const withoutName = kind => known.failure.row.draw && !(kind in text.without) ? text.loss.mean : text.without[kind] ?? text.loss.healthy;
  const withoutSteps = ({ reference, time: { start, end } }) => reference?.course.length ? reference.course : reference?.loss ? [{ start, end, share: reference.loss.share }] : [];
  /** Up to where the dashed line is known, if it ends before this part of the run does, and why. */
  function withoutUntil({ reference }) {
    const { kind: until, at } = reference?.until ?? {}, name = withoutName(reference?.kind), words = text.withoutUntil;
    if (!until) return null;
    const kind = until === "changed" && at <= origin() ? "at_once" : until;
    return { why: words.why[kind], said: kind === "not_recorded" ? words.notRecorded(name) : kind === "changed" || kind === "not_reached" ? words.until(name, known.axis.text(at)) : words.unknown(name) };
  }
  /** The highest link utilization in the network that is shown. Until the server has answered a time, nobody knows it. */
  function highest(now) {
    const { row, time: course, is_healthy: whole } = known.failure, one = whole || !course && now === "after" ? row : now === known.seen ? known.moment : null;
    // Without a run the case itself is the network after convergence.
    const when = whole || !course && now !== "before" ? null : inWords(now);
    const reason = known.momentError && element("small", { class: "placement-reason", role: "alert" }, known.momentError);
    if (!one) return metric("utilization", reason || element("span", { "data-moment-wait": "" }, "…"), { below: when });
    return one.utilization ? metric("utilization", figure(one.utilization, readingText(one.utilization)), { below: reason || fullestName(one.fullest, when) }) : reason || "";
  }
  /** The moment that is shown, as it stands after a name. */
  function inWords(now) {
    const { time: course, before_mean_demand: mean } = known.failure;
    const said = now === "before" ? mean ? text.when.mean : course?.part ? text.when.beforeEvent : text.when.before : now === "after" ? stands() ? text.when.draw : text.when.after : text.when.now(known.axis.text(onAxis(now)));
    return said[0].toLowerCase() + said.slice(1);
  }
  /** The FIB update that ended the convergence. It opens the FIB of its node at that time. */
  function lastChange(found) {
    if (!found) return null;
    const { node } = known.names ?? addresses, { at, to, others } = found, said = one => { const name = to === null ? one(found.node) : text.flow(one(found.node), one(to)); return others ? text.tied(name, others) : name; };
    return element("a", { href: link({ tab: "fib", node: found.node, at }), title: [text.lastChange, tipOf(said(one => one), said(node))].filter(Boolean).join("\n") }, said(node));
  }
  function fullestName(found, when) {
    if (!found?.share) return when;
    const { from, to, ties, label } = found, { node } = known.names ?? addresses, named = flow => label ? `${flow} · ${label}` : flow, tied = flow => ties ? text.tied(named(flow), ties) : named(flow), said = tied(text.flow(node(from), node(to))), below = when ? text.at(said, when) : said, title = tipOf(tied(text.flow(from, to)), said);
    return title ? element("span", { title }, below) : below;
  }

  /** All events of a run with several. */
  const history = ({ history: { rows, total } }) => element("section", {}, element("h3", {}, text.history.title(total)), element("table", { class: "facts", "aria-label": text.history.name },
    element("tbody", {}, ...rows.map(one => element("tr", {}, element("td", { class: "number" }, element("a", { href: link({ at: one.at }) }, withExact(one.at))), element("td", {}, one.display ? tip(eventFields(one), one.text) : one.text))))),
  total > rows.length ? element("p", { class: "note" }, text.history.first(rows.length)) : "");

  function link(change) {
    const next = { ...app.state, ...change };
    if ("at" in change) next.event = null;
    // A path that is asked for is shown, whatever color the map had.
    if (Object.hasOwn(change, "demand")) {
      next.demand_part = change.demand_part;
      if (change.demand) next.layer = null;
    }
    return app.href("case", next);
  }

  /** A verdict is of the state that a placement judges: after convergence, or without failures if nothing failed. */
  const isJudged = now => now === (known.failure.is_healthy ? "before" : "after");

  function panel(state, now) {
    const { failure, moment, network } = known, tab = chosenTab(partsOf(failure), state);
    const group = readNodeGroup(state.node_group), names = group ?? (state.place && network ? nodesAt(network, state.place) : null);
    const collection = names && { name: group ? sharedName(group) ?? text.objects.group : state.place, place: !group, nodes: names,
      enter: map ? () => map.open(placeOf(map.index, { kind: "nodes", address: names })) : null };
    const all = { moment, network, units: failure.units, course: failure.time, link, clock: at => alongRun() ? withExact(at) : clock(at), now, node: state.node, names: known.names, find, words: (state.find ?? "").toLowerCase().split(/\s+/).filter(Boolean) };
    const address = readWireKey(state.wire), key = address && wireKey(address);
    const chosen = identity => key === wireKey(identity);
    const details = known.details, wire = address && details?.wires.find(one => chosen(one.identity));
    const panels = {
      limit: () => limitPanel({ ...all, scale: failure.scale, chosen }),
      loss: () => moment?.failure ? [note(text.notCalculated, moment.failure)] : [
        ...limitsPanel({ ...all, limits: isJudged(now) ? failure.limits : null, chosen: demandChoice(state), findLate: () => app.move({ late: 1 }) }),
        ...moment ? lossPanel({ ...all, chosen: demandChoice(state), without: withoutName(moment.reference) }) : [],
        workReadings(failure.time?.works ?? [], failure.time?.work_unknown),
      ],
      demands: () => demandsPanel({ ...all, chosen: moment?.path?.leaf }), path: () => moment ? pathPanel({ ...all, update: known.update }) : [],
      nodes: () => [
        ...!state.node && state.place && !collection ? [note(text.nodes.all, text.allNodes(state.place))] : [],
        ...nodesPanel({ ...all, collection }),
      ],
      fib: () => nodesPanel({ ...all, collection, fib: true, when: !moment ? null : moment.phase === "before" ? inWords(now) : known.axis.text(onAxis(now)) }),
      links: () => linksPanel({ ...all, network: details, chosen, wire, wireGroup: readWireGroup(state.wire_group), cable: state.cable, inventory: known.inventory, detailError: address || state.cable ? known.detailTooLarge ?? known.detailError : null, either: failure.row.cause_sets && failureName(withNames(failure.row, known.names ?? addresses)), compute: () => app.move({ loads: 1, layer: "utilization" }) }),
    };
    return panels[tab]();
  }

  /** The box that filters the table below it. `found` is what the server or the page has found, and `total` counts without it. */
  function find(found, total) {
    const { state } = app;
    if (total <= few && !state.find) return "";
    const box = input({ type: "search", value: state.find ?? "", placeholder: text.find, "aria-label": text.find });
    box.addEventListener("input", () => {
      clearTimeout(typing);
      typing = setTimeout(() => app.move({ find: box.value.trim() || null, link_offset: null }, { replace: true }), 250);
    });
    return element("div", { class: "find" }, box, state.find ? element("span", { class: "note", role: "status" }, found ? text.found(found) : text.nothing) : "");
  }

  /** When the elements of several events were down, in the order of time. */
  function outages({ part, events }) {
    const failures = part ? events.filter(one => ["failed", "repaired", "outage_start", "outage_end"].includes(one.event)) : [];
    if (failures.length < 2) return [];
    const found = new Map();
    for (const one of failures) {
      const name = nameOf([one], known.names ?? addresses), row = found.get(name) ?? { name, start: null, end: null }, ends = ["repaired", "outage_end"].includes(one.event);
      if (ends) row.end = exactNumber(one.at); else { row.start ??= exactNumber(one.at); row.end = null; }
      found.set(name, row);
    }
    return [...found.values()];
  }

  /** The page of another failure. The map of the network stays. */
  function build() {
    const { failure } = known;
    timeline?.destroy();
    timeline = failure.time?.course.length ? createTimeline({
      course: failure.time, down: outages(failure.time), without: withoutSteps(failure), withoutName: withoutName(failure.reference?.kind), withoutUntil: withoutUntil(failure), unit: failure.units.time, axis: known.axis,
      onTime(when, last) {
        // The marker follows the pointer. The network of that time is asked for when it rests.
        const at = before(when);
        clearTimeout(waiting);
        timeline.show(when, known.update);
        if (last) choose(at, { replace: true }); else waiting = setTimeout(() => choose(at, { replace: true }), 120);
      },
      onStep: by => step(by, known.now),
      onPick(update) {
        // The network that the update ended. The next event can end a loss of this one, and its time is not in this part.
        app.move({ ...demandAddress(update.leaf), node: update.node, tab: "path", layer: null, at: (beside(instants(), update.at, -1) ?? instants()[0]).exact, event: null });
      },
    }) : null;
    scene = { top: element("div", { class: "case-top" }), phases: element("div", {}), parts: element("div", { class: "side-tabs" }), panel: element("div", { class: "side-body", tabindex: "-1" }), mapRoom: scene?.mapRoom ?? element("div", { class: "map-room" }) };
    host.replaceChildren(scene.top, element("div", { class: failure.time ? "scene" : "scene static" }, element("div", { class: "course" }, scene.phases, timeline?.node ?? "", failure.time && !failure.time.loss_recorded ? note(text.chart.unknown, failure.time.no_delivery_reason?.message) : ""), scene.mapRoom,
      element("div", { class: "side" }, scene.parts, scene.panel)));
  }

  /** The time that the part below the tabs is of. The recovery of all demands and the updates of all FIBs are of the whole
   * failure, and the FIB of a node has the time in its head. */
  const said = now => known.failure.time && !["demands", "fib"].includes(chosenTab(partsOf(known.failure), app.state)) && known.moment && known.moment.phase !== "before" ? [element("p", { class: "note moment" }, text.when.now(known.axis.text(onAxis(now))))] : [];

  function drawPanel(state, now) {
    scene.panel.replaceChildren(...said(now), ...panel(state, now));
    nameCard(scene.panel);
  }

  /** What needs only the failure and the address. It follows a choice at once, so that the next one starts from there. */
  function drawChoice(now) {
    known.now = now;
    scene.top.replaceChildren(...head(), recordNotice(app, known.notice), figures(now), stopped(), more());
    scene.phases.replaceChildren(phases(now));
    scene.parts.replaceChildren(tabs(app, "case", partsOf(known.failure), { label: text.parts }));
    timeline?.show(onAxis(now), known.update);
  }

  /** Until the server has answered the choice, what it said of the one before leaves the page and the map. */
  function leaveChoice(state, stays) {
    clearTimeout(fading);
    const now = stays ? momentOf(state) : null;
    if (stays) keepFocus(host, () => drawChoice(now));
    else {
      keepFocus(host, () => {
        scene.top.querySelector(".up").replaceWith(wayUp());
        scene.parts.replaceChildren(tabs(app, "case", partsOf(known.failure), { label: text.parts }));
      });
      leaveNow(host, ofFailure);
    }
    if (stays && known.moment && now === known.seen) {
      // The links of the part below the tabs lead on from the present address too. A part that changes is hidden.
      if (ofPanel.every(name => (known.state[name] ?? null) === (state[name] ?? null))) keepFocus(host, () => drawPanel(state, now));
      return;
    }
    // The recovery of all demands is of the whole failure.
    if (chosenTab(partsOf(known.failure), state) !== "demands") leaveNow(host, ".side-body");
    fading = setTimeout(() => map?.clear(), leaving);
  }

  function draw(state, now) {
    waits(false);
    clearTimeout(fading);
    settle(host);
    known.state = state;
    const { failure, moment } = known;
    const updates = failure.time?.last_updates.filter(one => sameDemand(one.leaf, moment?.path?.leaf));
    known.update = updates?.find(one => one.node === state.node) ?? updates?.[0] ?? null;
    keepFocus(host, () => { drawChoice(now); drawPanel(state, now); });
    drawMap(state);
  }

  function drawMap(state) {
    if (!map) {
      if (known.mapError) scene.mapRoom.replaceChildren(mapNotice(known.mapError));
      return;
    }
    if (map.node.parentNode !== scene.mapRoom) scene.mapRoom.replaceChildren(map.node, finder.node);
    const { failure, moment } = known;
    map.mark([...failure.group?.wires ?? [], ...limiting(failure)].map(wireKey));
    const shows = moment ? drawn(moment, demandChoice(state), known.names) : {};
    map.show(shows);
    // The path and the loads color the map by themselves. The colors of the network come only when they are chosen.
    const plain = !state.layer && !shows.path && !shows.loads;
    looks = { plain };
    map.overlays(resultOverlays(state));
    map.layer(plain || state.layer === "none" ? null : state.layer);
    map.select(chosenObject(state));
  }
  const mapNotice = message => element("p", { class: "note", role: "status" }, message, " ",
    element("a", { href: link({ tab: "links", ...wireAddress(null), loads: null, link_offset: null }) }, text.linkInventory));

  function selectedWire({ wire }) {
    const identity = readWireKey(wire);
    if (!identity) return null;
    const key = wireKey(identity);
    return known.network.wires.find(one => wireKey(one.identity) === key);
  }

  /** What the address has chosen, as an object of the map. */
  function chosenObject({ node, node_group, wire, wire_group, place, cable }) {
    const { network } = known, isStone = name => network.physical.some(one => one.address === name);
    if (node) return { kind: "node", address: node };
    if (wire) {
      const chosen = selectedWire({ wire });
      return chosen ? { kind: "wire", address: chosen.identity } : null;
    }
    const wires = readWireGroup(wire_group);
    if (wires) return { kind: "wires", address: wires };
    if (cable) return isStone(cable) ? { kind: "physical", address: cable } : null;
    if (place) return isStone(place) ? { kind: "physical", address: place } : null;
    const nodes = readNodeGroup(node_group);
    return nodes ? { kind: "nodes", address: nodes } : null;
  }
  /** Where a node opens: with its forwarding table, or without routes among the nodes. */
  const nodeTab = () => known.failure.time?.routes ? "fib" : "nodes";
  const move = change => app.move({ ...Object.fromEntries(object.map(name => [name, null])), ...change });

  function selected(found) {
    if (!found) { move({}); return; }
    const address = addressOf(found);
    if (address) enterCard(scene.panel, move(address));
  }
  function addressOf({ kind, address }) {
    if (kind === "node") return { tab: nodeTab(), node: address };
    if (kind === "nodes") return { tab: "nodes", node_group: tupleKey(address) };
    if (kind === "wire") return { tab: "links", ...wireAddress(address) };
    if (kind === "wires") return { tab: "links", wire_group: tupleKey(address) };
    const physical = known.network.physical.find(one => one.address === address);
    return !physical ? null : isCable(physical) ? { tab: "links", cable: address } : { tab: "nodes", place: address };
  }

  // The answers -------------------------------------------------------------------------------------------------------
  const within = (at, { start, end }) => exactNumber(at) >= start && exactNumber(at) < end;
  const isIn = (at, course) => {
    // Without its changes of routes a run is shown whole until the address names a time, and then in parts.
    if (course?.part && !course.routes || course?.has_parts) return at === null ? course.has_parts : course.part && within(at, course);
    return !course?.part || at === null || within(at, course);
  };

  function refuse(said) {
    clear();
    host.replaceChildren(element("p", { class: "empty", role: "alert" }, said));
    return said;
  }

  async function show(state, visit) {
    shown = visit;
    const demand = demandChoice(state);
    if ((state.demand !== undefined || state.demand_part !== undefined) && !demand) return refuse(text.address.demand);
    if (state.whole_demand !== undefined && (!state.whole_demand || demand)) return refuse(text.address.wholeDemand);
    if (state.link !== undefined || (state.wire !== undefined && !readWireKey(state.wire)) ||
        (state.wire_group !== undefined && !readWireGroup(state.wire_group))) return refuse(text.address.wire);
    if (state.node_group !== undefined && !readNodeGroup(state.node_group)) return refuse(text.address.nodes);
    const { record } = state, { question, study, ...one } = asks(state), group = state.failure_group ?? null, key = failureKey(state);
    // Until the answer comes, the page still shows another failure or another event, and nothing can be done with that one.
    const chosen = state.at && !isWord(state.at) ? state.at : state.event ?? null, stays = known.key === key && isIn(chosen, known.failure.time);
    waits(Boolean(known.key) && !stays);
    clearTimeout(waiting);
    const empty = notice => {
      clear();
      host.replaceChildren(upLink(app, back(state) ?? recordResults(state), text.scale.back),
        notice ? recordNotice(app, notice) : element("p", { class: "empty" }, text.none));
    };
    if (!record) { empty(null); return; }
    const { id, revision } = visit.record;
    if (record !== known.record || revision !== known.revision) { clear(); host.replaceChildren(); }
    known.momentError = null;
    if (known.failure) leaveChoice(state, stays);
    const notice = known.id === id ? known.notice : await visit(recordStatus(visit));
    if (notice?.empty || !question || Object.values(one).some(Number.isNaN)) {
      empty(notice);
      return;
    }
    const ask = (view, more) => visit.request("/screens/record", { id, revision, view, ...more });
    const named = { question, study, ...one };
    // The server reads the record again when the file has changed or another one was open.
    if (known.id !== id || known.revision !== revision) {
      clear();
      Object.assign(known, { id, record, revision, notice });
    }
    const late = Boolean(state.late), walkKey = state.case_walk ? JSON.stringify([key, state.above, state.case_walk]) : null;
    const readWalk = walkKey && known.walkKey !== walkKey;
    // The cases of one run that one page has opened have one variant.
    const above = state.above ?? state.run_above, variantKey = above ? JSON.stringify([above, state.question]) : null;
    if (known.key !== key || known.late !== late || !isIn(chosen, known.failure.time)) {
      let failure;
      try { failure = await visit(ask("failure", { ...named, ...chosen ? { at: chosen } : {}, ...group ? { failure_group: group } : {}, ...late ? { late } : {} })); } catch (error) {
        // The case that was shown does not stay under the address of one that is refused.
        if (error.name !== "AbortError") { clear(); host.replaceChildren(upLink(app, up(state), text.scale.back)); }
        throw error;
      }
      // An address without a case or a run means the largest scale of the question, or else its first failure.
      if (!Object.keys(one).length && !failure.scale) { app.move(place(failure), { replace: true }); return; }
      failure.time?.last_updates.forEach(update => { update.when = exactNumber(update.at); });
      Object.assign(known, { key, late, failure, moment: null, seen: null, update: null, ...known.walkKey !== walkKey ? { walk: null } : {} });
      if (failure.time) known.run = runOfTimes(failure);
      known.axis = failure.time ? axis() : null;
      keepFocus(host, () => { build(); drawChoice(momentOf(state)); });
    }
    const now = momentOf(state), routed = known.failure.time?.routes, tab = chosenTab(partsOf(known.failure), state);
    const leaf = demand ?? (!state.whole_demand && routed ? known.failure.time.last_updates[0]?.leaf : undefined);
    const loading = host.querySelector("[data-moment-wait]");
    known.moment = await visit(whileReading(visit, () => ask("failure_moment", {
      ...named, at: now, ...isWord(now) && (state.event ?? event()) ? { event: state.event ?? event() } : {}, ...state.loads ? { loads: true } : {}, ...state.find ? { query: state.find } : {}, ...state.all ? { limit: every } : {}, ...leaf ? { leaf } : {}, ...state.node && (tab === "fib" || tab === "nodes" && !routed) ? { node: state.node } : {},
      ...state.whole_demand ? { demand: state.whole_demand } : {}, ...tab === "nodes" && (routed || !state.node) || tab === "fib" && !state.node ? { list_nodes: true } : {},
    }), reason => {
      if (loading) readingEnds(loading, reason);
      known.momentError = reason;
      waits(false);
    }));
    known.seen = known.moment ? now : null;
    known.inventory = null;
    known.detailError = null;
    if (known.walkKey !== walkKey) known.walk = null;
    if (known.variantKey !== variantKey) known.variant = null;
    draw(state, now);
    if (!map && !known.mapError) {
      try {
        const network = recordNetworkOf(await visit(ask("record_map")));
        known.names = namesOf(network);
        known.network = {
          nodes: network.nodes.map(one => ({ address: one.id, site: one.place, is_leaf: true })),
          wires: network.links.map(one => ({ identity: one.wire })),
          physical: [...network.places.map(one => ({ address: one.id, ends: null, segments: [] })),
            ...network.cables.map(one => ({ address: one.id, ends: one.ends, segments: one.segments }))],
        };
        finder = createFinder({ network: known.network, names: known.names, choose: change => move(change.node ? { ...change, tab: nodeTab() } : change), demands: (query, limit) => shown.request("/screens/record", { id: known.id, revision: known.revision, view: "failure_demands", ...asks(app.state), query, limit }) });
        map = createMap(element("div", {}), { network, layers: resultOverlays(state), legendBelow: true,
          drawingFallback: () => mapNotice(text.mapTooLarge), onSelect: selected, onLayer: ({ color, hidden, stacked }) => {
          const next = { layer: color === null ? looks.plain ? null : "none" : color ?? null, ...chosenOverlays({ hidden, stacked }) };
          // The address is ahead of the drawing while the page is read for the choice before.
          if (Object.entries(next).some(([key, value]) => value !== (app.state[key] ?? null))) app.move(next, { replace: true });
        } });
      } catch (error) {
        if (error.name === "AbortError" || error.code === "record_changed") throw error;
        if (error.code === "too_large") known.mapError = text.mapTooLarge;
        else scene.mapRoom.replaceChildren(mapNotice(error.message));
      }
      // The names of the places and the links of the parts come with the map.
      if (map) draw(state, now);
    }
    drawMap(state);
    if (tab === "links") {
      known.inventory = await visit(ask("record_links", {
        ...state.find ? { query: state.find } : {}, ...state.link_offset ? { offset: Number(state.link_offset) } : {},
      }));
      if ((state.wire || state.cable) && !known.details && !known.detailTooLarge) {
        try {
          known.details = await visit(ask("network"));
        } catch (error) {
          if (error.name === "AbortError" || error.code === "record_changed") throw error;
          if (error.code === "too_large") known.detailTooLarge = [text.mapTooLarge, error.message];
          else known.detailError = [error.message];
        }
      }
      keepFocus(host, () => drawPanel(state, now));
    }
    // The list comes last: the server may have to read every record of the study for it.
    const readVariant = variantKey && known.variantKey !== variantKey;
    if (readWalk || readVariant) {
      const find = name => app.files.find(name, visit);
      try {
        if (readWalk) {
          known.walk = await visit(studyWalk(state, visit, { href: (page, values) => app.href(page, values), find }));
          known.walkKey = walkKey;
        }
        if (readVariant && !known.walk) {
          known.variant = await visit(runAbove({ above, revision: known.revision, question: state.question }, visit, find));
          known.variantKey = variantKey;
        }
      } catch (error) {
        if (error.name === "AbortError") throw error;
        app.say(error.message);
      }
      draw(state, now);
    }
  }
  /** The failure or the event before this one (-1) or after it (1), for the arrow keys. */
  const next = by => { const link = scene?.top.querySelectorAll(".case-way .go")[by < 0 ? 0 : 1]; return link?.href && !link.closest("[data-old]") ? readAddress(new URL(link.href).hash) : null; };
  return { numbers: [[ofFailure, ["question", "study", "case", "run", "failure_group"]], [".side-body", ofPanel]], show, beside: next, drawing: () => map?.node, up: state => holds(state) || state.above || !known.failure ? up(state) : results() };
}
