// The results of a record: what each failure of one element loses, the worst first. A tab is a list of failures, or a
// question that has none. What has no answer and the limits that are broken stand on top, and all answers in words below.
// Address: record, or file (the model whose newest results open) and stopped (its run that ended before a record),
// question and study (the list), answer (a question without a list), find (words to look for), all,
// list, which shows the list also when its only run would open at once, and versus (the record beside it) with its revision.
import { notRecorded } from "../../metrics/text.js";
import { button, element, input, keepFocus, placesOf, segmented, select } from "../../frame/controls.js";
import { exactText, svgElement as svg } from "../../dom.js";
import { axisPercent, percent, quantityReadingText, quantityText, readableQuantities, readableReadingFormatter } from "../../quantity.js";
import { jobMessage } from "../../frame/jobs.js";
import { isRecordChange, recordNotice } from "../../frame/record.js";
import { readingEnds, whileReading } from "../../frame/visit.js";
import { opensRow, tip } from "../../frame/tips.js";
import { metric as plainMetric, metricName } from "../../metrics/metric.js";
import { metricText, placedTraffic } from "../../metrics/text.js";
import { apart, exactEnd, exactShares, greatest, leftOut, lacking, lackingTip, numberOf, readingText, readingTexts } from "../../metrics/reading.js";
import { roundingText } from "../../metrics/rounding.js";
import { ticks, time } from "../../metrics/values.js";
import { isStudy } from "../study/running.js";
import { text as studyText } from "../study/text.js";
import { simulate } from "../case/simulate.js";
import { answerFacts, answerLine } from "./answers.js";
import { outcome, runLabels, savedAt, nameSavedFiles, watchRunLabels, withDifference } from "./labels.js";
import { text } from "./text.js";

const first = 40, every = 1000, few = 3, pause = 700;
const note = (shown, explanation, options) => explanation || options?.lines?.length
  ? tip(element("span", {}, shown), explanation, options) : shown;
const readingNote = (reading, shown) => note(shown, ...lackingTip(reading));
const newest = count => note(text.truncated(count), text.truncatedHelp);
/** A row of a plan for the list of runs. A record that is not the one of the plan says so in place of its state. */
export function planned({ row, record, revision, status, issues: [issue] }) {
  const reason = issue?.rule === "record-reading" ? text.reading : studyText.left.records[issue?.rule];
  return { name: row, record, content_sha256: revision, status: reason ?? status ?? issue.message };
}
/** The name of one failed element. The nodes do not name a link that has others beside it. */
export const causeName = one => !one.ends ? one.address : one.parallel ? `${text.between(...one.ends)} (${one.address})` : text.between(...one.ends);
const drawn = kind => kind === "demand" || kind === "demand_and_failure";
/** The word for one case of a list of this kind. */
export const caseWord = kind => drawn(kind) ? text.one.draw : text.one.failure;
/** The name of a case: what failed in it, which draw of the demand it is, or both. */
export function caseName(row) {
  const { draw } = row;
  if (!draw) return failureName(row);
  if (draw.number === null) return draw.with_failures ? text.draw.healthy(failureName(row)) : text.draw.mean;
  return draw.with_failures ? text.draw.both(draw.number, failureName(row)) : text.draw.name(draw.number);
}
/** The name of what failed: the elements that failed together, or each of the failures that leave the same network. */
export function failureName({ causes, cause_sets: sets, standing }) {
  const together = found => found.map(causeName).join(" + ");
  if (!sets) return together(causes) || (standing ? standing[0].toUpperCase() + standing.slice(1) : text.healthy);
  // Each of these failures alone leaves the same network, so they are one case.
  return [...sets.slice(0, few).map(found => together(found.map(i => causes[i]))), ...sets.length > few ? [text.others(sets.length - few)] : []].join(text.or);
}

/** What the figures of the page are called in a comparison of two records, and how the page writes them. */
const figuresOf = { loss_after: "after", loss_before: "during", loss_simulated: "simulated", convergence: "convergence", loss_healthy: "healthy", loss_mean_demand: "healthy", loss_outages: "healthy", loss_works: "healthy", loss_outages_works: "healthy", utilization: "fullest", case_stretch: "stretch", excused: "excused" };
const fileName = path => path.split("/").at(-1).replace(/\.ya?ml$/, "");
/** What the page calls the second record: another run of this model, or the file of another one. */
function nameOther({ model, name }, own) {
  if (!model) return name;
  if (model === own) return text.otherRun;
  return own && fileName(model) === fileName(own) ? model : fileName(model);
}

/** Whether a placement has only the network without failures. Its answer in words is the whole answer. */
const alone = list => !list.failures && !list.several_events && !list.time_questions.length;
/** The name of that network: that nothing failed, or the planned work that still takes part of it down. */
const calmTitle = ({ healthy }, name) => healthy?.standing ? failureName({ causes: [], standing: healthy.standing }) : name;

export function mount(host, app) {
  /** The run beside this one stays chosen while a failure is open. */
  const withVersus = () => ({ versus: app.state.versus, versus_revision: app.state.versus_revision });
  const earlier = element("span", { class: "earlier" }), versus = element("span", { class: "earlier" });
  let asked = null, typing = null, shownBy = null, compared = null, last = null, following = null, picker = null;
  const places = placesOf(host);

  /** The runs of the project, when the address names no record. */
  function runs(rows, waits = null) {
    return rows.length ? element("table", { class: "rows" },
      element("thead", {}, element("tr", {}, element("th", {}, text.run), element("th", {}, text.status))),
      element("tbody", {}, ...rows.map(row => element("tr", {}, element("td", {}, row.record ? element("a", { href: app.href("results", { record: row.record, revision: row.content_sha256 }) }, row.name) : row.name,
        ...row.time_record ? [" ", element("a", { class: "quiet", href: app.href("run", { record: row.time_record, revision: row.content_sha256 }) }, text.course)] : []), element("td", {}, waits && row.status === text.reading ? waits(row.status) : row.status)))))
      : element("p", { class: "empty" }, text.none);
  }

  /** The saved results of the folder, when neither a record nor a model is open. */
  function saved({ files, truncated }, visit) {
    const at = savedAt(files);
    const table = files.length ? element("table", { class: "rows" },
      element("thead", {}, element("tr", {}, ...[text.model, text.saved, text.status].map(name => element("th", {}, name)))),
      element("tbody", {}, ...files.map((one, i) => element("tr", {}, element("td", {}, tip(element("a", { href: app.href("results", { record: one.name }) }, one.model ?? one.name), one.name)),
        element("td", {}, at[i]), element("td", {}, outcome(one)))), ...truncated ? [element("tr", {}, element("td", { colspan: 3 }, newest(files.length)))] : []))
      : element("p", { class: "empty" }, text.none);
    nameSavedFiles(visit, files, differences => {
      files.forEach((one, i) => { table.tBodies[0].rows[i].cells[1].textContent = withDifference(at[i], one, differences); });
    });
    return table;
  }

  const runName = one => one.draw ? text.runs.drawn(one.case, one.draw.number === null ? text.runs.mean : text.runs.draw(one.draw.number)) : text.runs.name(one.case);
  const kindOf = list => list.several_events ? "run" : text.kinds[list.kind] ? list.kind : "other";
  const isShown = (list, chosen) => chosen && list.question === chosen.question && list.study === chosen.study;
  const atName = witness => witness.tied ? text.tied(caseName(witness), witness.tied) : caseName(witness);
  const atCase = (value, witness, lines = [], reading = null) => {
    const [explanation, { lines: causes = [], scroll }] = lackingTip(reading);
    return note(value, [witness ? atName(witness) : null, explanation].filter(Boolean).join(" "), { lines: [...lines, ...causes], scroll });
  };
  /** A measured value in a unit that is easy to read, the same as that of the one `beside` it. The tooltip has it in the unit of the model. */
  const readable = (reading, { largest = false, beside = null, explain = false } = {}) => {
    const { value: quantity, bound } = reading, [value] = readableReadingFormatter([quantity, beside?.value])([reading]);
    const display = bound === "at_least" ? text.atLeast(value) : bound === "at_most" ? text.upTo(value) : largest ? greatest(value, quantity.approx) : value;
    const precise = time(quantity.approx, quantity.unit);
    return reading.at_case || explain && reading.gaps.length
      ? atCase(display, reading.at_case, [[text.readingValue, precise]], explain ? reading : null)
      : element("span", { title: precise }, display);
  };
  const settled = (time, unit, beside, explain = false) => {
    const [own, other] = [time, beside].map(one => numberOf(one) === null ? null : { ...one, value: { ...one.value, unit } });
    return own ? readable(own, { largest: !time.same, beside: other, explain })
      : explain ? readingNote(time, lacking(time)) : lacking(time);
  };
  /** The largest loss of several failures. */
  const lossText = reading => readingText(reading, { largest: true });
  /** What stands below a reading that rests on a part of the failures: how many say nothing, and why. */
  function unknown(reading, none = text.noLossIn) {
    const left = leftOut(reading);
    if (numberOf(reading) !== null || !left.length) return left;
    return reading.known ? [`${none(reading.known, reading.total)}, ${left.join(", ")}`] : lacking(reading) === "–" ? left : [];
  }

  function finishReading({ finish_by, in_time, in_time_bounds: [low, high], runs, most_late, slack, text: explanation }) {
    const total = Object.values(runs).reduce((sum, count) => sum + count, 0);
    const share = in_time ? percent(in_time) : low.approx === 0 && high.approx < 1 ? text.upTo(percent(high, "at_most"))
      : high.approx === 1 && low.approx > 0 ? text.atLeast(percent(low, "at_least")) : `${percent(low, "at_least")}–${percent(high, "at_most")}`;
    const counts = Object.entries(runs).filter(([status, count]) => status !== "in_time" && count > 0)
      .map(([status, count]) => `${text.runs.finish[status]} ${count}/${total}`);
    const late = most_late?.approx > 0 ? text.runs.late(readableQuantities([most_late])[0], total > 1) : "";
    const early = slack?.approx > 0 ? text.runs.early(readableQuantities([slack])[0]) : "";
    const detail = [share, ...counts, late, early].filter(Boolean).join(" · ");
    return element("p", {}, element("strong", {}, `${text.runs.inTime} ${readableQuantities([finish_by])[0]}`), " · ", note(detail, explanation));
  }

  function timeRuns(view, course, record, cases = false) {
    const data = view.course_runs;
    const volumes = data.rows.map(row => ({ ...row.reading, value: row.lost }));
    const amounts = readableReadingFormatter(volumes.map(one => one.value))(volumes);
    const shares = cases ? data.rows.flatMap(row => readingTexts([row.readings.during, row.readings.after])) : [];
    const opens = row => app.href("run", { record, question: course.question, study: course.study, run: row.run });
    const share = (one, label) => element("td", { class: "number" }, one ? readingNote(one, label) : notRecorded);
    const volume = (row, amount) => {
      const reading = row.reading, stopped = reading.gap?.kind === "stopped" ? reading.gap : null;
      const shown = numberOf(reading) === null ? lacking(reading)
        : reading.bound === "at_least" ? text.atLeast(amount) : reading.bound === "at_most" ? text.upTo(amount) : amount;
      return element("td", { class: "number", title: row.lost && exactText(row.lost) },
        readingNote(reading, shown),
        stopped ? element("small", {}, text.runs.stopped(...readableQuantities([stopped.end, stopped.horizon]))) : "");
    };
    const early = leftOut(data.lost);
    const body = data.rows.map((row, i) => element("tr", {},
      element("th", { scope: "row" }, element("a", { href: opens(row) }, runName({ ...row, case: row.run }))),
      ...cases ? [share(row.readings.during, shares[2 * i]), share(row.readings.after, shares[2 * i + 1])] : [],
      volume(row, amounts[i]),
      element("td", { class: "bars" }, svg("svg", { class: "bar", viewBox: "0 0 100 16", preserveAspectRatio: "none", "aria-hidden": "true" },
        svg("rect", { class: "after", width: row.bar.approx * 100, height: 16 }),
        ...row.broken ? [svg("path", { d: "M85 0h3l-5 16h-3z M91 0h3l-5 16h-3z", fill: "var(--paper)" })] : []))));
    const curves = course.schedule && !cases ? timeCurves(data.curves, course, opens, data.rows.length) : "";
    return element("section", { class: "failures" }, element("h1", { title: course.question }, cases ? text.runs.cases : text.kinds.run(course.count)),
      !cases && data.finish ? finishReading(data.finish) : "",
      curves,
      cases ? element("p", {}, element("a", { href: app.href("results", { ...app.state, overview: null }) }, text.kinds.run(course.count))) : "",
      early.length ? element("p", { class: "note" }, note(early.join(" · "), text.runs.partlyHelp, lackingTip(data.lost)[1])) : "",
      element("table", { class: "rows losses", "aria-label": text.kinds.run(course.count) },
        element("thead", {}, element("tr", {}, element("th", { scope: "col" }, text.run),
          ...cases ? ["loss_before", "loss_after"].map(key => element("th", { scope: "col", class: "number" }, metricName(key))) : [],
          element("th", { scope: "col", class: "number" }, text.runs.volume), element("th", { scope: "col", class: "bars" }))),
        element("tbody", {}, ...body)),
      data.remaining ? element("a", { href: app.href("results", { ...app.state, all: 1 }) }, text.all) : "");
  }

  function timeCurves(curves, course, opens, limit) {
    const peak = Math.max(...Object.values(curves).map(curve => curve.points[0]?.share.approx ?? 0));
    const lines = Object.entries(curves).map(([phase, curve]) => {
      const { points } = curve;
      const label = metricName(phase === "during" ? "loss_before" : "loss_after");
      if (!points.length) return element("section", {}, element("h2", {}, label), element("p", { class: "note" }, readingNote(curve, lacking(curve))));
      const pointsText = points.map((point, index) => {
        const x = points.length === 1 ? 50 : index * 100 / (points.length - 1);
        const y = peak > 0 ? 98 - 96 * point.share.approx / peak : 98;
        return `${x},${y}`;
      });
      const visible = points.slice(0, limit), labels = visible.map(point => readingText(point.reading));
      return element("section", {}, element("h2", {}, label),
        element("p", {}, element("strong", {}, readingText(curve)), " · ", [text.runs.measured(points.length, course.count), ...unknown(curve, "during")].join(" · ")),
        svg("svg", { class: "run-curve", viewBox: "0 0 100 100", preserveAspectRatio: "none", role: "img", "aria-label": label },
          svg("polyline", { points: pointsText.length === 1 ? [pointsText[0].replace(/^50/, "0"), pointsText[0].replace(/^50/, "100")].join(" ") : pointsText.join(" ") })),
        element("details", {}, element("summary", {}, text.runs.readings),
          element("ol", {}, ...visible.map((point, i) => element("li", {}, element("a", { href: opens(point) },
            text.runs.name(point.run)), " ", element("span", { title: exactText(point.share) }, labels[i]))))));
    });
    const cases = app.href("results", { record: app.state.record, question: course.question, study: course.study, overview: 1 });
    return element("div", { class: "run-comparison" }, ...lines, element("p", {}, element("a", { href: cases }, text.runs.cases)));
  }

  /** The address of the case or run that an answer names, if something opens it. A run that joins the list of a placement opens by its own question. */
  const placeOf = (question, lists) => ({ study, case: position, run }) => {
    if (position === null && run === null) return null;
    const at = { record: app.state.record, question, study: study || null };
    if (run === null) return app.href("case", { ...at, case: position, ...withVersus() });
    return lists.some(one => one.question === question && one.study === study && one.several_events) ? app.href("run", { ...at, run }) : app.href("case", { ...at, run, ...withVersus() });
  };
  /** Why a question has no answer, or its answer in words. Below each study of a question with failures is the link to their list. */
  function answer(question, lists, chosen) {
    if (question.status !== "answered") return [element("strong", {}, text.states[question.status] ?? question.status), ...question.messages.map(one => element("p", { class: "problem" }, one))];
    const own = lists.filter(one => one.question === question.name || one.time_questions.includes(question.name));
    const words = lines => lines.map(one => element("p", {}, answerFacts(one, placeOf(question.name, lists))));
    const scales = own.length ? [] : largest(question);
    return [...words(question.text), ...scales, ...own.flatMap(list => {
      const { after, during, convergence } = list.summary, joined = list.time_questions.includes(question.name), shown = isShown(list, chosen);
      const lost = (reading, said) => numberOf(reading) === null ? "" : atCase(said(lossText(reading)), reading.at_case), over = joined && during.gaps.length + during.known > 0;
      const said = (list.several_events ? [lost(list.summary.peak, text.runs.lost)] : joined && list.question !== question.name ? [lost(during, text.moving), over && convergence ? settled(convergence, list.units.time) : ""]
        : joined ? [lost(after, text.loss), over ? lost(during, text.during) : ""] : []).filter(Boolean).flatMap((one, i) => [i ? ", " : " ", one]);
      // The words are of the question that the list belongs to, and not of one that only joins it.
      const { label = null, text: lines = [] } = list.question === question.name ? question.studies[list.study] ?? {} : {};
      const head = [label ? element("h3", {}, answerLine(label)) : "", ...words(lines)];
      if (alone(list)) return [...head, element("p", {}, element("a", { href: app.href("case", { record: app.state.record, question: list.question, study: list.study || null, case: 0, ...withVersus() }) }, calmTitle(list, text.healthy)))];
      return [...head, element("p", {}, element("a", { href: app.href("results", { record: app.state.record, question: list.question, study: list.study || null, ...withVersus() }), "aria-current": shown ? "true" : null },
        // The figures of the list that is shown stand below.
        text.kinds[kindOf(list)](list.failures)), ...shown ? [] : said)];
    })];
  }

  /** Runs with a history of events. The page of a run shows them. */
  function histories(list, chosen) {
    // The network can also lose the most after the last change.
    const highest = one => numberOf(one.readings.peak) ?? 0, bars = list.rows.some(one => numberOf(one.readings.peak) !== null);
    const at = one => app.href("run", { record: app.state.record, question: list.question, study: list.study || null, run: one.case });
    const marks = ticks(Math.max(0.001, ...list.rows.map(highest)), 5), end = marks.at(-1);
    const labels = list.rows.map(one => readingText(one.readings.peak));
    return [element("table", { class: "rows losses", "aria-label": text.kinds.run(chosen.failures) },
      element("thead", {}, element("tr", {}, element("th", {}, text.failed.run), element("th", { class: "number" }, text.runs.highest), bars ? element("th", { class: "bars" }) : "")),
      element("tbody", {}, ...list.rows.map((one, i) => element("tr", {}, element("th", { scope: "row" }, element("a", { href: at(one) }, runName(one))), element("td", { class: "number strong" }, readingNote(one.readings.peak, labels[i])),
        bars ? element("td", { class: "bars" }, svg("svg", { class: "bar", "aria-hidden": "true" }, svg("rect", { class: "after", width: `${highest(one) / end * 100}%`, height: 16 }))) : "")))), rest(list, text.run.toLowerCase())];
  }
  function rest(list, one) {
    const left = list.found - list.rows.length;
    const most = left && (numberOf(list.rest) === null ? unknown(list.rest, "after")[0] ?? lacking(list.rest) : numberOf(list.rest) ? lossText(list.rest) : text.noLoss);
    return left ? element("p", { class: "note rest" }, text.rest(left, one), atCase(most[0].toLowerCase() + most.slice(1), list.rest.at_case, [], list.rest),
      " ", element("a", { href: app.href("results", { ...app.state, all: 1 }) }, text.all)) : "";
  }

  /** What has no answer, and the limits that an answer breaks. Nobody has to open anything to see them. */
  function problems(view) {
    // The notice about the run tells its own reasons.
    const told = new Set((view.notice?.issues ?? []).map(one => one.message));
    const unanswered = view.questions.filter(one => one.status !== "answered" && !(one.messages.length && one.messages.every(said => told.has(said))));
    const strip = (title, lines, attributes = {}) => lines.length ? element("section", { class: "problems" }, element("strong", {}, title), ...lines.map(line => element("p", attributes, ...[line].flat()))) : "";
    return [
      strip(text.unanswered, unanswered.flatMap(one => one.messages.length ? one.messages.map(said => `${one.name}: ${said}`) : [`${one.name}: ${text.states[one.status] ?? one.status}`]), { class: "problem" }),
      strip(text.broken, view.questions.flatMap(one => one.broken.map(line => [`${one.name}: `, answerFacts(line)]))),
    ];
  }

  /** The tabs of a record in the order that NetLab gives: the lists of failures, and the answered questions without a list. */
  function tabsOf(view) {
    // The name of a list without failures has its planned work already.
    const apart = ({ apart: said, healthy, ...list }) => said.filter(({ value }) => !(alone(list) && value === healthy?.standing)).map(({ label, value }) => ` · ${[label, value].filter(Boolean).join(" ")}`).join("");
    const lists = view.lists.map(list => ({
      id: JSON.stringify([list.question, list.study]), list, name: [...new Set([list.question, ...list.time_questions])].join(", "),
      // Runs have no kind of failure in common, so the question names them.
      label: list.several_events ? text.tabs.run(list.question, list.failures) : (alone(list) ? calmTitle(list, text.tabs.none) : text.tabs[kindOf(list)](list.failures)) + apart(list), state: { question: list.question, study: list.study || null },
    }));
    const others = view.tabs.filter(one => one.study === null).map(one => view.questions.find(({ name }) => name === one.question));
    const tabs = [...lists, ...others.map(question => ({
      id: JSON.stringify([question.name]), question, name: question.name, state: { answer: question.name },
      label: (text.tabs[question.type] ?? question.name) + (others.filter(one => one.type === question.type).length > 1 ? ` · ${question.name}` : ""),
    }))];
    return view.tabs.map(one => tabs.find(({ list, name }) => one.study === null ? !list && name === one.question : list && isShown(list, one)));
  }

  /** The question that is simulated now, if it is one of this record's model. */
  const simulated = view => app.simulating && app.simulating.model === view.source?.name ? app.simulating.question : null;

  function head(tabs, shown, tables, compares) {
    const kinds = tabs.length > 1 ? segmented(text.failures, tabs, shown.id, id => app.move({ question: null, study: null, answer: null, find: null, all: null, list: null, overview: null, ...tabs.find(one => one.id === id).state })) : "";
    if (kinds) [...kinds.children].forEach((node, i) => tip(node, "", { lines: [[text.question, tabs[i].name]] }));
    return element("div", { class: "head" }, kinds, element("div", { class: "beside" }, earlier, compares ? versus : "", tables));
  }

  /** A largest scale leads to the network without failures at it. */
  function largest(question) {
    return question.scales.map(({ study, name, standing, factor, fit }) => element("p", {}, element("a", {
      href: app.href("case", { record: app.state.record, question: question.name, study: study || null, above: app.href("results", app.state) }),
    }, text.scale(fit === "at_least" ? `${quantityReadingText({ value: factor, bound: fit }, { digits: 12 })}×` : quantityText(factor, "ratio"), fit, failureName({ causes: [], standing }))), name ? ` ${name}` : ""));
  }

  function questions(view) {
    return element("table", { class: "rows questions", "aria-label": text.questions },
      element("thead", {}, element("tr", {}, element("th", {}, text.question), element("th", {}, text.answer))),
      element("tbody", {}, ...view.questions.map(one => element("tr", {}, element("th", { scope: "row" }, one.name), element("td", {}, ...answer(one, view.lists, view.list))))));
  }

  /** Follows every failure of the question over time. The question can have more lists than the one that is shown. */
  function simulateAll(view, list) {
    const count = list.ask_runs;
    // A return to the same record keeps this drawing until the new answer comes, so a press belongs to the visit of its moment.
    const start = () => {
      const at = app.state, visit = shownBy;
      return simulate(app, { ask: list.ask, source: view.source, still: () => app.state === at && !visit.signal.aborted, started: redraw }, text.simulate(count), visit)
        .catch(error => { if (error.name !== "AbortError") app.say(error.message); });
    };
    // A list has one row for its failures that leave the same network, and each of these has a run of its own.
    const merged = view.lists.filter(one => one.question === list.question).reduce((sum, one) => sum + one.runs.total - one.failures, 0);
    return [button(text.overTime, start, { disabled: simulated(view) === list.question ? "" : null }), merged > 0 ? note(text.merged(count, count - merged), text.mergedHelp) : text.count(count)];
  }

  /** What the second record has for the list that is shown. */
  const besideOf = (list, other) => other?.reply?.lists.find(one => isShown(one, list)) ?? null;
  /** Why the answers of a list have no comparison: which run has no answer, or how the two differ. */
  function whyApart(found, name) {
    if (!found?.reason) return null;
    const [one, two] = found.unanswered;
    if (!one) {
      const { before = 0, after = 0 } = found.stopped ?? {}, whose = [...before ? [text.thisRun] : [], ...after ? [name] : []];
      return text.noComparison(whose.length ? text.reasonIn(found.reason, whose.join(text.and)) : found.reason);
    }
    if (two) return text.noComparison(text.neither);
    return text.noComparison(`${one.run === "after" ? name : text.thisRun} ${text.lacks[one.lacks]}${one.reason ? `: ${one.reason.replace(/\.$/, "")}` : ""}`);
  }

  /** What the page says of the record that stands beside this one: what keeps the two apart, and how they differ. */
  function comparison(list, other) {
    const found = besideOf(list, other), said = [];
    if (other?.waiting) said.push(text.comparing);
    if (other?.problem) said.push(other.problem);
    if (found?.reason) said.push(note(text.notCompared, whyApart(found, other.name)));
    else if (found) {
      const apart = [...Object.values(found.metrics), ...found.rows.flatMap(({ after, fullest }) => [after, fullest])].filter(one => one?.before && one.after && one.reason).map(one => one.reason);
      if (apart.length) said.push(note(text.notCompared, text.noComparison([...new Set(apart)].join(", "))));
    }
    if (found?.rounding) {
      const { quantum: [first, second], moved } = found.rounding;
      const quanta = text.rounded(exactText(first, false), exactText(second));
      const shown = moved ? `${quanta} · ${text.moved(quantityText(moved, "number", true))}` : quanta;
      said.push(note(shown, roundingText(found.rounding)));
    }
    if (found?.added) said.push(text.added(found.added, caseWord(list.kind), other.name));
    const { changes = [], warnings: told = [] } = other?.reply ?? {}, value = one => one === null ? text.unset : typeof one === "string" ? one : JSON.stringify(one);
    const { warnings: about = [] } = found ?? {};
    if (!said.length && !changes.length && !told.length && !about.length) return "";
    return element("div", { class: "versus" }, said.length ? element("span", { class: "note", role: "status" }, ...said.flatMap((item, index) => index ? [" · ", item] : [item])) : "",
      changes.length ? more("changes", text.changes(changes.length), element("ul", {}, ...changes.map(one =>
        element("li", {}, text.changed(one.path.join("."), value(one.before), value(one.after)))))) : "",
      warnings([...told, ...about], "compared", other?.reply?.warning_states));
  }

  /** A measured quantity as a reading, or null. */
  const measured = value => value ? { value, bound: "exact" } : null;
  const stretchText = ({ approx }) => approx > 1 ? greatest(text.times(approx), approx) : text.times(approx);

  function figures(list, units, view, other) {
    const second = besideOf(list, other), pairs = second?.metrics ?? {}, told = second?.theirs ?? {};
    const { runs, summary } = list, { convergence, excused, fullest, stretch, utilization } = summary, one = caseWord(list.kind), part = runs.timed > 0 && runs.timed < runs.total;
    const simulatedOnly = found => part ? { ...found, gaps: found.gaps.filter(({ kind }) => kind !== "not_run") } : found;
    // Without a failure, the list answers for the network as it is.
    const failed = list.failures || !list.healthy, after = failed ? summary.after : list.healthy.readings.after, during = simulatedOnly(summary.during), simulated = simulatedOnly(summary.simulated);
    // Rows with different times can have different losses without their failure, and each row says its own.
    const calm = summary.after.base?.approx > 0 && list.failures ? measured(summary.after.base) : null;
    /** What the second record says itself of each figure, or else its side of the comparison, which has only what both of them know. */
    const beside = Object.fromEntries(Object.values(figuresOf).map(name => [name, told[name] ?? measured(pairs[name]?.after)]));
    const own = { after, during, simulated, healthy: calm, fullest: utilization };
    const spared = excused > 0 ? { value: pairs.excused?.before ?? { approx: excused, unit: units.rate }, bound: summary.excused_bound ?? "exact" } : null;
    const excusedMetric = metricText(list.type === "loss_over_time" ? "excused_after" : "largest_excused");
    const theirText = { convergence: found => numberOf(found) === null ? lacking(found) : settled({ ...found, at_case: null }, units.time, convergence), excused: found => readable(found, { largest: true, beside: spared }), stretch: found => stretchText(found.value), healthy: found => readingText(found) };
    /** What the second record says of itself. Its reasons stand at its number, because this record can have others. */
    function theirs(name) {
      const found = beside[name], more = told[name] ? unknown(found, { convergence: text.restIn, fullest: text.idleIn }[name]) : [];
      return element("span", {}, found ? (theirText[name] ?? lossText)(found) : "–", ...more.length ? [` · ${more.join(" · ")}`] : []);
    }
    const metric = (id, value, options) => {
      const name = figuresOf[id], node = plainMetric(id, value, options), reason = pairs[name]?.reason;
      if (told[name] || pairs[name]) {
        const witness = told[name]?.at_case, why = whyApart(second, other.name) ?? (reason ? text.noComparison(reason) : "");
        const lines = exactShares([text.ownRun, own[name]], [other.name, beside[name]], !second.reason && !reason);
        if (witness) lines.push([text.witness, atName(witness)]);
        const [explanation, { lines: causes = [], scroll }] = lackingTip(beside[name]);
        node.append(element("small", { class: "vs" }, `${other.name}: `, tip(theirs(name), [why, explanation].filter(Boolean).join(" "), { lines: [...lines, ...causes], scroll })));
      }
      return node;
    };
    const loss = (id, found, counts) => {
      const count = counts && numberOf(found) !== null ? [found.base?.approx !== 0 ? text.change(found.higher, found.lower, found.total, one) : text.lossIn(found.losing, found.total, one)] : [];
      // A failure that leaves nothing to deliver is a row without a loss, and the count above does not have it.
      const idle = count.length ? found.gaps.reduce((sum, gap) => sum + (gap.kind === "no_traffic" ? gap.count : 0), 0) : 0;
      if (idle) count.push(text.idleIn(idle, found.total + idle));
      const lines = id === "loss_after" ? exactEnd(found, simulated) : [];
      const below = [...count, ...unknown(found)].join(" · ");
      return metric(id, atCase(lossText(found), found.at_case, lines, found), { below: below || null });
    };
    const [run, count] = list.ask ? simulateAll(view, list) : [];
    const before = () => run && !part ? metric("loss_before", run, { below: count }) : list.kind === "demand" && !convergence ? "" : loss("loss_before", during, !part);
    const untimed = convergence && unknown(simulatedOnly(convergence), text.restIn).join(" · ");
    const timed = [before(), simulated.differs && apart(simulated, summary.after) ? loss("loss_simulated", simulated, !part) : "",
      ...convergence ? [metric("convergence", settled(convergence, units.time, beside.convergence, true),
        { below: untimed || null })] : []];
    return element("div", { class: "figures" },
      loss("loss_after", after, failed),
      // What some of the runs say is told once for all that they measured, with an offer of the others.
      ...part ? [element("div", { class: "part", role: "group", "aria-label": text.part(runs.timed, runs.total) }, element("div", { class: "figures" }, ...timed), element("small", {}, text.part(runs.timed, runs.total), ...run ? [" ", run] : []))] : timed,
      ...calm ? [metric(calmMetric(list), readingText(calm))] : [],
      // The greatest share of a link in use over the failures, with the link of the first row. What an answer leaves out is no zero.
      ...utilization?.gaps.length || fullest ? [metric("utilization", atCase(lossText(utilization), utilization.at_case, [], utilization), { below: fullest?.share > 0 ? named(text.between(fullest.from, fullest.to), fullest) : null })] : [],
      ...stretch ? [metric("case_stretch", atCase(stretchText(pairs.stretch?.before ?? { approx: stretch.most }), stretch.most > 1 ? stretch : null), { share: stretch.share, below: stretch.most > 1 ? element("a", { href: opens(list, stretch) }, caseName(stretch)) : null })] : [],
      ...spared ? [metric("excused",
        readable({ ...spared, at_case: summary.excused_case }, { largest: true, beside: beside.excused }),
        { label: excusedMetric.name, description: `${excusedMetric.shows} ${excusedMetric.computed}`,
          below: summary.excused_case ? element("a", { href: opens(list, summary.excused_case) }, caseName(summary.excused_case)) : null })] : [], ...excusedVolume(list));
  }

  /** A link by its two nodes, and by its own name too where several links join them. */
  const named = (ends, { label }) => label ? `${ends} · ${label}` : ends;

  function excusedVolume(list) {
    const reading = list?.summary?.excused_volume;
    if (!reading) return [];
    const witness = reading.at_case;
    const href = placeOf(list.question, [list])({ study: list.study, run: witness.case });
    const below = element("a", { href }, `${runName(witness)} · ${caseName(witness)}`);
    return [plainMetric("largest_excused_volume", readable(reading), { below })];
  }
  /** The fullest link of a failure. Others as full are counted by direction, so the arrow gives the direction of this one. */
  const fullestLink = link => !link.share ? "–" : link.ties ? text.tied(named(text.flow(link.from, link.to), link), link.ties) : named(text.between(link.from, link.to), link);

  const opens = (list, row) => app.href("case", { record: app.state.record, question: list.question, study: list.study || null, ...list.time_only ? { run: row.case } : { case: row.case }, ...withVersus() });

  /** What a loss is compared with, by what the run without failures still has. */
  const calmMetric = list => ({ outages: "loss_outages", works: "loss_works", outages_works: "loss_outages_works" })[list.healthy?.held] ?? (drawn(list.kind) ? "loss_mean_demand" : "loss_healthy");
  const calmName = list => text.key[list.healthy?.held] ?? (drawn(list.kind) ? text.key.mean : text.key.healthy);

  /** The bar of a row: grey is lost without failures, red is added by the failure, dark red by rerouting. */
  function bar(row, base, end) {
    const after = row.after?.share ?? 0, during = row.during?.share ?? null, common = Math.min(base, after);
    const red = during !== null && after > Math.max(during, base) ? Math.max(during, common) : after;
    const at = value => `${value / end * 100}%`, part = (from, to, name) => to > from ? [svg("rect", { class: name, x: at(from), width: at(to - from), height: 16 })] : [];
    return svg("svg", { class: "bar", "aria-hidden": "true" }, ...part(0, common, "common"), ...part(common, red, "after"), ...part(red, after, "more"),
      ...during > after ? [svg("line", { class: "stem", x1: at(after), x2: at(during), y1: 8, y2: 8 })] : [], ...during > 0 ? [svg("circle", { class: "dot", cx: at(during), cy: 8, r: 4 })] : []);
  }

  const span = (loss, unit) => loss?.interval ? text.span(time(loss.interval.start, unit), time(loss.interval.end, unit)) : null;
  /** The cell of a loss, and below it the loss at the `end` of the run where that is another. The time at which a loss of a simulation held is in its tooltip, and a placement has no time. */
  /** A value of the placement. It says which traffic it has, unless the simulation of the failure ends with the same. */
  const ofPlacement = (row, value, lines = [], reading = null) => {
    if (row.failure) return tip(element("span", {}, text.placementFailed), row.failure);
    const [explanation, { lines: causes = [], scroll }] = lackingTip(reading);
    const described = row.traffic_changes === false ? explanation : [placedTraffic(row.traffic_changes), explanation].filter(Boolean).join(" ");
    return note(value, described, { lines: [...lines, ...causes], scroll });
  };
  const cell = (row, name, unit, { strong = false, sets = null, end = null, calm = null } = {}) => {
    const reading = row.readings[name], part = sets && sets.timed > 0 && sets.timed < sets.total;
    // Some sets of causes of this case have no run, and one of them may lose more.
    const value = part && numberOf(reading) === null && reading.gap.kind === "not_run" ? "–" : readingText(reading);
    return element("td", { class: `number ${strong ? "strong" : ""}${numberOf(reading) === null ? " why" : ""}`, title: numberOf(reading) === null ? null : span(row[name], unit) }, name === "after" ? ofPlacement(row, value, exactEnd(reading, row.readings.simulated), reading) : readingNote(reading, value),
      part ? element("small", {}, text.part(sets.timed, sets.total)) : "",
      calm && numberOf(reading) !== null ? element("small", {}, calm) : "",
      end && apart(row.readings.simulated, reading) ? element("small", { title: span(end, unit) }, text.atEnd(readingText(row.readings.simulated))) : "");
  };

  function table(list, view, other) {
    const second = besideOf(list, other);
    const { rows } = list, base = Math.max(0, ...rows.map(row => row.base.approx)), apiece = view.summary.after.base === null && base > 0, timed = rows.some(row => row.during), traffic = rows.some(row => row.draw?.traffic);
    const full = !second?.show_losses && (rows.some(row => row.fullest) || Boolean(second?.theirs?.fullest?.value));
    const matched = second && new Map(second.rows.map(row => [row.case, row[full ? "fullest" : "after"]])), whyNot = whyApart(second, other?.name);
    const said = second && new Map(second.rows.map(row => [row.case, full ? row.their_fullest : row.their_after]));
    const beside = new Map(rows.map(row => [row, said?.get(row.case) ?? measured(matched?.get(row.case)?.after)]));
    /** What the second record says itself of a failure and what makes the readings incomparable. */
    function theirs(row) {
      if (!second) return [];
      const own = said.get(row.case), pair = matched.get(row.case), alike = own && !(pair?.before && pair.after);
      const reading = beside.get(row), [explanation, { lines: causes = [], scroll }] = lackingTip(reading);
      const why = whyNot ?? (pair?.reason && !alike ? text.noComparison(pair.reason) : "");
      const lines = exactShares([text.ownRun, row.readings[full ? "utilization" : "after"]], [other.name, reading], !whyNot && !pair?.reason);
      return [element("td", { class: `number other${own && numberOf(own) === null ? " why" : ""}` },
        own || pair ? note(reading ? readingText(reading) : "–", [why, explanation].filter(Boolean).join(" "), { lines: [...lines, ...causes], scroll }) : "–")];
    }
    const theirName = second ? [element("th", { class: "number other" }, tip(element("span", {}, other.name), other.about))] : [];
    const most = Math.max(base, ...rows.flatMap(row => [row.after?.share ?? 0, row.during?.share ?? 0])), marks = ticks(Math.max(most, 0.001), 5).filter(one => one <= 1), end = Math.max(marks.at(-1), most);
    // The bars show this record. Where only the other one lost traffic, the two columns are enough.
    const bars = full || (!second || most > 0) && rows.some(row => [row.readings.after, row.readings.during].some(one => numberOf(one) !== null));
    const line = row => {
      const link = element("a", { href: opens(list, row) }, caseName(row));
      const node = element("tr", { class: "opens" }, element("th", { scope: "row" }, link), ...traffic ? [element("td", { class: "number" }, row.draw?.traffic ? quantityText(row.draw.traffic, "ratio") : "")] : [],
        ...full ? [element("td", {}, row.fullest ? fullestLink(row.fullest) : ""), element("td", { class: row.failure && !row.fullest ? "number why" : "number strong" }, row.fullest || row.failure ? ofPlacement(row, row.readings.utilization ? readingText(row.readings.utilization) : undefined) : "–"), ...theirs(row),
          element("td", { class: "bars" }, svg("svg", { class: "bar room", "aria-hidden": "true" }, svg("rect", { class: row.fullest?.over_limit ? "full over" : "full", width: `${Math.min(1, row.fullest?.share ?? 0) * 100}%`, height: 16 })))]
          : [...timed ? [cell(row, "during", view.units.time, { sets: row.timed_sets })] : [], cell(row, "after", view.units.time, { strong: row.after?.share > row.base.approx, end: row.simulated, calm: apiece ? `${percent(row.base)} ${calmName(view)}` : null }), ...theirs(row), ...bars ? [element("td", { class: "bars" }, bar(row, row.base.approx, end))] : []]);
      return opensRow(node);
    };
    const scale = svg("svg", { class: "scale", "aria-hidden": "true" }, ...marks.map((one, i) => svg("text", { x: `${one / end * 100}%`, y: 12, "text-anchor": i ? i === marks.length - 1 ? "end" : "middle" : "start" }, axisPercent(one))));
    const heads = full ? [element("th", {}, text.fullest), element("th", { class: "number" }, metricName("utilization")), ...theirName, element("th", { class: "bars" })]
      : [...timed ? [element("th", { class: "number" }, metricName("loss_before"))] : [], element("th", { class: "number" }, metricName("loss_after")), ...theirName, ...bars ? [element("th", { class: "bars" }, scale)] : []];
    const key = (name, label) => element("span", {}, element("i", { class: name }), label), more = rows.some(row => row.during && row.after?.share > Math.max(row.during.share, row.base.approx));
    const keys = [...base > 0 ? [key("common", calmName(view))] : [], ...rows.some(row => row.after?.share > row.base.approx) ? [key("after", base > 0 ? text.key.added : text.key.after)] : [],
      ...more ? [key("more", text.key.more)] : [], ...timed ? [key("dot", text.key.during)] : []];
    return [
      element("div", { class: "scroll" }, element("table", { class: `rows losses${second ? " two" : ""}`, "aria-label": text.kinds[kindOf(view)](view.failures) }, element("thead", {}, element("tr", {}, element("th", {}, text.failed[kindOf(view)]), ...traffic ? [element("th", { class: "number" }, text.draw.traffic)] : [], ...heads)), element("tbody", {}, ...rows.map(line)))),
      rest(list, caseWord(view.kind)),
      full && rows.some(row => row.fullest?.over_limit) ? element("p", { class: "key" }, key("over", text.key.over(percent(view.summary.utilization_limit)))) : !full && (keys.length > 1 || base > 0) ? element("p", { class: "key" }, ...keys) : "",
    ];
  }

  function search(list, view) {
    if (view.failures <= first && !app.state.find) return "";
    const one = caseWord(view.kind);
    const box = input({ type: "search", value: app.state.find ?? "", placeholder: text.find(one), "aria-label": text.find(one) });
    box.addEventListener("input", () => {
      clearTimeout(typing);
      typing = setTimeout(() => app.move({ find: box.value.trim() || null }, { replace: true }), 250);
    });
    return element("div", { class: "find" }, box, app.state.find ? element("span", { class: "note", role: "status" }, list.found ? text.found(list.found, one) : text.nothing) : "");
  }

  const more = (name, title, body) => element("details", { class: name }, element("summary", {}, title), body);
  const warnings = (list, name = "warnings", states = {}) => list.length ? more(name, text.warnings(list.length),
    element("ul", {}, ...list.map(one => {
      const state = Object.hasOwn(states, one) ? states[one] : null;
      return element("li", {}, state ? note(state, one) : one);
    }))) : "";

  /** Draws the page. The lists beside the tabs and the numbers move from the old page to the new one, also with the focus. */
  function draw(...shown) {
    // What was open in a comparison leaves with it.
    places.clear();
    places.read();
    keepFocus(host, () => drawPage(...shown));
    places.scroll();
  }
  function drawPage(view, tables, other) {
    const { list } = view, now = simulated(view), tabs = tabsOf(view).map(one => now !== null && (one.question?.name === now || one.list?.question === now || one.list?.time_questions.includes(now)) ? { ...one, label: `${one.label} · ${text.simulating}` } : one), asked = tabs.find(one => one.question && one.question.name === app.state.answer);
    const shown = asked ?? tabs.find(one => one.list && isShown(one.list, list)) ?? tabs[0], chosen = shown?.list;
    // The rows of a question that only a run over time answers are its runs.
    if (list) list.time_only = view.questions.find(one => one.name === list.question).type === "loss_over_time";
    const told = problems(view);
    const course = chosen && isShown(chosen, list) ? view.course : null;
    const single = course && !app.state.find, compares = Boolean(chosen) && !single && !chosen.several_events;
    const body = () => !shown ? [] : !chosen ? [...shown.question.text.map(one => element("p", {}, answerFacts(one, placeOf(shown.question.name, view.lists)))), ...largest(shown.question)]
      : single ? [timeRuns(view, course, app.state.record, course.schedule && course.count > 1 && Boolean(app.state.overview))]
      : chosen.several_events ? histories(list, chosen)
      : [comparison(chosen, other), figures(chosen, chosen.units, view, other), ...chosen.failures ? [search(list, chosen), ...table(list, chosen, other)]
        : [element("p", {}, element("a", { href: opens(list, list.healthy ?? { case: 0 }) }, text.map))]];
    const below = [warnings([...view.warnings, ...view.notice ? [] : view.issues]), view.questions.length && !view.notice?.empty ? more("answers", text.answers, questions(view)) : ""];
    // The page of one run and the list of runs have no figures that it could join.
    const volume = chosen && (single || chosen.several_events) ? excusedVolume(chosen) : [];
    const drawn = [head(tabs, shown, tables, compares), ...body(), volume.length ? element("div", { class: "figures" }, ...volume) : "", ...below];
    places.unfold(drawn);
    host.replaceChildren(recordNotice(app, view.notice), ...told, ...drawn);
    // On a narrow screen the tabs scroll, and the chosen one may stand outside.
    host.querySelector(".head [aria-pressed=true]")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  /** Draws the same view again, after what goes on with its model has changed, and once more at the end of that. */
  function redraw() {
    if (!last || last.visit !== shownBy || last.visit.signal.aborted) return;
    draw(last.view, last.tables, last.other);
    follow(last);
  }
  async function follow({ view, visit }) {
    if (following === visit || simulated(view) === null) return;
    following = visit;
    try { await visit(app.ended()); } catch { return; }  // The person has gone on.
    following = null;
    redraw();
  }

  /** The results that can stand beside this record: the others of its model, and those of the other models. */
  async function listOthers(source, record, state, visit) {
    const { files, truncated } = await visit.request("/results", { model: null });
    const others = files.filter(one => one.kind === "run" && one.name !== record), at = savedAt(others), own = one => Boolean(source.name) && one.model === source.name;
    const nameOption = (one, i) => own(one) ? `${at[i]} · ${outcome(one)}` : `${one.model ?? one.name} · ${at[i]}`;
    const options = wanted => others.flatMap((one, i) => own(one) === wanted ? [[one.name, nameOption(one, i)]] : []);
    const chosen = others.findIndex(one => one.name === state.versus);
    const groups = [[text.thisModel, options(true)], [text.otherModels, options(false)]].filter(([, found]) => found.length);
    if (groups.length) {
      const list = picker = select([["", text.noVersus], ...groups], state.versus ?? "");
      list.setAttribute("aria-label", text.versus);
      list.addEventListener("change", () => app.move({ versus: list.value || null, versus_revision: null }));
      nameSavedFiles(visit, others, differences => {
        const byName = new Map(others.map((one, i) => [one.name, withDifference(nameOption(one, i), one, differences)]));
        for (const option of list.options) if (byName.has(option.value)) option.textContent = byName.get(option.value);
      });
      keepFocus(versus, () => versus.replaceChildren(element("label", {}, element("span", {}, text.versus), list), truncated ? element("small", {}, newest(files.length)) : ""));
    } else versus.replaceChildren();
    return chosen < 0 ? null : { ...others[chosen], label: nameOther(others[chosen], source.name), about: `${others[chosen].model ?? others[chosen].name} · ${at[chosen]}` };
  }

  /** The comparison that the page has already read for this address, or null. Without a revision the address asks for a new one. */
  const comparisonKey = (state, revision) => JSON.stringify([state.record, revision, state.versus]);
  const comparedFor = (state, revision) => state.versus && compared?.key === comparisonKey(state, revision)
    && state.versus_revision === compared.file.revision ? compared : null;

  /** Reads the second record after this one is on the screen, because comparing them can take some seconds. */
  async function compare(view, tables, file, state, visit, read, known) {
    const show = (other, shown = view) => { last = { view: shown, tables, other, state, visit }; draw(shown, tables, other); };
    const beside = await visit(listOthers(view.source, state.record, state, visit).catch(error => { if (state.versus) throw error; versus.replaceChildren(); return null; }));
    if (!state.versus) return;
    if (!beside) { app.say(text.lostOther); show(null); return; }
    if (known) return;
    const about = { name: beside.label, about: beside.about };
    show({ ...about, waiting: true });
    let reply;
    try {
      reply = await visit.request("/screens/compare", { id: file.id, revision: file.revision, other: beside.id,
        ...state.versus_revision ? { other_revision: state.versus_revision } : {} });
    } catch (error) {
      if (error.name === "AbortError" || isRecordChange(error)) throw error;
      visit.refuse();
      show({ ...about, problem: error.message });
      return;
    }
    if (!state.versus_revision) visit.pin({ versus_revision: reply.other_revision });
    visit.compared = { ...beside, revision: reply.other_revision };
    const other = { ...about, reply }, reference = visit.compared;
    compared = { key: comparisonKey(state, file.revision), file: reference, other };
    show(other, view.list && besideOf(view.list, other)?.show_losses ? await visit(read(reference)) : view);
  }

  /**
   * The earlier results of the model that this record is about, in a list beside its tabs. The list says which runs have
   * the model as it is on disk now each time that the frame has read it. The numbers do not wait for that.
   */
  async function listEarlier(source, record, visit) {
    const { files, truncated } = source.name ? await visit.request("/results", { model: source.name }) : { files: [] };
    if (visit !== shownBy) return;
    if (files.length < 2 || !files.some(one => one.name === record)) { earlier.replaceChildren(); return; }
    const list = select(runLabels(files), record);
    list.setAttribute("aria-label", text.savedResults);
    list.addEventListener("change", () => {
      const { versus, versus_revision } = app.state;
      app.open("results", { record: list.value, ...versus && versus !== list.value ? { versus, versus_revision } : {} });
    });
    earlier.replaceChildren(element("label", {}, tip(element("span", {}, text.savedResults), text.earlier), list), truncated ? element("small", {}, newest(files.length)) : "");
    watchRunLabels(visit, files, names => names.forEach(([, label], at) => list.children[at].replaceChildren(label)));
  }

  async function show(state, visit) {
    const { record, question, study, find, all } = state;
    clearTimeout(typing);
    const file = visit.record, known = comparedFor(state, file?.revision);
    if (known) visit.compared = known.file;
    if (state.revision !== asked) { host.replaceChildren(); versus.replaceChildren(); last = null; }
    asked = state.revision;
    // This record stays as it is beside another one. The numbers and warnings of the comparison before go at once, and
    // the links have the present choice.
    if (last && ["versus", "versus_revision"].some(name => (last.state[name] ?? null) !== (state[name] ?? null))) {
      if (picker) picker.value = state.versus ?? "";
      shownBy = visit;
      last = { ...last, other: known?.other, state, visit };
      draw(last.view, last.tables, last.other);
    }
    // The newest results of the open model, or its study that is still computed. Results of another model are never shown
    // for it. Without an open model the page has all results of the folder, each with its model.
    const model = state.file ?? app.draft.file ?? null, job = app.job, computed = app.running && isStudy(job) && job.model === model;
    if (!record && !computed) {
      const found = await visit.request("/results", { model }), last = state.stopped ? (await visit.request("/project")).job : null;
      if (last && last.id === state.stopped) {
        host.replaceChildren(element("p", { class: "stopped", role: "status" }, jobMessage(last, null)), found.files.length ? saved(found, visit) : "");
      } else if (!model) host.replaceChildren(saved(found, visit));
      else if (found.files.length) app.move({ file: null, stopped: null, record: found.files[0].name }, { replace: true });
      else host.replaceChildren(element("p", { class: "empty" }, text.none));
      return;
    }
    if (file?.kind !== "run") {
      const part = (page, name) => element("a", { href: app.href(page, { record }) }, name);
      // A study that is still computed has no plan yet.
      const nav = [element("nav", { class: "parts" }, part("study", text.study), ...file ? [part("tables", text.tables)] : [])];
      if (!file) {
        const courses = new Map(app.files.project.rows.filter(row => row.time_record).map(row => [row.record, row.time_record]));
        const ready = job.rows.filter(row => row.record).map(({ name, status, record }) => ({
          name, status, record: record.path, content_sha256: record.content_sha256, time_record: courses.get(record.path),
        }));
        if (ready.length) host.replaceChildren(...nav, runs(ready)); else app.open("study", { file: model }, { replace: true });
        return;
      }
      // The rows of the plan, whatever else is open. They are read one after the other.
      const problem = element("p", { class: "note" });
      let waits = [];
      const waiting = status => {
        const node = element("span", {}, status);
        waits.push(node);
        return node;
      };
      await visit(whileReading(visit, async () => {
        for (let reading = true; reading;) {
          const { variants, progress } = await visit.request("/screens/variants", { plan_revision: file.revision });
          waits = [];
          keepFocus(host, () => host.replaceChildren(...nav, runs(variants.flatMap(one => one.rows.map(planned)), waiting)));
          reading = progress.running;
          if (reading) await visit(new Promise(done => { setTimeout(done, pause); }));
        }
      }, reason => {
        for (const node of waits) readingEnds(node, null);
        if (reason) {
          if (nav[0].parentNode === host) nav[0].after(problem);
          else host.replaceChildren(...nav, problem);
          readingEnds(problem, reason);
        }
      }));
      return;
    }
    shownBy = visit;
    const tables = element("a", { href: app.href("tables", { record }) }, text.tables);
    if (!host.firstChild) host.append(element("div", { class: "head" }, element("div", { class: "beside" }, tables)));
    // One run is no list: it opens itself, unless the person looks for something here or comes back to it.
    const read = reference => visit.request("/screens/record", {
      id: file.id, revision: file.revision, view: "failures", limit: all ? every : first, ...find ? { query: find } : {}, ...question ? { question, study: Number(study ?? 0) } : {},
      ...find || state.list || state.answer ? {} : { open_run: true },
      ...reference ? { compare: { id: reference.id, revision: reference.revision } } : {},
    });
    const view = await visit(read(known?.file));
    if (view.only_run) {
      app.open("run", { record, ...view.only_run, study: view.only_run.study || null }, { replace: true });
      return;
    }
    last = { view, tables, other: known?.other, state, visit };
    draw(view, tables, last.other);
    follow(last);
    // The results are on the screen already, so what stops the list does not take them away.
    await visit(listEarlier(view.source, record, visit).catch(() => earlier.replaceChildren()));
    await visit(compare(view, tables, file, state, visit, read, known));
  }
  const list = ["question", "study", "answer", "list", "overview"];
  return { show, numbers: [
    // The rest is of the record or of the one beside it. The model of that one differs in the same places for every list.
    [":scope > :not(.head, .run-status-notice, .problems, .warnings, .answers, .versus), .versus .note, .versus .compared", list],
    [".scroll tbody, .rest, .find .note", ["find"]], [".scroll tbody, .rest", ["all"]]] };
}
