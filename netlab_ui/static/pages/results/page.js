// The results of a record: its questions with their answers, and the failures of one of them, the worst first.
// Address: record, question and study (the list), find (words to look for), all (every row).
import { element, input, keepFocus } from "../../frame/controls.js";
import { svgElement as svg } from "../../dom.js";
import { quantityText } from "../../quantity.js";
import { recordNotice } from "../../frame/record.js";
import { metric, metricName } from "../../metrics/metric.js";
import { amount, percent, ticks, time } from "../../metrics/values.js";
import { holds, isStudy } from "../study/running.js";
import { text as studyText } from "../study/text.js";
import { text } from "./text.js";

const first = 30, every = 1000, few = 3, pause = 700;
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
  if (draw.number === null) return draw.with_failures ? text.draw.healthy : text.draw.mean;
  return draw.with_failures ? text.draw.both(draw.number, failureName(row)) : text.draw.name(draw.number);
}
/** The name of what failed: the elements that failed together, or each of the failures that leave the same network. */
export function failureName({ causes, cause_sets: sets, standing }) {
  const together = found => found.map(causeName).join(" + ");
  if (!sets) return together(causes) || (standing ? standing[0].toUpperCase() + standing.slice(1) : text.healthy);
  // Each of these failures alone leaves the same network, so they are one case.
  return [...sets.slice(0, few).map(found => together(found.map(i => causes[i]))), ...sets.length > few ? [text.others(sets.length - few)] : []].join(text.or);
}

/** A line of NetLab as a sentence. A name of the model at its start, such as finish_by, stays as it is. */
export const sentence = said => said.replace(/^[a-z](?=[a-z]*\b)/, first => first.toUpperCase());
/** Whether a placement has only the network without failures. Its answer in words is the whole answer. */
const alone = list => !list.failures && !list.several_events && !list.time_questions.length;

export function mount(host, app) {
  let asked = null, typing = null;

  /** The runs of the project, when the address names no record. */
  function runs(rows) {
    return rows.length ? element("table", { class: "rows" },
      element("thead", {}, element("tr", {}, element("th", {}, text.run), element("th", {}, text.status))),
      element("tbody", {}, ...rows.map(row => element("tr", {}, element("td", {}, row.record ? element("a", { href: app.href("results", { record: row.record, revision: row.content_sha256 }) }, row.name) : row.name,
        ...row.time_record ? [" ", element("a", { class: "quiet", href: app.href("run", { record: row.time_record, revision: row.content_sha256 }) }, text.course)] : []), element("td", {}, row.status)))))
      : element("p", { class: "empty" }, text.none);
  }

  const runName = one => one.draw ? text.runs.drawn(one.case, one.draw.number === null ? text.runs.mean : text.runs.draw(one.draw.number)) : text.runs.name(one.case);
  const kindOf = list => list.several_events ? "run" : text.kinds[list.kind] ? list.kind : "other";
  const isShown = (list, chosen) => chosen && list.question === chosen.question && list.study === chosen.study;
  const settled = ({ most, same, unfinished }, unit) => most === null ? text.unsettled : unfinished || same ? time(most, unit) : text.upTo(time(most, unit));

  /** Why a loss has no number: nobody simulated or recorded it, or the run ended before the routes were at rest. */
  const missing = ({ loss_recorded: recorded }) => recorded ? text.unsettled : text.notRecorded;
  const missingDuring = ({ loss_recorded: recorded }) => recorded === null ? text.notTimed : recorded ? text.unmoved : text.notRecorded;

  /** Why a question has no answer, or its answer in words. Below each study of a question with failures is the link to their list. */
  function answer(question, lists, chosen) {
    if (question.status !== "answered") return [element("strong", {}, text.states[question.status] ?? question.status), ...question.messages.map(one => element("p", { class: "note" }, one))];
    const own = lists.filter(one => one.question === question.name || one.time_questions.includes(question.name));
    const words = lines => lines.map(one => element("p", {}, sentence(one)));
    // A largest scale leads to the network without failures at it.
    const scales = own.length ? [] : question.scales.map(({ study, name, factor, fit }) => element("p", {}, element("a", {
      href: app.href("case", { record: app.state.record, question: question.name, study: study || null, above: app.href("results", app.state) }),
    }, text.scale(quantityText(factor, "ratio"), fit)), name ? ` ${name}` : ""));
    return [...words(question.text), ...scales, ...own.flatMap(list => {
      const { after, during, convergence } = list.summary, joined = list.time_questions.includes(question.name), shown = isShown(list, chosen);
      const lost = one => one.most > 0 ? text.upTo(percent(one.most)) : percent(0), said = list.several_events ? list.summary.peak_share != null && text.runs.lost(lost({ most: list.summary.peak_share })) : joined && list.question !== question.name ? during && text.moving(lost(during), settled(convergence, list.units.time))
        : joined && after && text.loss(lost(after), during ? lost(during) : null);
      // The words are of the question that the list belongs to, and not of one that only joins it.
      const { label = null, text: lines = [] } = list.question === question.name ? question.studies[list.study] ?? {} : {};
      const head = [label ? element("h3", {}, sentence(label)) : "", ...words(lines)];
      if (alone(list)) return [...head, element("p", {}, element("a", { href: app.href("case", { record: app.state.record, question: list.question, study: list.study || null, case: 0 }) }, text.healthy))];
      return [...head, element("p", {}, element("a", { href: app.href("results", { record: app.state.record, question: list.question, study: list.study || null }), "aria-current": shown ? "true" : null },
        // The figures of the list that is shown stand below.
        text.kinds[kindOf(list)](list.failures)), said && !shown ? ` ${said}` : "")];
    })];
  }

  /** Runs with a history of events. The page of a run shows them. */
  function histories(list, chosen) {
    // The network can also lose the most after the last change.
    const highest = one => one.peak_share ?? 0;
    const at = one => app.href("run", { record: app.state.record, question: list.question, study: list.study || null, run: one.case });
    const marks = ticks(Math.max(0.001, ...list.rows.map(highest)), 5), end = marks.at(-1);
    return [element("table", { class: "rows losses", "aria-label": text.kinds.run(chosen.failures) },
      element("thead", {}, element("tr", {}, element("th", {}, text.failed.run), element("th", { class: "number" }, text.runs.highest), element("th", { class: "bars" }))),
      element("tbody", {}, ...list.rows.map(one => element("tr", {}, element("th", { scope: "row" }, element("a", { href: at(one) }, runName(one))), element("td", { class: "number strong" }, one.peak_share == null ? missing(one) : percent(one.peak_share)),
        element("td", { class: "bars" }, svg("svg", { class: "bar", "aria-hidden": "true" }, svg("rect", { class: "after", width: `${highest(one) / end * 100}%`, height: 16 }))))))), rest(list, text.run.toLowerCase())];
  }
  function rest(list, one) {
    const left = list.found - list.rows.length;
    return left ? element("p", { class: "note" }, `${text.rest(left, percent(list.rest ?? 0), one)} `, element("a", { href: app.href("results", { ...app.state, all: 1 }) }, text.all)) : "";
  }

  function questions(view) {
    return element("table", { class: "rows questions", "aria-label": text.questions },
      element("thead", {}, element("tr", {}, element("th", {}, text.question), element("th", {}, text.answer))),
      element("tbody", {}, ...view.questions.map(one => element("tr", {}, element("th", { scope: "row" }, one.name), element("td", {}, ...answer(one, view.lists, view.list))))));
  }

  function figures(list, units) {
    const { after, during, simulated, convergence, excused, fullest, stretch } = list.summary, base = list.healthy?.after?.share ?? 0, one = caseWord(list.kind);
    const loss = (id, found) => metric(id, found.most > 0 ? text.upTo(percent(found.most)) : percent(0), { below: base > 0 ? text.change(found.higher, found.lower, found.known, one) : text.lossIn(found.losing, found.known, one) });
    return element("div", { class: "figures" },
      after ? loss("loss_after", after) : metric("loss_after", missing(list.summary)), during ? loss("loss_before", during) : list.kind === "demand" && !convergence ? "" : metric("loss_before", missingDuring(list.summary)), simulated ? loss("loss_simulated", simulated) : "",
      ...convergence ? [metric("convergence", settled(convergence, units.time), { below: convergence.unfinished ? text.unfinished(convergence.unfinished) : null })] : [],
      ...base > 0 ? [metric(drawn(list.kind) ? "loss_mean_demand" : "loss_healthy", percent(base))] : [],
      ...fullest?.share != null ? [metric("utilization", text.upTo(percent(fullest.share)), { below: text.between(fullest.from, fullest.to) })] : [],
      ...stretch ? [metric("case_stretch", stretch.most > 1 ? text.upTo(text.times(stretch.most)) : text.times(stretch.most), { share: stretch.share, below: stretch.most > 1 ? element("a", { href: opens(list, stretch) }, caseName(stretch)) : null })] : [],
      ...excused > 0 ? [metric("excused", text.upTo(amount(excused, units.rate)))] : []);
  }

  const opens = (list, row) => app.href("case", { record: app.state.record, question: list.question, study: list.study || null, ...list.time_only ? { run: row.case } : { case: row.case } });

  /** The bar of a row: grey is lost without failures, red is added by the failure, dark red by rerouting. */
  function bar(row, base, end) {
    const after = row.after?.share ?? 0, during = row.during?.share ?? null, common = Math.min(base, after);
    const red = during !== null && after > Math.max(during, base) ? Math.max(during, common) : after;
    const at = value => `${value / end * 100}%`, part = (from, to, name) => to > from ? [svg("rect", { class: name, x: at(from), width: at(to - from), height: 16 })] : [];
    return svg("svg", { class: "bar", "aria-hidden": "true" }, ...part(0, common, "common"), ...part(common, red, "after"), ...part(red, after, "more"),
      ...during > after ? [svg("line", { class: "stem", x1: at(after), x2: at(during), y1: 8, y2: 8 })] : [], ...during > 0 ? [svg("circle", { class: "dot", cx: at(during), cy: 8, r: 4 })] : []);
  }

  /** A loss of a simulation, with the time at which it held. A placement has no time. */
  const share = (loss, unit) => [percent(loss.share), ...loss.interval ? [element("small", {}, text.span(time(loss.interval.start, unit), time(loss.interval.end, unit)))] : []];

  function table(list, view) {
    const { rows } = list, base = list.healthy?.after?.share ?? 0, timed = rows.some(row => row.during), simulated = rows.some(row => row.simulated), full = rows.some(row => row.fullest), traffic = rows.some(row => row.draw?.traffic);
    const most = Math.max(base, ...rows.flatMap(row => [row.after?.share ?? 0, row.during?.share ?? 0])), marks = ticks(Math.max(most, 0.001), 5).filter(one => one <= 1), end = Math.max(marks.at(-1), most);
    const line = row => {
      const link = element("a", { href: opens(list, row) }, caseName(row));
      const node = element("tr", { class: "opens" }, element("th", { scope: "row" }, link), ...traffic ? [element("td", { class: "number" }, row.draw?.traffic ? quantityText(row.draw.traffic, "ratio") : "")] : [],
        ...full ? [element("td", {}, row.fullest ? text.between(row.fullest.from, row.fullest.to) : ""), element("td", { class: "number strong" }, row.fullest?.share == null ? text.unmoved : percent(row.fullest.share)),
          element("td", { class: "bars" }, svg("svg", { class: "bar", "aria-hidden": "true" }, svg("rect", { class: "full", width: `${Math.min(1, row.fullest?.share ?? 0) * 100}%`, height: 16 })))]
          : [...timed ? [element("td", { class: "number" }, ...row.during ? share(row.during, view.units.time) : [missingDuring(row)])] : [], ...simulated ? [element("td", { class: "number" }, ...row.simulated ? share(row.simulated, view.units.time) : [missingDuring(row)])] : [], element("td", { class: "number strong" }, ...row.after ? share(row.after, view.units.time) : [missing(row)]), element("td", { class: "bars" }, bar(row, base, end))]);
      node.addEventListener("click", event => { if (event.target !== link) link.click(); });
      return node;
    };
    const scale = svg("svg", { class: "scale", "aria-hidden": "true" }, ...marks.map((one, i) => svg("text", { x: `${one / end * 100}%`, y: 12, "text-anchor": i ? i === marks.length - 1 ? "end" : "middle" : "start" }, `${Number((one * 100).toPrecision(3))}%`)));
    const heads = full ? [element("th", {}, text.fullest), element("th", { class: "number" }, metricName("utilization")), element("th", { class: "bars" })]
      : [...timed ? [element("th", { class: "number" }, metricName("loss_before"))] : [], ...simulated ? [element("th", { class: "number" }, metricName("loss_simulated"))] : [], element("th", { class: "number" }, metricName("loss_after")), element("th", { class: "bars" }, scale)];
    const key = (name, label) => element("span", {}, element("i", { class: name }), label), more = rows.some(row => row.during && row.after?.share > Math.max(row.during.share, base));
    return [
      element("div", { class: "scroll" }, element("table", { class: "rows losses", "aria-label": text.kinds[kindOf(view)](view.failures) }, element("thead", {}, element("tr", {}, element("th", {}, text.failed[kindOf(view)]), ...traffic ? [element("th", { class: "number" }, text.draw.traffic)] : [], ...heads)), element("tbody", {}, ...rows.map(line)))),
      rest(list, caseWord(view.kind)),
      full ? "" : element("p", { class: "key" }, ...base > 0 ? [key("common", drawn(view.kind) ? text.key.mean : text.key.healthy)] : [], key("after", text.key.after), ...more ? [key("more", text.key.more)] : [], ...timed ? [key("dot", text.key.during)] : []),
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

  function warnings(list) {
    if (!list.length) return "";
    return element("details", { class: "warnings" }, element("summary", {}, text.warnings(list.length)), element("ul", {}, ...list.map(one => element("li", {}, one))));
  }

  function draw(view, tables) {
    const { list } = view, chosen = view.lists.find(one => isShown(one, list));
    // The rows of a question that only a run over time answers are its runs.
    if (list) list.time_only = view.questions.find(one => one.name === list.question).type === "loss_over_time";
    keepFocus(host, () => host.replaceChildren(tables, recordNotice(app, view.notice),
      warnings(view.notice ? view.warnings : [...view.warnings, ...view.issues]), view.notice?.empty ? "" : questions(view),
      ...chosen && !alone(chosen) ? [element("section", { class: "failures" }, element("h2", {}, text.kinds[kindOf(chosen)](chosen.failures)), ...chosen.several_events ? histories(list, chosen) : [figures(chosen, chosen.units),
        ...chosen.failures ? [search(list, chosen), ...table(list, chosen)] : [element("a", { href: opens(list, list.healthy ?? { case: 0 }) }, list.healthy ? caseName(list.healthy) : text.healthy)]])] : []));
  }

  async function show(state, visit) {
    const { record, question, study, find, all } = state;
    clearTimeout(typing);
    if (state.revision !== asked) host.replaceChildren();
    asked = state.revision;
    const file = visit.record;
    if (file?.kind !== "run") {
      const { job } = app.files.project, part = (page, name) => element("a", { href: app.href(page, { record }) }, name);
      // A study that is still computed has no plan yet.
      const parts = file?.kind === "plan" ? [part("study", text.study), part("tables", text.tables)] : (record ? holds(job, record) : isStudy(job)) ? [part("study", text.study)] : [];
      const nav = parts.length ? [element("nav", { class: "parts" }, ...parts)] : [];
      if (file?.kind !== "plan") { host.replaceChildren(...nav, runs(app.files.project.rows)); return; }
      // The rows of the plan, whatever else is open. They are read one after the other.
      for (let reading = true; reading;) {
        const { variants, progress } = await visit.request("/screens/variants", { plan_revision: file.revision });
        keepFocus(host, () => host.replaceChildren(...nav, runs(variants.flatMap(one => one.rows.map(planned)))));
        reading = progress.running;
        if (reading) await visit(new Promise(done => { setTimeout(done, pause); }));
      }
      return;
    }
    const tables = element("nav", { class: "parts" }, element("a", {
      href: app.href("tables", { record }),
    }, text.tables));
    if (!host.firstChild) host.append(tables);
    draw(await visit.request("/screens/record", {
      id: file.id, revision: file.revision, view: "failures", limit: all ? every : first, ...find ? { query: find } : {}, ...question ? { question, study: Number(study ?? 0) } : {},
    }), tables);
  }
  return { show };
}
