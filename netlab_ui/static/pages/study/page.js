// A study: its variants side by side. Address: record (without it, the study that the server computes, of the model `file`), tab, variant (the one that the curve and the losses show),
// question and failures (whose losses are shown, instead of those of the plan), demand and list (the one that is shown, and how the list stood that it was opened from), seed (the only one that is shown),
// baseline (instead of the one of the plan), versus (the record beside it), metrics and failed ("all" of them), shows
// (cost or power), metric and limit (of the distribution), kind (of failure whose elements are shown), objects
// ("all" of these elements).
import { active, jobState } from "../../frame/jobs.js";
import { button, element, keepFocus, placesOf, readingPlace, replaceParts, segmented, select } from "../../frame/controls.js";
import { recordNotice, recordNotices, recordStatus } from "../../frame/record.js";
import { chosenTab, upLink, without } from "../../frame/tabs.js";
import { tip } from "../../frame/tips.js";
import { whileReading } from "../../frame/visit.js";
import { readTupleKey, tupleKey } from "../../identity.js";
import { counted } from "../../metrics/reading.js";
import { percent } from "../../quantity.js";
import { nameSavedFiles, savedFileLabels, watchRunLabels } from "../results/labels.js";
import { tableAddress } from "../tables/page.js";
import { comparison, comparisonExplanation, least, leftOut, overviewTable, pairedReadings, readingTable, shownBeside, updateColumnPages, updateNetworkDifferences } from "./compare.js";
import { comparePicker, savedRunSelect } from "./compare-picker.js";
import { asked as askedCases, distribution } from "./cases.js";
import { curves } from "./curve.js";
import { equipment } from "./equipment.js";
import { added, limits, sidesKey, tightest } from "./growth.js";
import { often, profile, sources } from "./loss.js";
import { dashed, swatch } from "./marks.js";
import { drawing, growthRow, growthRows, mapTarget, readMap } from "./maps.js";
import { over, readKey, same, stateTip, variantHeading, written } from "./names.js";
import { behind, fileOf, finished, holds, isStudy, planOf } from "./running.js";
import { axisAddress, axisSelection } from "./selection.js";
import { designOf, isRowsTab, listOf, rowsPanel, rowsQuery } from "./rows.js";
import { text } from "./text.js";
import { timedComparison } from "./timed.js";

const most = 1000;  // The failed elements that one answer can name.
const pause = [700, 5000];  // Least and most, between two questions about a study that is still being read.
const finalListings = 5;  // Let the checked listing catch up with the end of a job.
const tableEndpoint = "/screens/table";
const resetRows = { demand: null, demand_variant: null, list: null, find: null, snapshot: null, cursor: null, sort: null, order: null };
const resetQuestion = { ...resetRows, metric: null, limit: null, kind: null, objects: null, growth_run: null, answer_question: null };
/** The variant of the other run that the answer took, or the address names. */
export const theirVariant = (other, state) => {
  const wanted = other.selected_variant ?? readKey(state.other_variant);
  return wanted && other.variants.find(one => same(one.variant, wanted));
};
const questionKey = one => tupleKey([one.question, one.study ?? null]);
function readQuestionKey(key) {
  const pair = readTupleKey(key);
  if (pair?.length !== 2) return null;
  const [question, study] = pair;
  return typeof question === "string" && (typeof study === "string" || study === null) ? { question, study } : null;
}
const questionAddress = ({ question, study }) => ({ question, failures: study });

function jobProgress(job, status, counts = []) {
  if (job.status === "cancelling") return status;
  return [status, text.finished(...finished(job)), ...counts, job.status === "failed" ? job.reason : null].filter(Boolean).join(" · ");
}

function offerWarning(compared) {
  if (!compared || compared.status === "same_total") return "";
  const { total, different, unknown } = compared.pairs;
  const labels = [
    different ? `${text.networkDifferences.offered} · ${text.networkDifferences.changedPairs(different, total)}` : "",
    unknown ? `${text.offerUnknown} · ${text.networkDifferences.changedPairs(unknown, total)}` : "",
  ].filter(Boolean);
  return element("p", { class: "warning", role: "note" },
    tip(element("span", {}, labels.join(" · ")), compared.text));
}

function answerStates(states = []) {
  return states.length ? element("span", {}, ...states.flatMap((item, index) => [
    index ? " · " : "",
    tip(element("span", {}, states.length > 1 ? counted(item.count, item.state) : item.state), item.message),
  ])) : text.otherNoAnswers;
}

/** One level up: from a demand to the list, from a variant to the study, and from the study to the results. */
export const up = state => state.demand ? { page: "study", state: listOf(state) } : state.variant ? { page: "study", state: without(state, "variant") }
  : { page: "results", state: { record: state.record } };

/** What Tables shows for the same choice of the question and the seed. */
export function tableOf(state) {
  const { question, failures, seed } = state;
  const selection = { ...axisSelection(state), ...question ? { question, study: failures ?? null } : {}, ...seed ? { seed_keys: [seed] } : {} };
  return Object.keys(selection).length ? { selection: JSON.stringify(selection) } : {};
}

/** While records are read, keep the tab named by the address available. */
export function parts(answer, requested) {
  const question = answer.study_questions?.find(one => questionKey(one) === questionKey(answer));
  const panel = question?.panel;
  const available = { overview: true, cases: answer.question && panel !== "growth",
    demands: answer.question && (!panel || panel === "placement"),
    distribution: answer.question && (panel !== "growth" || question.has_failures_or_works),
    loss: answer.sources.length || answer.draw_losses || answer.timed_overview?.length || (answer.missing_selection && panel === "time") || answer.questions.length > 1,
    growth: answer.bottleneck || answer.extra_capacity, equipment: answer.cost };
  return Object.entries(text.tabs).flatMap(([id, label]) => {
    if (available[id]) return [{ id, label }];
    if (id === requested && answer.progress?.running) return [{ id, label, reading: true }];
    return [];
  });
}

export function mount(host, app) {
  let drawn = null, followed = null, width = 0, mapped = null, typing = null;
  let paging = null;
  const places = placesOf(host);
  const after = ({ tab, variant }) => tab === "growth" && variant && variant !== "all" ? variant : null;
  const keyOf = state => JSON.stringify([state.record, state.revision, state.axis, state.axis_values, questionKey({ question: state.question, study: state.failures }), state.seed, state.baseline, state.versus, state.versus_revision, state.answer_question, state.unanswered, state.other_question, state.other_variant, state.failed, after(state),
    ...isRowsTab(state.tab) ? [state.tab, state.variant, ...Object.keys(resetRows).map(name => state[name])] : []]);
  const asked = state => ({ ...axisSelection(state), ...state.question ? questionAddress({ question: state.question, study: state.failures ?? null }) : {}, ...state.seed ? { seed_keys: [state.seed] } : {}, ...state.baseline ? { baseline: readKey(state.baseline) } : {}, ...state.failed === "all" ? { sources: most } : {}, ...after(state) ? { pair: { after: readKey(after(state)) } } : {} });

  const follow = record => { followed = record; app.move({ record, file: null }, { replace: true }); };

  /** Opens the study that the server computes, of the model `model` if it is given, as soon as it has a record. */
  async function current(model, title, visit) {
    let checked = 0, lastJob = null;
    while (true) {
      const { job } = await visit.request("/project");
      if (model && !(isStudy(job) && job.model === model)) { app.open("results", { file: model }, { replace: true }); return; }
      if (!isStudy(job)) return;
      const running = active(job), state = jobState(job);
      const said = (name, words) => element("p", { class: name, role: "status", "aria-label": text.progress }, words);
      const progress = () => state ? said(running ? "solving" : "stopped", jobProgress(job, state))
        : said("note", job.reason ?? text.noRecord);
      // The job knows its runs, and the list of the records can take longer.
      if (running) { host.replaceChildren(progress()); visit.opened(); }
      const file = fileOf(job, (await visit.request("/results", {})).files);
      if (file) { follow(file.name); return; }
      if (job.id !== lastJob) { lastJob = job.id; checked = 0; }
      const reading = running || (++checked < finalListings && job.rows.some(row => row.record));
      host.replaceChildren(...reading ? [progress()] : [title[0], element("h1", {}, text.current), progress()]);
      visit.opened();
      if (!reading) return;
      visit.waits();
      await visit(new Promise(done => { setTimeout(done, pause[0]); }));
    }
  }

  /** Goes on with the plan once it stands for the record. What is shown stays until its answer is there. */
  function followPlan(state, files) {
    const plan = planOf(state.record, files);
    if (plan) follow(plan);
    return Boolean(plan);
  }

  async function show(state, visit) {
    clearTimeout(typing);
    paging = null;
    const title = [upLink(app, up({ record: state.record }), text.back), element("h1", {}, state.record ? text.title : text.none)];
    function refuse(said) {
      drawn = null;
      host.replaceChildren(...title, element("p", { class: "empty", role: "alert" }, said));
      return said;
    }
    for (const field of ["variant", "baseline", "other_variant"]) {
      if (state[field] === undefined || (field === "variant" && state.variant === "all") || (field === "other_variant" && !state.other_variant) || readKey(state[field])) continue;
      return refuse(text.badAddress[field]);
    }
    const key = keyOf(state), kept = drawn?.key === key && !drawn.pending && !drawn.answer.other_revision;
    if (state.tab === "demands" && state.cursor && state.cursor !== drawn?.state.cursor && drawn?.rows
      && state.snapshot === drawn.rows.snapshot
      && keyOf({ ...state, cursor: drawn.state.cursor, snapshot: drawn.state.snapshot }) === drawn.key) {
      paging = { state, place: readingPlace(host, visit.signal) };
    }
    const distributionChanged = state.tab === "distribution" && ["tab", "limit", "metric", "kind", "objects"].some(name => state[name] !== drawn?.state[name]);
    if (kept) draw({ ...drawn, state, title, saveCsv: null, saveRows: null, cases: distributionChanged ? null : drawn.cases,
      readStopped: false, readError: null, networkStopped: false, networkError: null, distributionError: null,
      map: state.variant === drawn.state.variant && state.tab === drawn.state.tab && state.growth_run === drawn.state.growth_run ? drawn.map : null });
    else if (drawn?.state.record === state.record ? drawn?.state.revision !== state.revision : state.record !== followed) {
      drawn = null;
      host.replaceChildren(...title);
    }
    else if (drawn && drawn.state.record === state.record) {
      draw({ ...drawn, key, state, title, pending: true, cases: null, rows: null, saveCsv: null, saveRows: null, rowError: null, map: null,
        readStopped: false, readError: null, networkStopped: false, networkError: null, distributionError: null });
    }
    if (!state.record) { await visit(current(state.file, title, visit)); return; }
    function finishRead(reason) {
      if (reason && (drawn?.key !== key || drawn.pending)) refuse(reason);
      else if (drawn?.key === key && (reason || drawn.pending || drawn.answer.progress.running)) {
        draw({ ...drawn, readStopped: true, readError: reason });
      }
    }
    const listing = await visit(whileReading(visit, async () => {
      const listing = await visit.request("/results", {});
      if (followPlan(state, listing.files)) return null;
      const notice = await visit(recordStatus(visit));
      if (!notice?.empty) return listing;
      drawn = null;
      host.replaceChildren(...title, recordNotice(app, notice));
      return null;
    }, reason => {
      if (reason || visit.signal.aborted) finishRead(reason);
    }));
    if (!listing) return;
    const { files } = listing;
    // A record without a plan is a study of its own, whatever else was opened before.
    const { id, kind, revision } = visit.record;
    const target = kind === "plan" ? { plan: id, plan_revision: revision } : { record: id, record_revision: revision };
    const answerQuestion = state.unanswered ?? state.answer_question;
    const query = { ...asked(state), ...target, use_study_question: true, cost_normalization: "total",
      ...answerQuestion ? { answer_question: answerQuestion } : {} };
    const beside = files.find(one => one.name === state.versus);
    if (state.versus && !beside) app.say(text.lost);
    async function showRows(answer) {
      if (!isRowsTab(state.tab) || !answer?.question || state.unanswered
        || !parts(answer, state.tab).some(one => one.id === state.tab && !one.reading)) return;
      const design = state.variant === "all" ? null : designOf(answer.variants, state.variant, readKey, same);
      const request = { ...target, ...rowsQuery(state, answer, design), study_rows: true };
      // An empty selection can lack the timed columns the previous seed sorted by.
      if (answer.missing_selection) request.sort = [];
      try {
        const rows = await visit.request(tableEndpoint, request);
        const download = rows.progress.running ? null : () => saveCsv({ ...request, snapshot: rows.snapshot });
        draw({ ...drawn, rows, rowError: null, saveRows: download });
      } catch (error) {
        if (!visit.signal.aborted) draw({ ...drawn, rowError: error.message });
      }
    }

    async function saveCsv(request) {
      try {
        const { name, content } = await visit(app.download(tableEndpoint, {
          ...target, ...request, cursor: undefined, format: "csv",
        }, { signal: visit.signal }));
        const file = element("a", { href: URL.createObjectURL(content), download: name ?? "study.csv" });
        file.click();
        setTimeout(() => URL.revokeObjectURL(file.href), 60_000);
      } catch (error) {
        if (!visit.signal.aborted) app.say(error.message);
      }
    }
    if (kept && beside) {
      draw({ ...drawn, saveCsv });
      await visit(showRows(drawn.answer));
    }
    const before = drawn?.state.record === state.record ? null : drawn?.answer;  // The same study, before its plan stood.
    // What this page shows of the same address already.
    const stands = drawn?.key === key && !drawn.pending ? drawn.answer : null;
    let answer = null, took = 0, waited = false;
    const interest = "/screens/network-interest", interests = [];
    let gone = false;
    function leave() {
      gone = true;
      for (const one of interests.splice(0)) app.request(interest, { leave: one }, { keepalive: true }).catch(() => {});
    }
    function stopLeaving() {
      leave();
      visit.signal.removeEventListener("abort", leave);
      globalThis.removeEventListener?.("pagehide", leave);
    }
    if (beside) {
      visit.signal.addEventListener("abort", leave, { once: true });
      globalThis.addEventListener?.("pagehide", leave, { once: true });
    }
    /** Has the records of the other run read behind those of this one. The comparison says what fails in it. */
    async function readAhead() {
      try {
        const { visit: ahead } = await visit.request(interest, {});
        interests.push(ahead);
        await visit.request(interest, { visit: ahead, plan: beside.id });
      } catch { /* The comparison reads them itself. */ }
    }
    // The other run can take long to read, so the page shows this one first.
    if (!(kept && beside)) {
      let ahead = beside?.kind !== "plan";
      const completed = await visit(whileReading(visit, async () => {
        while (!answer || answer.progress.running) {
          // An answer takes the place of a record that could be read, so a long one is asked for less often.
          if (answer) {
            waited = true;
            await visit(new Promise(done => { setTimeout(done, Math.min(Math.max(pause[0], 2 * took), pause[1])); }));
          }
          const began = performance.now();
          const found = await visit.request("/screens/variants", query);
          took = performance.now() - began;
          if (!ahead && found.progress.running) { ahead = true; readAhead(); }
          const last = answer ?? stands;
          answer = last && JSON.stringify(found) === JSON.stringify(last) ? last : found;
          if (!behind(before, answer)) {
            const keptRows = drawn?.key === key && drawn.answer.question === answer.question && drawn.answer.study === answer.study;
            draw({ ...answer === drawn?.answer ? drawn : {}, key, state, title, files, answer, saveCsv,
              rows: keptRows ? drawn.rows : null, saveRows: keptRows ? drawn.saveRows : null });
            await visit(showRows(answer));
            if (answer.progress.running && app.running && holds(app.job, state.record)) visit.waits();
          }
        }
        return true;
      }, finishRead));
      if (!completed) { stopLeaving(); return; }
    }
    let besideModel;
    try {
      const { files: savedFiles } = await visit.request("/results", { model: null });
      besideModel = savedFiles.find(one => one.name === beside?.name)?.model;
      const nameSaved = differences => draw({ ...drawn, savedFiles, savedNames: savedFileLabels(savedFiles, { stem: true, differences }) });
      // The names of the same files stand there already, with what differs.
      if (JSON.stringify(savedFiles) !== JSON.stringify(drawn.savedFiles)) nameSaved();
      nameSavedFiles(visit, savedFiles, nameSaved);
    } catch (error) {
      if (error.name === "AbortError" || error.code === "record_changed") throw error;
    }
    if (waited && followPlan(state, (await visit.request("/results", {})).files)) return;
    if (state.tab === "distribution" && drawn.answer.question && !drawn.answer.missing_selection) {
      draw({ ...drawn, distributionReading: true });
      let cases = drawn.cases;
      await visit(whileReading(visit, async () => {
        cases = await visit.request("/screens/study", { ...askedCases(state, drawn.answer), ...target });
      }, reason => {
        draw({ ...drawn, cases, distributionReading: false, distributionError: reason });
      }));
    }
    const shown = drawn.answer, question = shown.study_questions?.find(one => questionKey(one) === questionKey(shown));
    const tab = chosenTab(parts(shown, state.tab), state);
    const map = ["overview", "growth", "loss"].includes(tab) && mapTarget(shown,
      designOf(shown.variants, state.variant, readKey, same),
      tab === "growth" || question?.panel === "growth", question?.panel === "growth" ? shown.question : null, state.growth_run);
    async function showMap() {
      if (!map) return;
      try {
        const file = files.find(one => one.name === map.record) ?? await visit(app.files.find(map.record, visit));
        if (file) {
          const view = await visit(readMap(map, file.id, visit.request)), found = { target: map, view };
          if (JSON.stringify(found) !== JSON.stringify(drawn.map)) draw({ ...drawn, map: found });
        }
      } catch (error) {
        if (error.name === "AbortError") throw error;
        draw({ ...drawn, map: { error: error.message } });
      }
    }
    async function nameRuns() {
      if (tab !== "overview" || !visit.record.source?.name) return;
      try {
        const { files: saved } = await visit.request("/results", { model: visit.record.source.name });
        const standing = JSON.stringify(saved) === JSON.stringify(drawn.runFiles) ? [...drawn.runNames] : null;
        watchRunLabels(visit, saved, names => draw({ ...drawn, runFiles: saved, runNames: new Map(names) }), standing);
      } catch (error) {
        if (error.name === "AbortError") throw error;
      }
    }
    // The numbers of a comparison do not wait for these two, and what stops them is told below, where they are awaited.
    const extras = Promise.all([showMap(), nameRuns()]);
    extras.catch(() => {});
    if (!beside) { await visit(extras); return; }
    draw({ ...drawn, waiting: true });
    await visit(whileReading(visit, async () => {
      try {
        const { visit: networkVisit } = await visit.request(interest, {});
        interests.push(networkVisit);
        let revision = state.versus_revision, shown = null, read = false;
        const otherQuestion = readQuestionKey(state.other_question);
        while (!gone) {
          const began = performance.now();
          answer = await visit.request("/screens/variants", { ...query, other: beside.id, other_revision: revision,
            ...otherQuestion ? { other_scope: otherQuestion } : { other_question: state.other_question },
            other_variant: state.other_variant, network_visit: networkVisit });
          if (gone) return;
          if (!revision && answer.other_revision) visit.pin({ versus_revision: answer.other_revision });
          revision = answer.other_revision;
          if (revision) visit.compared = { ...beside, model: besideModel, revision };
          const { other, ...rest } = answer;
          const { network_comparison, network_differences, ...readings } = other ?? {};
          const waiting = Boolean(answer.progress.running || answer.other_running);
          const current = JSON.stringify([rest, readings, waiting]);
          if (current === shown) {
            const previous = drawn.answer.other;
            drawn = { ...drawn, answer };
            if (JSON.stringify([network_comparison, network_differences]) !==
                JSON.stringify([previous?.network_comparison, previous?.network_differences])) {
              const label = host.querySelector(".compare-with-label");
              if (label) tip(label, comparisonExplanation(other), { scroll: true });
              const line = host.querySelector(".study-network-differences");
              if (line) updateNetworkDifferences(line, other, ...[state.record, state.versus].map(name => drawn.runNames?.get(name) ?? drawn.savedNames?.get(name) ?? name), waiting);
            }
          } else {
            shown = current;
            draw({ ...drawn, key: keyOf(state), answer, waiting });
          }
          if (!waiting && !network_comparison?.pending) break;
          // The networks of the last records are compared soon after these are read.
          const delay = read || waiting ? Math.min(Math.max(pause[0], 2 * (performance.now() - began)), pause[1]) : pause[0];
          read = !waiting;
          await visit(new Promise(done => { setTimeout(done, delay); }));
        }
      } finally {
        stopLeaving();
      }
    }, reason => {
      if (reason || drawn.waiting || drawn.answer.other?.network_comparison?.pending) {
        draw({ ...drawn, waiting: false, networkStopped: true, networkError: reason });
      }
    }));
    await visit(extras);
  }

  function draw(next) {
    const search = 'input[data-action="study-find"]';
    const typed = drawn?.key === next.key ? host.querySelector?.(search)?.value : undefined;
    const growthTable = "[data-growth-overview]";
    const growthChanged = next.state.variant !== drawn?.state.variant || !host.querySelector?.(growthTable);
    // What the listeners of the page read. A name, a map or a file to save shows in the markup.
    const keep = ["state", "answer", "rows", "rowError", "cases"].every(name => next[name] === drawn?.[name]);
    if (next.state.record !== drawn?.state.record) places.clear(); else places.read();
    drawn = next;
    width = host.clientWidth;
    keepFocus(host, () => {
      const parts = drawnPage(next);
      places.unfold(parts);
      if (paging?.state === next.state) paging.place.clear();
      replaceParts(host, parts, { keep, holders: ".overview, .overview > div" });
      if (paging?.state === next.state && !next.rows && !next.rowError) paging.place.wait();
    });
    if (paging?.state === next.state && (next.rows || next.rowError)) {
      paging.place.restore();
      paging = null;
    }
    places.scroll();
    const growth = host.querySelector?.(growthTable);
    if (growth) {
      const column = growthChanged && next.state.variant && growth.querySelector("thead .chosen");
      if (column) {
        const { left, right } = growth.getBoundingClientRect();
        const header = column.getBoundingClientRect();
        growth.scrollLeft += header.right > right ? header.right - right : Math.min(0, header.left - left);
      }
    }
    updateColumnPages(host);
    if (typed !== undefined) {
      const field = host.querySelector?.(search);
      if (field) field.value = typed;
    }
    const room = host.querySelector?.(".study-map-room");
    if (!room || mapped?.source !== next.map) {
      mapped?.drawing?.destroy();
      mapped = null;
    }
    if (room && next.map?.view) {
      if (!mapped) {
        const content = element("div", {});
        mapped = { source: next.map, content, drawing: drawing(content, next.map.view, next.map.target) };
      }
      if (mapped.content.parentNode !== room) room.append(mapped.content);
    }
    if (!mapped?.drawing) host.querySelector?.(".map-sides")?.remove();
  }

  function drawnPage({ state, title, files, answer, waiting, pending, cases, rows, rowError, saveRows, saveCsv, map, runNames, runFiles, savedNames, savedFiles,
    readStopped, readError, networkStopped, networkError, distributionReading, distributionError }) {
    /** A run by its time, or by its file while the saved results are read. */
    const named = name => runNames?.get(name) ?? savedNames?.get(name) ?? name;
    const { variants, progress, run_status: runStatus } = answer;
    const chosen = designOf(variants, state.variant, readKey, same);
    const heading = one => variantHeading(answer.axis, one);
    const axes = (answer.axes ?? []).filter(one => one.key !== "seed" && one.values.length > 1);
    const stopped = readStopped || networkStopped, running = progress.running && !stopped;
    const list = parts(answer, running ? state.tab : null);
    if (pending && !readStopped && Object.hasOwn(text.tabs, state.tab) && !list.some(one => one.id === state.tab)) list.push({ id: state.tab, label: text.tabs[state.tab] });
    const tab = chosenTab(list, state);
    const primary = new Set(["overview", "cases", "demands", "equipment"]);
    const main = list.filter(one => primary.has(one.id));
    const secondary = list.filter(one => !primary.has(one.id));
    const sectionLinks = items => items.map(one => element("a", {
      href: app.href("study", { ...state, ...resetRows, tab: one.id === "overview" ? null : one.id }),
      "aria-current": one.id === tab ? "true" : null,
    }, one.label));
    const nav = element("nav", { class: "parts", "aria-label": text.parts, "data-running": String(running), "data-completed": runStatus.completed ?? 0 }, ...sectionLinks(main));
    const moreTabs = () => element("nav", { class: "parts study-detail-links", "aria-label": text.otherPages },
      ...sectionLinks(secondary), element("a", { href: app.href("tables", {
        record: state.record, ...tableOf(pending ? state : { ...state, question: answer.question, failures: answer.study }),
      }) }, text.tables));
    const runs = variants.flatMap(one => one.rows);
    const job = holds(app.job, state.record) ? app.job : null;
    const solving = active(job), status = jobState(job);
    const counts = status && (solving || progress.running) ? []
      : Object.entries(text.runStatus).filter(([kind]) => runStatus[kind])
        .map(([kind, label]) => counted(runStatus[kind], label));
    if (!status) {
      for (const item of answer.records_unavailable ?? (runStatus.missing ? [{ count: runStatus.missing, reason: "record-missing" }] : []))
        counts.push(counted(item.count, item.reason === "record-missing" ? "missing" : item.state));
    }
    const said = status ? jobProgress(job, status, counts) : running ? text.reading(progress.ready, progress.total)
      : [text.finished(...finished(null, answer)), ...counts].join(" · ");
    const questions = answer.study_questions ?? [];
    const scope = pending && state.question ? { question: state.question, study: state.failures } : answer;
    const currentQuestion = questions.find(one => state.unanswered ? one.question === state.unanswered : questionKey(one) === questionKey(scope));
    const unanswered = currentQuestion?.status === "unanswered";
    const growthOverviewOpen = currentQuestion?.panel === "growth" && tab === "overview";
    const problem = reason => element("p", { class: "note", role: "alert" }, reason);
    const view = { overview, loss, growth, cases: readingRows, demands: readingRows,
      distribution: () => [cases ? distribution(cases, variants, { axis: answer.axis, width: roomOf(), every: state.objects === "all", points: answer.point_count > 1 ? answer.point_label : null, record: state.record, move: change => app.move(change), table: query => app.href("tables", tableAddress(state.record, query)) }) : "",
        distributionError ? problem(distributionError) : distributionReading ? element("p", { role: "status" }, text.wait) : ""],
      equipment: () => [equipment(answer, { shows: state.shows, choose: shows => app.move({ shows }),
        download: saveCsv })] }[tab];
    const reading = list.find(one => one.id === tab).reading;
    const content = pending && readStopped ? [] : pending || reading ? [element("p", { class: "note", role: "status" }, text.readingTab)]
      : answer.missing_selection && !isRowsTab(tab)
        ? [element("p", { class: "note", role: "status" }, text.noSelectedRecords(answer.missing_selection))]
      : unanswered && tab !== "equipment" && (tab !== "overview" || !variants.length)
        ? [unansweredNote()]
      : variants.length ? view() : state.axis_values ? [element("p", { class: "note", role: "status" },
        tip(element("span", {}, text.noAxisRows), text.noAxisRowsTip))] : [];
    const grown = currentQuestion?.scaled_by && currentQuestion.panel !== "growth"
      ? tip(element("small", { class: "note study-grown" }, text.grown), text.grownTip(currentQuestion.scaled_by)) : "";
    return [element("div", { class: "study-navigation" }, questionTabs(), nav, grown,
        axisPickers(), isRowsTab(tab) ? designPicker() : "",
        element("div", { class: "study-run-controls" }, tab === "overview" ? runPicker() : "", compareControl())),
      readError ? problem(readError) : "",
      status || !readError && (running || counts.length || waiting) ? element("p", { class: solving ? "solving" : status ? "stopped" : "note", role: "status", "aria-label": text.progress }, said,
        waiting && tab === "overview" && (pending || reading || !answer.other) ? ` · ${text.readingOther}` : "") : "",
      !pending && !unanswered ? offerWarning(answer.load_comparison) : "",
      networkError && (tab !== "overview" || pending || reading || unanswered || !variants.length || answer.missing_selection) ? problem(networkError) : "",
      recordNotices(app, answer.record_notices, { reading: !stopped }),
      !growthOverviewOpen && (tab !== "overview" || state.seed) ? seedPicker() : "",
      ...content,
      tab === "overview" && !unanswered && (currentQuestion?.panel === "growth" || !hasMetrics(answer) && !answer.timed_overview?.length) ? metricsButton() : "",
      !primary.has(tab) || state.metrics === "all" ? moreTabs() : "",
      element("div", { class: "choices" }, ...pickers(),
        tab === "overview" && (growthOverviewOpen ? state.metrics === "all" || state.seed : state.metrics === "all" && !state.seed) ? seedPicker() : "")];

    function questionTitle(one) {
      return one.panel === "placement" && !one.has_failures_or_works
        ? text.questionTabs.healthy : text.questionTabs[one.panel] ?? text.questionTabs.unanswered;
    }

    function questionTabs() {
      if (questions.length < 2) return "";
      const label = one => questions.filter(other => other.question === one.question).length > 1
        ? text.questionScope(one) : one.question;
      return element("nav", { class: "segmented study-questions", "aria-label": text.question },
        ...questions.map(one => element("a", {
          href: app.href("study", { ...state, ...resetQuestion, ...questionAddress(one.status === "unanswered" ? { question: null, study: null } : one),
            tab: one.panel === "growth" || one.status === "unanswered" ? "overview" : state.tab,
            unanswered: one.status === "unanswered" ? one.question : null }),
          title: questionTitle(one),
          "aria-current": one === currentQuestion ? "true" : null,
        }, label(one))));
    }

    function readingRows() {
      if (rowError) return [element("p", { role: "alert" }, rowError),
        button(text.studyRows.reload, () => app.move(resetRows))];
      if (answer.missing_selection && rows) return [element("p", { class: "note", role: "status" },
        tip(element("span", {}, text.few(0, rows.runs.planned)), text.noSelectedRecords(rows.runs.planned)))];
      const timed = currentQuestion?.panel === "time";
      return [element("section", { class: "study-list" }, ...rowsPanel(rows, state, {
        timed,
        narrow: roomOf() < 600,
        find: value => {
          clearTimeout(typing);
          typing = setTimeout(() => app.move({ find: value.trim() || null, cursor: null, snapshot: null }, { replace: true }), 250);
        },
        open: (ref, row) => link(ref, row, rows?.snapshot),
        table: rows && (state.demand || state.tab === "cases") ? app.href("tables", tableAddress(state.record, {
          ...state.demand ? rowsQuery(state, answer, chosen) : { table: timed ? "runs" : "cases", filters: [] },
          selection: rows.selection, snapshot: rows.snapshot,
        })) : null,
        move: change => app.move(change), save: saveRows,
        href: next => app.href("study", next),
      }))];
    }

    function axisPickers() {
      if (axes.length < 2) return "";
      const { coordinate_values } = axisSelection(state), axis = pending && state.axis || answer.axis;
      const values = new Map(Object.entries(coordinate_values ?? {}).map(([name, value]) => [name, written(value)]));
      const reset = { ...resetRows, variant: null, baseline: null, seed: null, kind: null, growth_run: null };
      const compare = select([...answer.axis ? [] : [["", text.allAxes]], ...axes.map(one => [one.key, one.label])], axis ?? "");
      compare.addEventListener("change", () => {
        values.delete(compare.value);
        app.move({ ...reset, axis: compare.value || null, axis_values: axisAddress(values) });
      });
      const label = (name, control) => element("label", { class: "picker" }, element("span", {}, name), control);
      return element("div", { class: "study-runs study-axes" }, label(text.compareAxis, compare),
        ...axes.filter(one => one.key !== axis).map(one => {
          const choice = select([["", text.everySeed], ...one.values.map(value => [written(value), String(value.value)])], values.get(one.key) ?? "");
          choice.addEventListener("change", () => {
            if (choice.value) values.set(one.key, choice.value);
            else values.delete(one.key);
            app.move({ ...reset, axis_values: axisAddress(values) });
          });
          return label(one.label, choice);
        }));
    }

    function designPicker() {
      if (variants.length < 2) return "";
      const demandDesign = variants.find(one => one.variant_key === state.demand_variant);
      const current = demandDesign ? written(demandDesign.variant) : state.variant === "all" ? "all" : written(chosen.variant);
      const control = select([["all", text.allVariants], ...variants.map(one => [written(one.variant), heading(one)])], current);
      control.addEventListener("change", () => app.move({ variant: control.value, demand_variant: null, list: null, snapshot: null, cursor: null }));
      return element("label", { class: "picker study-design" }, element("span", {}, text.variant), control);
    }

    function compareControl() {
      const others = files.filter(one => one.name !== state.record);
      const other = pending ? null : answer.other;
      const seed = answer.seeds.find(one => one.key === state.seed);
      const reason = state.versus && !others.some(one => one.name === state.versus) ? tip(element("span", {}, text.runMissing), text.lost)
        : seed && other && !other.seeds.some(one => one.key === seed.key)
          ? tip(element("span", {}, text.missingSeed(seed.value)), text.noSeed(seed.value, named(state.versus)))
        : !waiting && (other?.answer_states?.length || other?.no_answers) ? answerStates(other.answer_states)
          : other?.scopes.length === 1 && !other.question && !waiting
            ? tip(element("span", {}, text.otherQuestionUnavailable), text.otherQuestionUnavailableTip) : "";
      const theirs = other && theirVariant(other, state);
      const choices = other ? [
        other.scopes.length > 1
          ? pick(text.itsQuestion, [["", text.chooseQuestion], ...other.scopes.map(scope => [questionKey(scope), text.questionScope(scope)])],
            other.question ? questionKey(other) : "", "other_question") : "",
        other.variants.length > 1 ? pick(text.itsVariant, [["", text.allVariants], ...other.variants.map(one => [written(one.variant), variantHeading(other.axis, one)])],
          theirs ? written(theirs.variant) : "", "other_variant") : "",
      ] : [];
      return comparePicker(others.map(one => [one.name, named(one.name)]), state.versus,
        versus => app.move({ versus, versus_revision: null, other_question: null, other_variant: null }), reason, choices,
        { saved: true, explanation: comparisonExplanation(other) });
    }

    function unansweredNote() {
      const { state = text.unanswered, message = currentQuestion.reason } = currentQuestion;
      return element("p", { class: "note", role: "status" },
        stateTip({ state, message }));
    }

    function runPicker() {
      const current = savedFiles?.find(one => one.name === state.record);
      const peers = runFiles ?? (current?.model ? savedFiles.filter(one => one.model === current.model) : []);
      const others = peers.filter(one => one.name !== state.record && one.kind === "plan");
      if (!others.length) return "";
      const menu = [[state.record, runNames?.get(state.record) ?? named(state.record)],
        ...others.map(one => [one.name, named(one.name)])];
      const record = savedRunSelect(menu, state.record);
      record.addEventListener("change", () => app.open("study", { record: record.value }));
      return element("div", { class: "study-runs" }, element("label", { class: "picker" }, element("span", {}, text.run), record));
    }

    function pickers() {
      const base = variants.find(one => one.baseline), baseline = select([...base ? [] : [["", text.noBaseline]], ...variants.map(one => [written(one.variant), heading(one)])], pending && state.baseline ? written(readKey(state.baseline)) : base ? written(base.variant) : "");
      baseline.addEventListener("change", () => app.move({ baseline: baseline.value }));
      const picker = (name, control, about) => element("label", { class: "picker" }, tip(element("span", {}, name), about), control);
      const compares = tab === "overview" && state.metrics === "all" && variants.length;
      const choices = questions.filter(one => one.status === "answered" &&
        (one.panel !== "growth" || tab === "distribution" && one.has_failures_or_works));
      const several = one => choices.filter(each => each.question === one.question).length > 1;
      const question = select(choices.map(one => [questionKey(one), several(one) ? text.questionScope(one) : one.question]), questionKey(scope));
      question.addEventListener("change", () => app.move({ ...resetQuestion, ...questionAddress(readQuestionKey(question.value)), unanswered: null }));
      return [choices.length > 1 && ["distribution", "loss"].includes(tab) ? picker(text.question, question) : "", variants.length > 1 && ((compares && answer.metrics.length) || tab === "growth") ? picker(text.baseline, baseline) : ""];
    }

    function seedPicker() {
      const { seeds } = answer;
      if (seeds.length < 2 && !state.seed) return "";
      const seed = select([["", text.everySeed], ...seeds.map(one => [one.key, String(one.value)])], state.seed ?? "");
      seed.addEventListener("change", () => app.move({ seed: seed.value || null, list: null, snapshot: null, cursor: null }));
      return element("label", { class: "picker study-seed" }, element("span", {}, text.seed), seed);
    }

    function roomOf() {
      const box = getComputedStyle(host);
      return width - parseFloat(box.paddingLeft) - parseFloat(box.paddingRight);
    }

    function pick(name, options, value, field) {
      const control = select(options, value);
      control.addEventListener("change", () => app.move({ [field]: control.value }));
      return element("label", { class: "picker" }, element("span", {}, name), control);
    }

    function hasMetrics(value) {
      return value.descriptive?.declared ?? Boolean(value.metrics.length);
    }

    function metricsButton() {
      const expanded = state.metrics === "all";
      return button(expanded ? text.fewer : text.more, () => app.move({ metrics: expanded ? null : "all" }),
        { class: "quiet", "data-action": "metrics", "aria-expanded": String(expanded) });
    }

    function selectDesign(one) { app.move({ variant: written(one.variant), growth_run: null }); }

    function overview() {
      const growing = currentQuestion?.panel === "growth";
      const room = roomOf(), current = answer.descriptive, other = answer.other;
      const every = state.metrics === "all", needed = Math.max(least(variants), Math.floor(room * 0.56));
      const split = !unanswered && answer.availability?.some(one => one.steps.length) && room - needed >= 360, table = split ? needed : room;
      const axisLabel = axes.length > 1 ? axes.find(one => one.key === answer.axis)?.label : undefined;
      const compactGrowth = growing && !every && !other && !unanswered;
      const compared = comparison(answer, { wide: true, chosen, every, overview: true, equipmentOnly: unanswered, compactGrowth, choose: selectDesign, axisLabel });
      const comparisonRoom = compared ? overviewTable(compared, {
        width: table, minimum: 118 + 120 * variants.length, label: text.comparison, growth: compactGrowth,
      }) : "";
      if (unanswered) return [unansweredNote(), comparisonRoom];
      const own = hasMetrics(answer);
      const timed = currentQuestion?.panel === "time" && (answer.timed_overview ?? []).length;
      const reading = stopped ? new Set(variants.flatMap(one => one.rows.filter(row =>
        row.issues.some(issue => issue.rule === "record-reading")).map(row => row.row))) : null;
      const body = [...timed ? [
        metricsButton(),
        ...overTime(every),
      ] : !own ? [
        ...readingTable(current?.descriptions ?? [], text.netlabQuestionReadings, reading, answer.axis),
      ] : [], comparisonRoom, own && !growing && !timed ? metricsButton() : ""];
      const plot = curve(answer.availability, variants, split ? room - table - 32 : room,
        { axis: answer.axis, chosen, choose: selectDesign, overlaid: other?.availability, otherAxis: other?.axis,
          other: other?.question ? text.studyQuestion(named(state.versus), other) : named(state.versus) });
      const parts = element("div", { class: "overview" }, element("div", {}, ...body), plot);
      if (split) parts.style.gridTemplateColumns = `${table}px minmax(0, 1fr)`;
      const differences = element("div", { class: "study-network-differences" });
      if (other) updateNetworkDifferences(differences, other, named(state.record), named(state.versus), waiting, networkStopped);
      if (networkError) differences.append(problem(networkError));
      return [other || networkError ? differences : "", parts, ...growing ? growthOverview() : timed ? [] : [profile(answer, chosen, room), mapRoom(false)], other ? otherStudy(other, every, room) : "", ...other?.paired.length ? [pairedReadings(other.paired,
        text.studyQuestion(named(state.record), current), text.studyQuestion(named(state.versus), other), answer.axis)] : [],
        ...answer.progress.running ? [] : [leftOut(answer)]];
    }

    function otherStudy(other, every, room) {
      const chosenOther = theirVariant(other, state);
      const selected = chosenOther ? [chosenOther] : other.variants;
      if (!other.question) return "";
      const compared = new Map(other.metrics.map(metric => [metric.metric, metric.variants ?? []]));
      const alreadyShown = (metric, cell) => compared.get(metric.metric)?.some(one =>
        shownBeside(metric.metric, one) && same(one.other, cell.variant));
      const otherMetrics = other.declared_metrics.map(metric => ({
        ...metric, variants: metric.variants.filter(cell => selected.some(one => same(one.variant, cell.variant))),
      })).filter(metric => metric.variants.some(cell => !alreadyShown(metric, cell) && cell.points.some(point => point.value)));
      const body = other.declared
        ? otherMetrics.length ? comparison({ ...other, other: null, metrics: otherMetrics, variants: selected },
          { wide: least(selected) <= room, every, chosen: chosenOther, choose: one => app.move({ other_variant: written(one.variant) }) }) : ""
        : readingTable(other.descriptions, other.declared_metrics.length ? text.netlabQuestionReadings : text.netlabReadings, null, other.axis);
      const plot = curve(other.separate_availability, selected, room,
        { axis: other.axis, chosen: chosenOther, choose: one => app.move({ other_variant: written(one.variant) }), dashedOnly: true });
      return (Array.isArray(body) ? body.length : body) || plot
        ? element("section", { class: "other-study" },
          element("h2", {}, text.questionScope(other)), ...Array.isArray(body) ? body : [body], plot) : "";
    }

    function curve(found, variants, room, { axis, chosen, choose, overlaid, otherAxis, other, dashedOnly = false }) {
      const lines = (values, other, axis) => (values ?? []).map(one => ({ ...one, other, at: variants.findIndex(each => same(each.variant, one.variant)) })).filter(one => one.at >= 0)
        .map(one => ({ ...one, name: variantHeading(axis, one.label == null ? variants[one.at] : one), baseline: variants[one.at].baseline, chosen: variants[one.at] === chosen }));
      const own = lines(found, dashedOnly, axis), beside = lines(overlaid, true, otherAxis).map(one => ({ ...one, shared: one.own_variants.length > 1 }));
      const all = [...own, ...beside];
      if (!all.some(one => one.steps.length)) return "";
      const off = Math.max(...all.map(one => one.error));
      const tolerance = percent(off, "at_most");
      const support = beside.filter(one => one.runs.used < one.runs.planned)
        .map(one => [one.name, text.few(one.runs.used, one.runs.planned)]);
      const uniform = support.length === beside.length && new Set(support.map(([, count]) => count)).size === 1;
      const count = uniform ? support[0][1] : support.map(([name, count]) => `${name} · ${count}`).join(", ");
      const reference = beside.length ? element("span", {}, dashed(), other,
        count ? element("small", { class: "few" }, ` ${count}`) : "") : "";
      return element("section", { class: "availability" }, element("h2", {}, text.curve.title),
        element("p", { class: "keys" }, ...own.map(one => element("span", {}, swatch(one.at),
          button(one.name, () => choose(variants[one.at]), {
            class: "quiet", "aria-pressed": String(one.chosen), "data-action": `curve-${dashedOnly ? "other-" : ""}${written(one.variant)}`,
          }), over(one.runs))),
          reference),
        curves(all, Math.max(280, room)), off ? element("p", { class: "note" },
          tip(element("span", {}, text.curve.off(tolerance)), text.curve.offTip(tolerance))) : "");
    }

    function choiceOf(list, one, label = text.variant, go = variant => app.move({ variant, snapshot: null, cursor: null })) {
      if (list.length < 2) return "";
      return element("div", { class: "bar-line" }, segmented(label, list.map(each => ({ id: written(each.variant), label: heading(each) })), written(one.variant),
        go));
    }

    function link(ref, row, snapshot) {
      if (!ref) return null;
      const record = rows?.case_records?.[ref.record_revision] ?? runs.find(row => row.revision === ref.record_revision)?.record;
      if (!record) return null;
      const place = { record, revision: ref.record_revision, question: ref.question, study: ref.study_index || null,
        above: app.href("study", { ...state, ...snapshot ? { snapshot } : {} }) };
      // Runs with several events have a page of their own. One failure followed in time is a case.
      if (row?.several_events) return app.href("run", { ...place, run: ref.run_index });
      const walk = row && rows?.table === "case_summary" ? JSON.stringify([
        answer.question, answer.study ?? null, state.variant === "all" ? null : row.variant_key,
        rows.offset + rows.rows.indexOf(row),
      ]) : null;
      return app.href("case", { ...place, case: ref.case_index, run: ref.run_index, whole_demand: row?.demand ?? state.demand, case_walk: walk });
    }

    function growthOverview() {
      const rows = growthRows(answer, chosen, answer.question);
      const run = growthRow(rows, state.growth_run);
      const view = map?.target?.row?.row === run?.row ? map?.view : null;
      return [element("div", { class: "study-growth-detail" }, mapRoom(true),
        tightest(rows, run, view?.boundary, view?.network, growth_run => app.move({ growth_run }), ref => link({ ...ref, case_index: null })))];
    }

    function growth() {
      const rest = variants.filter(one => !one.baseline), after = rest.find(one => one.variant_key === answer.extra_capacity?.after_key) ?? rest[0];
      return [added(answer, choiceOf(rest, after, text.variant, variant => app.move({ tab: "growth", variant }))),
        element("div", { class: "study-growth-detail" }, mapRoom(true),
          element("div", {}, limits(answer, ref => link({ ...ref, case_index: null })), map?.view?.boundary ? sidesKey(map.target.row) : ""))];
    }

    function loss() {
      if (answer.timed_overview?.length) return overTime(true);
      if (!answer.sources.length && !answer.draw_losses) return [element("p", { class: "note" },
        tip(element("span", {}, text.loss.noAnswer), text.loss.noAnswerTip(answer.question)))];
      return [choiceOf(variants, chosen), mapRoom(false), sources(answer, chosen, link, () => app.move({ failed: "all" })), often(answer)];
    }

    function overTime(every) {
      const lines = answer.other?.timed_series ?? [];
      const beside = lines.find(one => one.own_variants.some(variant => same(variant, chosen.variant)));
      const ranked = beside && { series: beside.series, name: named(state.versus), ownName: named(state.record) };
      return timedComparison(answer.timed_overview, variants, chosen, selectDesign, answer.axis, roomOf(), link, every, ranked, answer.other);
    }

    function mapRoom(growth) {
      if (!map) return "";
      return element("section", { class: "study-map-room" },
        element("h2", {}, growth ? tab === "overview" ? heading(chosen) : text.maps.growth : text.maps.loss(heading(chosen))),
        map.error ? element("p", { class: "note" }, map.error) : "");
    }
  }

  if (globalThis.ResizeObserver) new ResizeObserver(() => { if (drawn && !host.hidden && host.clientWidth !== width) draw(drawn); }).observe(host);
  return {
    // What stands above and below them are the choices themselves.
    numbers: [[":scope > :not(.study-navigation, .choices, .study-detail-links, .study-list), .study-list tbody",
      ["axis", "axis_values", "question", "failures", "seed", "baseline", "answer_question", "unanswered"]]],
    show, drawing: () => mapped?.drawing?.node,
    /** The rows of the plan behind the chosen variant. */
    chosenRows: () => drawn ? designOf(drawn.answer.variants, drawn.state.variant, readKey, same)?.rows.map(one => one.row) ?? [] : [],
    /** Escape lets go of what is chosen on the map first. */
    up(state) {
      const map = mapped?.drawing;
      if (!map?.chosen) return up(state);
      map.select(null);
      return null;
    },
  };
}
