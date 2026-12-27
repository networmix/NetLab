// A study: its variants side by side. Address: record (without it, the study that the server computes), tab, variant (the one that the curve and the losses show),
// question and failures (whose losses are shown, instead of those of the plan), seed (the only one that is shown),
// baseline (instead of the one of the plan), versus (the record beside it), metrics and failed ("all" of them), shows
// (cost or power), metric and limit (of the distribution), kind (of failure whose elements are shown), objects
// ("all" of these elements).
import { button, element, keepFocus, segmented, select } from "../../frame/controls.js";
import { recordNotice, recordNotices, recordStatus } from "../../frame/record.js";
import { chosenTab, tabs, upLink, without } from "../../frame/tabs.js";
import { tip } from "../../frame/tips.js";
import { tableAddress } from "../tables/page.js";
import { apart, comparison, least, leftOut, pairedReadings, readingTable, updateNetworkDifferences } from "./compare.js";
import { asked as askedCases, distribution } from "./cases.js";
import { curves } from "./curve.js";
import { equipment } from "./equipment.js";
import { added, limits } from "./growth.js";
import { often, sources } from "./loss.js";
import { dashed, swatch } from "./marks.js";
import { over, readKey, same, written } from "./names.js";
import { behind, fileOf, isStudy, planOf } from "./running.js";
import { text } from "./text.js";

const most = 1000;  // The failed elements that one answer can name.
const pause = [700, 5000];  // Least and most, between two questions about a study that is still being read.

/** One level up: from a variant to the study, and from the study to the results. */
export const up = state => state.variant ? { page: "study", state: without(state, "variant") }
  : { page: "results", state: { record: state.record } };

/** What Tables shows for the same choice of the question and the seed. */
export const tableOf = ({ question, failures, seed }) => question || seed
  ? { selection: JSON.stringify({ ...question ? { question, ...failures ? { study: failures } : {} } : {}, ...seed ? { seed_keys: [seed] } : {} }) } : {};

/** While records are read, keep the tab named by the address available. */
export function parts(answer, requested) {
  const available = { overview: true, distribution: answer.question, loss: answer.sources.length || answer.draw_losses || answer.questions.length > 1, growth: answer.bottleneck || answer.extra_capacity, equipment: answer.cost };
  return Object.entries(text.tabs).flatMap(([id, label]) => {
    if (available[id]) return [{ id, label }];
    if (id === requested && answer.progress?.running) return [{ id, label, reading: true }];
    return [];
  });
}

export function mount(host, app) {
  let drawn = null, followed = null, width = 0;  // What the page shows, so that it can be drawn again for another width.
  const after = ({ tab, variant }) => tab === "growth" && variant ? variant : null;  // What the growth is compared with.
  const keyOf = state => JSON.stringify([state.record, state.revision, state.question, state.failures, state.seed, state.baseline, state.versus, state.versus_revision, state.answer_question, state.other_question, state.other_variant, state.failed, after(state)]);
  const asked = state => ({ ...state.question ? { question: state.question, failures: state.failures ?? null } : {}, ...state.seed ? { seed_keys: [state.seed] } : {}, ...state.baseline ? { baseline: readKey(state.baseline) } : {}, ...state.failed === "all" ? { sources: most } : {}, ...after(state) ? { pair: { after: readKey(after(state)) } } : {} });

  const follow = record => { followed = record; app.move({ record }, { replace: true }); };

  /** Opens the study that the server computes, as soon as it has a record. */
  async function current(title, visit) {
    while (true) {
      const { job } = await visit.request("/project");
      if (!isStudy(job)) return;
      const file = fileOf(job, (await visit.request("/results", {})).files);
      if (file) { follow(file.name); return; }
      const running = job.status === "running" || job.status === "cancelling";
      host.replaceChildren(title[0], element("h1", {}, text.current), element("p", { role: "status", "aria-label": text.progress }, running ? text.reading(0, job.rows.length) : job.reason ?? text.noRecord));
      if (!running) return;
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
    const title = [upLink(app, up(without(state, "variant")), text.back), element("h1", {}, state.record ?? text.none)];
    for (const field of ["variant", "baseline"]) {
      if (state[field] === undefined || readKey(state[field])) continue;
      const said = text.badAddress[field];
      drawn = null;
      host.replaceChildren(...title, element("p", { class: "empty", role: "alert" }, said));
      return said;
    }
    const key = keyOf(state), kept = drawn?.key === key && !drawn.answer.other_revision;
    if (kept) draw({ ...drawn, state, title });  // Another tab of the same answer is there at once.
    else if (drawn?.answer.other_revision || (drawn?.state.record === state.record ? drawn?.state.revision !== state.revision : state.record !== followed)) {
      drawn = null;
      host.replaceChildren(...title);
    }
    if (!state.record) { await visit(current(title, visit)); return; }
    const { files } = await visit.request("/results", {});
    if (followPlan(state, files)) return;
    const notice = await visit(recordStatus(visit));
    if (notice?.empty) {
      drawn = null;
      host.replaceChildren(...title, recordNotice(app, notice));
      return;
    }
    // A record without a plan is a study of its own, whatever else was opened before.
    const { id, kind, revision } = visit.record;
    const target = kind === "plan" ? { plan: id, plan_revision: revision } : { record: id, record_revision: revision };
    const query = { ...asked(state), ...target, ...state.answer_question ? { answer_question: state.answer_question } : {} };
    const beside = files.find(one => one.name === state.versus);
    if (state.versus && !beside) app.say(text.lost);
    async function readVariants(body) {
      while (true) {
        try {
          return await visit.request("/screens/variants", body);
        } catch (error) {
          if (error.code !== "record-reading") throw error;
          if (!host.querySelector(".study-reading")) {
            host.prepend(element("p", { class: "note study-reading", role: "status" }, text.readingTab));
          }
          await visit(new Promise(done => { setTimeout(done, pause[0]); }));
        }
      }
    }
    const before = drawn?.state.record === state.record ? null : drawn?.answer;  // The same study, before its plan stood.
    let answer = null, took = 0, waited = false;
    // The other run can take long to read, so the page shows this one first.
    while (!(kept && beside) && (!answer || answer.progress.running)) {
      // An answer takes the place of a record that could be read, so a long one is asked for less often.
      if (answer) {
        waited = true;
        await visit(new Promise(done => { setTimeout(done, Math.min(Math.max(pause[0], 2 * took), pause[1])); }));
      }
      const began = performance.now();
      answer = await visit(readVariants(query));
      took = performance.now() - began;
      if (!behind(before, answer)) draw({ key, state, title, files, answer, waiting: Boolean(beside) });
    }
    if (waited && followPlan(state, (await visit.request("/results", {})).files)) return;
    if (state.tab === "distribution" && drawn.answer.question) draw({ ...drawn, cases: await visit.request("/screens/study", { ...askedCases(state, drawn.answer), ...target }) });
    if (!beside) return;
    const interest = "/screens/network-interest";
    let networkVisit, gone = false;
    function leave() {
      gone = true;
      if (networkVisit) {
        app.request(interest, { leave: networkVisit }, { keepalive: true }).catch(() => {});
        networkVisit = null;
      }
    }
    visit.signal.addEventListener("abort", leave, { once: true });
    globalThis.addEventListener?.("pagehide", leave, { once: true });
    try {
      ({ visit: networkVisit } = await visit.request(interest, {}));
      let revision = state.versus_revision, shown = null;
      while (!gone) {
        const began = performance.now();
        answer = await visit(readVariants({ ...query, other: beside.id, other_revision: revision, other_question: state.other_question, other_variant: state.other_variant, network_visit: networkVisit }));
        if (gone) return;
        if (!revision && answer.other_revision) visit.pin({ versus_revision: answer.other_revision });
        revision = answer.other_revision;
        if (revision) visit.compared = { ...beside, revision };
        const { other, ...rest } = answer;
        const { network_comparison, network_differences, ...readings } = other ?? {};
        const waiting = Boolean(answer.progress.running || answer.other_running);
        const current = JSON.stringify([rest, readings, waiting]);
        if (current === shown) {
          const previous = drawn.answer.other;
          drawn = { ...drawn, answer };
          const line = host.querySelector(".study-network-differences");
          if (line && JSON.stringify([network_comparison, network_differences]) !==
              JSON.stringify([previous?.network_comparison, previous?.network_differences])) {
            updateNetworkDifferences(line, other, state.record, state.versus);
          }
        } else {
          shown = current;
          draw({ ...drawn, key: keyOf(state), answer, waiting });
        }
        if (!waiting && !network_comparison?.pending) break;
        const delay = Math.min(Math.max(pause[0], 2 * (performance.now() - began)), pause[1]);
        await visit(new Promise(done => { setTimeout(done, delay); }));
      }
    } finally {
      leave();
      visit.signal.removeEventListener("abort", leave);
      globalThis.removeEventListener?.("pagehide", leave);
      if (!visit.signal.aborted && drawn?.waiting) draw({ ...drawn, key: keyOf(state), answer: answer ?? drawn.answer, waiting: false });
    }
  }

  function draw(next) {
    drawn = next;
    width = host.clientWidth;
    keepFocus(host, () => host.replaceChildren(...drawnPage(next)));
  }

  function drawnPage({ state, title, files, answer, waiting, cases }) {
    const { variants, progress, run_status: runStatus } = answer, variant = state.variant ? readKey(state.variant) : null;
    const chosen = variants.find(one => variant && same(one.variant, variant)) ?? variants.find(one => one.baseline) ?? variants[0];
    const list = parts(answer, state.tab), tab = chosenTab(list, state), nav = tabs(app, "study", list, { label: text.parts });
    nav.append(element("a", { href: app.href("tables", { record: state.record, ...tableOf(state) }) }, text.tables));
    const runs = variants.flatMap(one => one.rows);
    const counts = Object.entries(text.runStatus).flatMap(([status, label]) => runStatus[status] ? [`${runStatus[status]} ${label}`] : []);
    const said = progress.running ? text.reading(progress.ready, progress.total)
      : [text.finished(runStatus.completed, progress.total), ...counts].join(" · ");
    const view = { overview, loss, growth, distribution: () => [cases ? distribution(cases, variants, { width: roomOf(), every: state.objects === "all", points: answer.point_count > 1 ? answer.point_label : null, move: change => app.move(change), table: query => app.href("tables", tableAddress(state.record, query)) }) : element("p", {}, text.wait)],
      equipment: () => [equipment(answer, { shows: state.shows, choose: shows => app.move({ shows }) })] }[tab];
    const reading = list.find(one => one.id === tab).reading;
    const content = reading ? [element("p", { class: "note", role: "status" }, text.readingTab)] : variants.length ? view() : [];
    return [...title, element("div", { class: "choices" }, element("p", { role: "status", "aria-label": text.progress }, said, waiting && tab === "overview" ? ` · ${text.readingOther}` : ""), ...pickers()),
      answer.load_comparison && answer.load_comparison.status !== "same_total" ? element("p", { class: "warning", role: "note" }, `${text.offered}: ${answer.load_comparison.text}`) : "", nav,
      recordNotices(app, answer.record_notices), ...content];

    function pickers() {
      const base = variants.find(one => one.baseline), baseline = select([...base ? [] : [["", text.noBaseline]], ...variants.map(one => [written(one.variant), one.label])], base ? written(base.variant) : "");
      baseline.addEventListener("change", () => app.move({ baseline: baseline.value }));
      const others = files.filter(one => one.name !== state.record), versus = select([["", text.noVersus], ...others.map(one => [one.name, one.name])], state.versus ?? "");
      versus.addEventListener("change", () => app.move({ versus: versus.value || null, versus_revision: null, other_question: null, other_variant: null }));
      const picker = (name, control, about) => element("label", { class: "picker" }, tip(element("span", {}, name), about), control);
      // A choice stands only on the tabs whose numbers it changes.
      const compares = tab === "overview" && variants.length;
      const { seeds } = answer, seed = select([["", text.everySeed], ...seeds.map(one => [one.key, String(one.value)])], state.seed ?? "");
      seed.addEventListener("change", () => app.move({ seed: seed.value || null }));
      const idOf = one => JSON.stringify([one.question, one.study]), several = one => answer.questions.filter(each => each.question === one.question).length > 1;
      const question = select(answer.questions.map(one => [idOf(one), several(one) ? `${one.question}, ${one.study}` : one.question]), idOf(answer));
      question.addEventListener("change", () => { const [name, failures] = JSON.parse(question.value); app.move({ question: name, failures, kind: null }); });
      return [answer.questions.length > 1 && ["distribution", "loss"].includes(tab) ? picker(text.question, question) : "", seeds.length > 1 ? picker(text.seed, seed) : "", variants.length > 1 && ((compares && answer.metrics.length) || tab === "growth") ? picker(text.baseline, baseline) : "", others.length && compares ? picker(text.versus, versus, text.versusTip) : ""];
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

    function overview() {
      const room = roomOf(), current = answer.descriptive, other = answer.other;
      const every = state.metrics === "all", needed = Math.max(least(variants), Math.floor(room * 0.6));
      const split = room - needed >= 360, table = split ? needed : room;
      const all = button(every ? text.fewer : text.more, () => app.move({ metrics: every ? null : "all" }), { class: "quiet", "data-action": "metrics" });
      const compared = comparison(answer, { wide: least(variants) <= room, chosen, every, choose: one => app.move({ variant: written(one.variant) }) });
      const own = current?.declared ?? Boolean(answer.metrics.length);
      const question = current?.question;
      const controls = !own && current?.questions.length > 1
        ? pick(text.question, current.questions.map(name => [name, name]), question, "answer_question") : "";
      const heading = question && other ? element("h2", {}, text.studyQuestion(state.record, question)) : "";
      const body = own ? [apart(answer, state), compared, all] : [
        element("p", { class: "note" }, text.netlabReadings),
        ...readingTable(current?.descriptions ?? []),
      ];
      const plot = curve(answer.availability, variants, answer.bw_levels, split ? room - table - 32 : room,
        { chosen, overlaid: other?.availability, other: state.versus });
      const parts = element("div", { class: "overview" }, element("div", {}, controls, heading, ...body), plot);
      if (split) parts.style.gridTemplateColumns = `${table}px minmax(0, 1fr)`;
      const differences = element("div", { class: "study-network-differences" });
      if (other) updateNetworkDifferences(differences, other, state.record, state.versus);
      return [other ? differences : "", parts, other ? otherStudy(other, every, room) : "", ...other?.paired.length ? [pairedReadings(other.paired,
        text.studyQuestion(state.record, question), text.studyQuestion(state.versus, other.question))] : [],
        leftOut(answer)];
    }

    function otherStudy(other, every, room) {
      const name = state.versus, variant = state.other_variant;
      const chosenOther = other.variants.find(one => written(one.variant) === variant);
      const controls = element("div", { class: "choices" },
        pick(text.itsQuestion, [["", text.chooseQuestion], ...other.questions.map(question => [question, question])], other.question ?? "", "other_question"),
        other.variants.length > 1 ? pick(text.itsVariant, [["", text.allVariants], ...other.variants.map(one => [written(one.variant), one.label])],
          variant ?? "", "other_variant") : "",
      );
      const unmatched = other.question && !other.matching.includes(other.question);
      const unmatchedVariants = other.question && !unmatched ? [
        ...variants.filter(one => !other.paired_variants.some(each => same(each, one.variant))).map(one => `${state.record} · ${one.label}`),
        ...other.variants.filter(one => !other.paired_variants.some(each => same(each, one.variant))).map(one => `${name} · ${one.label}`),
      ] : [];
      const selected = chosenOther ? [chosenOther] : other.variants;
      const otherMetrics = other.declared_metrics.map(metric => ({
        ...metric, variants: metric.variants.filter(cell => selected.some(one => same(one.variant, cell.variant))),
      }));
      const rowReasons = new Set((other.network_differences ?? []).flatMap(entry => Object.values(entry.network.missing ?? {})));
      return element("section", { class: "other-study" },
        element("h2", {}, other.question ? text.studyQuestion(name, other.question) : name),
        controls,
        other.no_answers ? "" : !other.matching.length ? element("p", { class: "note" }, text.noMatchingQuestion) : unmatched ? element("p", { class: "note" }, text.differentQuestion) : "",
        ...(other.reading_notes ?? []).filter(note => !rowReasons.has(note)).map(note => element("p", { class: "note" }, note)),
        unmatchedVariants.length ? element("p", { class: "note" }, text.unmatchedVariants(unmatchedVariants.join(", "))) : "",
        !other.question ? "" : other.declared
          ? comparison({ ...other, other: null, metrics: otherMetrics, variants: selected },
            { wide: least(selected) <= room, every, chosen: chosenOther, choose: one => app.move({ other_variant: written(one.variant) }) })
          : element("div", {}, element("p", { class: "note" }, other.declared_metrics.length ? text.netlabQuestionReadings : text.netlabReadings),
            ...readingTable(other.descriptions)),
        curve(other.separate_availability, selected, other.bw_levels, room, { chosen: chosenOther, dashedOnly: true }),
      );
    }

    function curve(found, variants, levels, room, { chosen, overlaid, other, dashedOnly = false }) {
      const lines = (values, other) => (values ?? []).map(one => ({ ...one, other, at: variants.findIndex(each => same(each.variant, one.variant)) })).filter(one => one.at >= 0)
        .map(one => ({ ...one, name: variants[one.at].label, chosen: variants[one.at] === chosen }));
      const own = lines(found, dashedOnly), beside = lines(overlaid, true);
      const all = [...own, ...beside];
      if (!all.some(one => one.steps.length)) return "";
      const off = Math.max(...all.map(one => one.error));
      return element("section", { class: "availability" }, element("h2", {}, text.curve.title),
        element("p", { class: "keys" }, ...own.map(one => element("span", {}, swatch(one.at), one.name, over(one.runs))),
          ...beside.map(one => element("span", {}, dashed(), `${other} · ${one.name}`, over(one.runs)))),
        curves(all, levels, Math.max(280, room)), off ? element("p", { class: "note" }, text.curve.off(`${Number((100 * off).toPrecision(2))}%`)) : "");
    }

    function choiceOf(list, one) {
      if (list.length < 2) return "";
      return element("div", { class: "bar-line" }, segmented(text.variant, list.map(each => ({ id: written(each.variant), label: each.label })), written(one.variant), variant => app.move({ variant })));
    }

    function link(ref) {
      const found = runs.find(row => row.revision === ref.record_revision)?.record;
      return found ? app.href("case", { record: found, revision: ref.record_revision, question: ref.question, study: ref.study_index || null, case: ref.case_index, above: app.href("study", state) }) : null;
    }

    function growth() {
      const rest = variants.filter(one => !one.baseline), after = rest.find(one => one.variant_key === answer.extra_capacity?.after_key) ?? rest[0];
      return [limits(answer, ref => link({ ...ref, case_index: null })), added(answer, choiceOf(rest, after))];
    }

    function loss() {
      if (!answer.sources.length && !answer.draw_losses) return [element("p", { class: "note" }, text.loss.noAnswer(answer.question))];
      return [choiceOf(variants, chosen), sources(answer, chosen, link, () => app.move({ failed: "all" })), often(answer)];
    }
  }

  if (globalThis.ResizeObserver) new ResizeObserver(() => { if (drawn && !host.hidden && host.clientWidth !== width) draw(drawn); }).observe(host);
  return { show, up };
}
