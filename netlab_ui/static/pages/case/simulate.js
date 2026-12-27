// Follows the failure of a case over time: writes the question into the model, saves it and runs it. NetLab says what
// the question is and what it needs. Nothing is written before the person has seen it.
import { button, dialog, element, form } from "../../frame/controls.js";
import { changedLines, Draft } from "../../editing/draft.js";
import { modelView } from "../../editing/view.js";
import { timesForm } from "../model/times.js";
import { metric } from "../../metrics/metric.js";
import { time, timeAtMost } from "../../metrics/values.js";
import { launchInputVersions } from "../../frame/record.js";
import { createSeen } from "../../frame/seen.js";
import { createProposal, readings } from "./proposal.js";
import { text } from "./text.js";

const words = text.simulate;
const settings = { outputs: { loads: true, cost_distribution: true, reference_cost: true }, time_outputs: { ...readings, tables_at: [] } };

const said = (value, unit) => typeof value === "number" ? time(value, unit) : String(value);

/** What the run will take besides the times of the form, and the lines that differ from the file on `disk`. */
function preview({ answer, next, step }, needs, disk, unsaved) {
  const lines = changedLines(disk, next.file), asked = needs ? [...needs.fields, ...answer.exists ? [] : ["horizon"]] : [];
  const times = (answer.times ?? []).filter(one => !asked.includes(one.field));
  const value = one => one.value === null ? words.missing : said(one.value, one.unit);
  return [
    (step === "checking" || step === "ready") && typeof answer.convergence === "number" ? element("div", { class: "figures" }, metric("convergence", words.upTo(timeAtMost(answer.convergence, answer.times?.[0]?.unit)))) : "",
    !times.length ? "" : element("table", { class: "facts", "aria-label": words.times }, element("thead", {}, element("tr", {}, element("th", {}, words.time), element("th", {}, words.of), element("th", { class: "number" }, words.value), element("th", {}, words.from))),
      element("tbody", {}, ...times.map(one => element("tr", {}, element("td", {}, one.label), element("td", {}, one.count > one.targets.length ? words.many(one.count) : one.targets.join(", ")),
        element("td", { class: "number" }, value(one)), element("td", {}, one.stated ? words.file : words.standard))))),
    lines.length ? element("h3", {}, words.adds) : "",
    lines.length ? element("pre", { class: "added", tabindex: 0, "aria-label": words.adds }, ...lines.map(one => element("div", { class: one.added ? "new" : "old" }, element("span", { class: "line" }, `${one.added ? "+" : "−"} ${one.number}`), one.text))) : "",
    answer.exists ? element("p", {}, words.exists(answer.question)) : "",
    unsaved ? element("p", { class: "note" }, words.unsaved) : "",
  ];
}

/** Opens the model of the record. Resolves to false when the person keeps another draft or there is no such file. */
async function openModel(app, source, visit) {
  const { draft, files } = app, file = files.project.inventory.find(one => one.id === source.id) ?? (source.id && source.name ? source : null);
  if (!file) { app.say(source.problem ?? (source.name ? words.connect(source.name) : words.noFile)); return false; }
  if (draft.changed && draft.file === file.name) return true;
  if (draft.changed) { app.say(words.other(draft.file ?? words.untitled), button(words.model, () => app.open("model", draft.file ? { file: draft.file } : {}))); return false; }
  // The file may have changed since it was read.
  if ((await visit(draft.open(file, file.name, visit))).text === null) { app.say(words.tooLarge); return false; }
  return true;
}

/** What an answer about the open model depends on. */
const model = ({ id, text, revision }) => ({ id, text, revision });
/** Asks again for the same after one of these. After `conflict` a file has changed, and all is read again. */
const passing = ["busy", "cancelled", "timeout"];

/**
 * Writes the text that was checked, if the file has another one, and runs it. `mine` is what `act` of `createSeen` gives.
 * Resolves with what stands in the way before anything is written, or null.
 */
async function agree(app, mine, { row, all, done }) {
  if (app.running) return { problem: words.busy };
  const { draft, files } = app, { signal } = files, { file } = draft, { text: after, study, question } = mine.answer, old = { disk: draft.saved, draft: draft.text };
  let saved = null, late = null;
  if (after !== old.disk) try { saved = await app.save(mine); } catch (error) { return { problem: error.message, code: error.code }; }
  try {
    await app.run(mine, { study, settings: study ? {} : { settings } }, all ? { page: "results", row: study ? row : null, state: { question: all } } : { page: "case", row: study ? row : null, state: { question } });
  } catch (error) { late = ["changed", "left"].includes(error.code) ? error.message : words.idle(error.message); }
  done();
  const told = [...saved ? [words.saved(file)] : [], ...late ? [late] : []].join(". ");
  if (told && !signal.aborted) app.say(told, ...saved ? [button(words.undo, () => undo(app, saved, after, old))] : []);
  return null;
}

/**
 * Shows what the question over time adds to the model, and runs it when the person agrees. Without `causes`, `ask` is about
 * all failures of its question, and the results of that question open in the end. `title` names the failure, and
 * `still()` tells whether the page shows it. A model without the times of a simulation gets the form of times from the
 * page of the model in the same dialog, and `times` asks for it also when only the simulator misses one.
 */
export async function simulate(app, { ask, source, still, started = () => {} }, title, visit, { times = false } = {}) {
  if (!still() || !await visit(openModel(app, source, visit))) return;
  const { draft, files } = app, { signal } = files, { id, file, text: before, saved: disk } = draft, unsaved = before !== disk;
  let body, first, needs = null;
  try {
    const request = { id, revision: draft.revision, text: before, name: source.row, ...ask };
    const record = { id: visit.record.id, revision: visit.record.revision };
    first = await visit.request("/preview/over-time", { ...request, record });
    body = { ...request, ...first.read };
    if (first.missing || times) {
      const drawn = await visit.request("/preview/drawing", { id, revision: draft.revision, text: before, row: first.row, ...first.read }), read = new Draft(before);
      needs = timesForm(read, modelView(drawn, read));
    }
  } catch (error) {
    if (error.name === "AbortError") throw error;
    app.say(error.message, button(words.model, () => app.open("model", { file })));
    return;
  }
  let since = 0, clock = null, counted = null, typing = null, sending = false;
  const opened = JSON.stringify(model(draft)), moved = () => !still() || JSON.stringify(model(draft)) !== opened, over = new AbortController();
  if (body.text !== draft.text || !still()) return;
  const shown = element("div", {}), status = element("p", { class: "note check", role: "status" });
  const proposal = createProposal({ body, first, disk, request: app.request, place: () => over.signal, holds: () => ({ ...model(draft), still: still(), values: needs?.held }), onChange, onReady: () => sheet.querySelector("form").update() });
  /** The times of the form, for a text that has none. A question that the file has keeps its own simulated time. */
  function entered() {
    const { values } = needs;
    if (!values) return null;
    const { follow, ...others } = values;
    return { horizon: follow, write: target => needs.write(target, others) };
  }
  const fill = () => proposal.fill(needs ? entered() : undefined);
  const again = options => { sheet.close(); return simulate(app, { ask, source, still, started }, title, visit, options).catch(error => { if (error.name !== "AbortError") app.say(error.message); }); };
  const sheet = dialog(title, form("simulate", [launchInputVersions(first.input_changes), ...needs ? needs.nodes : [], shown, status],
    words.run, [button(words.cancel, leave)], async () => {
      sending = true;
      const refused = await proposal.act(mine => agree(app, mine, { row: source.row, all: ask.causes ? null : ask.question, done: () => { sheet.close(); if (app.running) started(); } }))();
      sending = false;
      if (refused && (over.signal.aborted || moved())) { leave(); if (!signal.aborted) app.say(refused.problem); return null; }
      if (refused?.code !== "conflict") return refused?.problem ?? null;
      refuse(refused);
      return null;
    }, () => proposal.ready), { onClose: end });
  const send = sheet.querySelector("button[type=submit]");
  for (const one of needs?.controls ?? []) one.addEventListener("input", () => { proposal.change(); clearTimeout(typing); typing = setTimeout(fill, 400); });
  // The dialog is about one failure and one text, and ends for good with them. Its own save changes the text too.
  visit.signal.addEventListener("abort", leave, { once: true, signal: over.signal });
  draft.on(() => { if (!sending && moved()) leave(); }, over.signal);

  /** The dialog closes a moment later, so what it may do ends here. */
  function leave() { over.abort(); sheet.close(); }
  function end() { over.abort(); clearTimeout(typing); clearInterval(clock); proposal.end(); }
  function refuse({ problem, code }) {
    status.replaceChildren(problem, " ", code === "conflict" ? button(words.again, () => again(), { class: "quiet" }) : passing.includes(code) ? button(words.again, fill, { class: "quiet" })
      : button(words.model, () => { sheet.close(); app.open("model", { file }); }, { class: "quiet" }));
    status.classList.add("problem");
  }
  function onChange(state) {
    const { step, next } = state, tell = () => { status.textContent = step === "needed" ? needs.problem : words.steps[step](Math.round((performance.now() - since) / 1000), counted); };
    // The simulator counts the failures that it has passed, which says how long the check still takes.
    const count = async () => { tell(); try { const said = await app.request("/preview/over-time/check/state", {}, { signal: over.signal }); if (proposal.state === state) { counted = said; tell(); } } catch { /* The check itself tells what went wrong. */ } };
    clearInterval(clock);
    if (state.code === "times" && !needs) { again({ times: true }); return; }
    shown.replaceChildren(...preview(state, needs, disk, unsaved));
    if (needs) needs.lines.follow.hidden = Boolean(state.answer.exists);
    [since, counted] = [performance.now(), null];
    if (step === "refused") refuse(state); else { tell(); status.classList.remove("problem"); }
    if (step === "checking") clock = setInterval(count, 1000);
    send.textContent = next.file !== disk ? words.save : words.run;
  }
  fill();
}

/**
 * Gives the file that was saved, { file, id, revision }, the text that it had on disk, and the draft what it had besides.
 * A copy of the file, and a text that has changed since, stay as they are.
 */
export async function undo(app, saved, after, old) {
  const { draft, files } = app, { signal } = files;
  // A run reads its files up to its end.
  if (app.running) { app.say(words.undoing(saved.file)); await app.ended(); }
  if (signal.aborted) return;
  const { id, file, revision } = saved, again = button(words.undo, () => undo(app, saved, after, old)), seen = createSeen({ holds: () => model(draft), place: () => signal }), asked = { id, text: after, revision };
  if (draft.id !== id) { app.say(words.elsewhere(file), again); return; }
  // The text was the file itself, so it goes back without a check.
  if (!seen.take(asked, { text: old.disk, read: null })) { app.say(words.moved); return; }
  try {
    await seen.act(mine => app.save(mine))();
    if (signal.aborted) return;
    if (draft.id === id && draft.text === old.disk) draft.edit(old.draft);
    app.say(words.undone(file));
  } catch (error) { if (!signal.aborted) app.say(error.message, ...[...passing, "running"].includes(error.code) ? [again] : []); }
}
