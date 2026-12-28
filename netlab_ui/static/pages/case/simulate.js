// Follows the failure of a case over time: writes the question into the model, saves it and runs it. NetLab says what
// the question is and what it needs. Nothing is written before the person has seen it.
import { button, changePreview, element, form, sidePanel } from "../../frame/controls.js";
import { changedLines, Draft } from "../../editing/draft.js";
import { modelView } from "../../editing/view.js";
import { changeRows } from "../model/besides.js";
import { timesForm } from "../model/times.js";
import { metric } from "../../metrics/metric.js";
import { greatest } from "../../metrics/reading.js";
import { time } from "../../metrics/values.js";
import { launchInputVersions } from "../../frame/record.js";
import { tip } from "../../frame/tips.js";
import { createSeen } from "../../frame/seen.js";
import { note } from "./panels.js";
import { createProposal, readings } from "./proposal.js";
import { text } from "./text.js";

const words = text.simulate;
const few = 3;  // So many places are named in a row.
const settings = { outputs: { loads: true, cost_distribution: true, reference_cost: true }, time_outputs: { ...readings, tables_at: [] } };

/** A time that the form does not ask for, as a row of the same form. What is not of the question alone names its places. `unsaved` tells that the draft has changes. */
function timeRow({ field, label, value, unit, stated, targets, count }, question, unsaved) {
  const where = count === 1 && targets[0] === question ? null : count > few ? words.many(count) : targets.join(", ");
  return element("div", { class: "time-row" }, element("span", { title: where && targets.join(", ") }, label, element("small", {}, !stated ? words.standard : unsaved ? tip(element("span", {}, words.draft), words.draftTip) : words.file, where ? ` · ${where}` : "")),
    element("output", {}, value === null ? words.missing : typeof value === "number" ? time(value) : String(value)), element("span", {}, typeof value === "number" ? unit : ""), element("code", {}, field));
}

/** What the run will take besides the times of the form, and the lines that differ from the file on `disk`. */
function preview({ answer, next, step }, needs, disk, before, open) {
  const unsaved = before !== disk, lines = changedLines(disk, next.file), asked = needs ? [...needs.fields, ...answer.exists ? [] : ["horizon"]] : [];
  const times = (answer.times ?? []).filter(one => !asked.includes(one.field));
  const [heading, ...list] = changePreview(words.adds, lines, changeRows({ open, disk, draft: before, next: next.file, ...needs?.changes }));
  return [
    times.length ? element("div", { role: "group", "aria-label": words.times }, ...times.map(one => timeRow(one, answer.question, unsaved))) : "",
    (step === "checking" || step === "ready") && typeof answer.convergence === "number" ? element("div", { class: "figures" }, metric("convergence", greatest(time(answer.convergence, answer.times?.[0]?.unit), answer.convergence))) : "",
    ...heading ? [tip(heading, unsaved ? words.unsaved : null), ...list] : [],
    answer.exists ? note(words.exists(answer.question), words.existsTip) : "",
  ];
}

/** Opens the model of the record. Resolves to false when the person keeps another draft or there is no such file. */
async function openModel(app, source, visit) {
  const { draft, files } = app, file = files.project.inventory.find(one => one.id === source.id) ?? (source.id && source.name ? source : null);
  if (!file) { app.say(source.problem ?? words.noModel(source.name)); return false; }
  if (draft.changed && draft.file === file.name) return true;
  if (draft.changed) { app.say(words.other(draft.file ?? words.untitled), button(words.model, () => app.open("model", draft.file ? { file: draft.file } : {}))); return false; }
  // The page has said that this model has no errors, and that holds while the file is the same.
  if (draft.id === file.id && draft.size === null && draft.revision === (await visit.request("/input", { id: file.id })).revision) return true;
  if ((await visit(draft.open(file, file.name, visit))).text === null) { app.say(words.tooLarge); return false; }
  return true;
}

/** What an answer about the open model depends on. */
const model = ({ id, text, revision }) => ({ id, text, revision });
/** Asks again for the same after one of these. After `conflict` a file has changed, and all is read again. */
const passing = ["cancelled", "timeout"];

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
 * all failures of its question, and the results of that question open in the end. `title` names the failure, `equal` counts
 * the failures that leave the same network when it is one of several, and `still()` tells whether the page shows it. A model
 * without the times of a simulation gets the form of times from the page of the model in the same panel, and `times` asks
 * for it also when only the simulator misses one. `typed` is what the person has entered in a form that this one replaces,
 * and `instead` closes that one when this one can open, or tells that it is gone.
 */
export async function simulate(app, { ask, source, still, started = () => {}, equal = 0 }, title, visit, { times = false, typed = null, instead = () => true } = {}) {
  if (!still() || !await visit(openModel(app, source, visit))) return;
  const { draft, files } = app, { signal } = files, { id, file, text: before, saved: disk } = draft;
  const open = new Set();
  let body, first, needs = null;
  try {
    const request = { id, revision: draft.revision, text: before, name: source.row, ...ask };
    const record = { id: visit.record.id, revision: visit.record.revision };
    first = await visit.request("/preview/over-time", { ...request, record });
    body = { ...request, ...first.read };
    if (first.missing || times) {
      const drawn = await visit.request("/preview/drawing", { id, revision: draft.revision, text: before, row: first.row, ...first.read }), read = new Draft(before);
      needs = timesForm(read, modelView(drawn, read), typed, { unsaved: before !== disk });
    }
  } catch (error) {
    if (error.name === "AbortError") throw error;
    app.say(error.message, button(words.model, () => app.open("model", { file })));
    return;
  }
  let since = 0, clock = null, counted = null, typing = null, sending = false, renewing = false, refusal = { problem: words.outdated, code: "conflict" };
  const opened = JSON.stringify(model(draft)), moved = () => !still() || JSON.stringify(model(draft)) !== opened, over = new AbortController();
  if (body.text !== draft.text || !still()) return;
  const shown = element("div", {}), lost = element("p", { class: "note", role: "status", hidden: "" }), status = element("p", { class: "note check", role: "status" });
  const proposal = createProposal({ body, first, disk, request: app.request, place: () => over.signal, holds: () => ({ ...model(draft), still: still(), values: needs?.held }), onChange, onReady: () => sheet.querySelector("form").update() });
  /** The times of the form, for a text that has none. A question that the file has keeps its own simulated time. */
  function entered() {
    const { values } = needs;
    if (!values) return null;
    const { follow, ...others } = values;
    return { horizon: follow, write: target => needs.write(target, others) };
  }
  const fill = () => proposal.fill(needs ? entered() : undefined);
  /** Opens the form about the model as it is now. This one stays with all that was typed until the other can open. */
  async function again(options = {}) {
    if (renewing) return;
    renewing = true;
    const kept = needs?.typed ?? typed;
    status.textContent = words.steps.asking();
    try {
      await simulate(app, { ask, source, still, started, equal }, title, visit, { times: Boolean(kept?.changed.length), ...options, typed: kept, instead: () => !over.signal.aborted && (leave(), true) });
    } catch (error) { if (error.name !== "AbortError") app.say(error.message); }
    renewing = false;
    if (over.signal.aborted) return;
    if (!still()) leave(); else if (moved()) outdated(); else refuse(refusal);
  }
  if (!instead()) return;
  const sheet = sidePanel(title, form("simulate", [equal ? note(words.one(equal), words.oneTip) : "", launchInputVersions(first.input_changes), lost, ...needs ? needs.nodes : [], shown, status],
    words.run, [button(words.cancel, leave)], async () => {
      sending = true;
      const refused = await proposal.act(mine => agree(app, mine, { row: source.row, all: ask.causes ? null : ask.question, done: () => { sheet.close(); if (app.running) started(); } }))();
      sending = false;
      if (refused && (over.signal.aborted || moved())) { leave(); if (!signal.aborted) app.say(refused.problem); return null; }
      if (refused?.code !== "conflict") return refused?.problem ?? null;
      refuse(refused);
      return null;
    }, () => proposal.ready), { onClose: end, close: words.close });
  const send = sheet.querySelector("button[type=submit]");
  for (const one of needs?.controls ?? []) one.addEventListener("input", () => { proposal.change(); clearTimeout(typing); typing = setTimeout(fill, 400); });
  // The panel is about one failure and one text, and ends for good with them. Its own save changes the text too.
  visit.signal.addEventListener("abort", leave, { once: true, signal: over.signal });
  draft.on(() => {
    if (sending || !moved()) return;
    if (still() && draft.id === id && !draft.changed) outdated(); else leave();
  }, over.signal);

  /** The file was read again with another text, so nothing here holds. The person can ask for the same with the new one. */
  function outdated() {
    clearTimeout(typing);
    clearInterval(clock);
    proposal.end();
    shown.replaceChildren();
    for (const one of needs?.controls ?? []) one.disabled = true;
    refuse({ problem: words.outdated, code: "conflict" });
    sheet.querySelector("form").update();
  }

  /** The panel closes a moment later, so what it may do ends here. */
  function leave() { over.abort(); sheet.close(); }
  function end() { over.abort(); clearTimeout(typing); clearInterval(clock); proposal.end(); }
  function refuse({ problem, code }) {
    refusal = { problem, code };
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
    shown.replaceChildren(...preview(state, needs, disk, before, open));
    if (needs) needs.lines.follow.hidden = Boolean(state.answer.exists);
    // A question that the file has keeps its own simulated time.
    const names = [...needs?.dropped ?? [], ...needs && state.answer.exists ? needs.typed.changed.filter(one => one.name === "follow").map(one => `${one.label}: ${one.value} ${needs.typed.unit}`) : []];
    lost.hidden = !names.length;
    lost.replaceChildren(names.length ? tip(element("span", {}, words.dropped(names.join(", "))), words.droppedTip) : "");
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
