// Follows the failure of a case over time: writes the question into the model, saves it and runs it. NetLab says what
// the question is and what it needs. Nothing is written before the person has seen it.
import { button, dialog, element, field, form, input } from "../../frame/controls.js";
import { addedLines } from "../../editing/draft.js";
import { amount } from "../model/parts.js";
import { time } from "../../metrics/values.js";
import { launchInputVersions } from "../../frame/record.js";
import { createSeen } from "../../frame/seen.js";
import { createProposal, readings } from "./proposal.js";
import { text } from "./text.js";

const words = text.simulate;
const settings = { outputs: { loads: true, cost_distribution: true, reference_cost: true }, time_outputs: { ...readings, tables_at: [] } };

const said = (value, unit) => typeof value === "number" ? time(value, unit) : String(value);

/** What the run will take from the file, and the lines that it adds there. A value that waits for the person is empty. */
function preview({ answer, next }, unsaved) {
  const lines = addedLines(next), open = answer.required.length > 0;
  const value = one => open && one.field === "horizon" && !one.stated ? words.later : one.value === null ? words.missing : said(one.value, one.unit);
  return [
    element("table", { class: "facts", "aria-label": words.times }, element("thead", {}, element("tr", {}, element("th", {}, words.time), element("th", {}, words.of), element("th", { class: "number" }, words.value), element("th", {}, words.from))),
      element("tbody", {}, ...answer.times.filter(one => !one.required).map(one => element("tr", {}, element("td", {}, one.label), element("td", {}, one.count > one.targets.length ? words.many(one.count) : one.targets.join(", ")),
        element("td", { class: "number" }, value(one)), element("td", {}, one.stated ? words.file : words.standard))))),
    lines.length ? element("h3", {}, words.adds) : "",
    lines.length ? element("pre", { class: "added", tabindex: 0, "aria-label": words.adds }, ...lines.map(one => element("div", {}, element("span", { class: "line" }, String(one.number)), one.text))) : "",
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
async function agree(app, mine, { row, done }) {
  if (app.running) return { problem: words.busy };
  const { draft } = app, { file } = draft, { text: after, study, question } = mine.answer, old = { disk: draft.saved, draft: draft.text };
  let saved = null, late = null;
  if (after !== old.disk) try { saved = await app.save(mine); } catch (error) { return { problem: error.message, code: error.code }; }
  try {
    await app.run(mine, { study, settings: study ? {} : { settings } }, { page: "case", row: study ? row : null, state: { question } });
  } catch (error) { late = ["changed", "left"].includes(error.code) ? error.message : words.idle(error.message); }
  done();
  const told = [...saved ? [words.saved(file)] : [], ...late ? [late] : []].join(". ");
  if (told) app.say(told, ...saved ? [button(words.undo, () => undo(app, saved, after, old))] : []);
  return null;
}

/**
 * Shows what the question over time adds to the model, and runs it when the person agrees. `title` names the failure, and
 * `still()` tells whether the page shows it.
 */
export async function simulate(app, { ask, source, still }, title, visit) {
  if (!still() || !await visit(openModel(app, source, visit))) return;
  const { draft } = app, { id, file, text: before, saved: disk } = draft, unsaved = before !== disk;
  let body, first;
  try {
    const request = { id, revision: draft.revision, text: before, name: source.row, ...ask };
    const record = { id: visit.record.id, revision: visit.record.revision };
    first = await visit.request("/preview/over-time", { ...request, record });
    body = { ...request, ...first.read };
  } catch (error) {
    if (error.name === "AbortError") throw error;
    app.say(error.message, button(words.model, () => app.open("model", { file })));
    return;
  }
  let since = 0, clock = null, typing = null, sending = false;
  const opened = JSON.stringify(model(draft)), moved = () => !still() || JSON.stringify(model(draft)) !== opened, over = new AbortController();
  if (body.text !== draft.text || !still()) return;
  const shown = element("div", {}), status = element("p", { class: "note check", role: "status" }), boxes = first.required.map(() => input({ inputmode: "decimal" }));
  const proposal = createProposal({ body, first, disk, request: app.request, place: () => over.signal, holds: () => ({ ...model(draft), still: still(), values: boxes.map(box => box.value) }), onChange, onReady: () => sheet.querySelector("form").update() });
  const fill = () => proposal.fill(boxes.map(box => amount(box.value)));
  const again = () => { sheet.close(); return simulate(app, { ask, source, still }, title, visit).catch(error => { if (error.name !== "AbortError") app.say(error.message); }); };
  const sheet = dialog(title, form("simulate", [launchInputVersions(first.input_changes), ...first.required.map((one, i) => field(words.required(one.label, one.target), boxes[i], words.unknown, element("span", {}, one.unit))), shown, status],
    words.run, [button(words.cancel, leave)], async () => {
      sending = true;
      const refused = await proposal.act(mine => agree(app, mine, { row: source.row, done: () => sheet.close() }))();
      sending = false;
      if (refused && (over.signal.aborted || moved())) { leave(); app.say(refused.problem); return null; }  // Its dialog is over.
      if (refused?.code !== "conflict") return refused?.problem ?? null;
      refuse(refused);
      return null;
    }, () => proposal.ready), { onClose: end });
  const send = sheet.querySelector("button[type=submit]");
  for (const box of boxes) box.addEventListener("input", () => { proposal.change(); clearTimeout(typing); typing = setTimeout(fill, 400); });
  // The dialog is about one failure and one text, and ends for good with them. Its own save changes the text too.
  visit.signal.addEventListener("abort", leave, { once: true, signal: over.signal });
  draft.on(() => { if (!sending && moved()) leave(); }, over.signal);

  /** The dialog closes a moment later, so what it may do ends here. */
  function leave() { over.abort(); sheet.close(); }
  function end() { over.abort(); clearTimeout(typing); clearInterval(clock); proposal.end(); }
  function refuse({ problem, code }) {
    status.replaceChildren(problem, " ", code === "conflict" ? button(words.again, again, { class: "quiet" }) : passing.includes(code) ? button(words.again, fill, { class: "quiet" })
      : button(words.model, () => { sheet.close(); app.open("model", { file }); }, { class: "quiet" }));
    status.classList.add("problem");
  }
  function onChange(state) {
    const { step, next } = state, tell = () => { status.textContent = words.steps[step](Math.round((performance.now() - since) / 1000)); };
    shown.replaceChildren(...preview(state, unsaved));
    clearInterval(clock);
    since = performance.now();
    if (step === "refused") refuse(state); else { tell(); status.classList.remove("problem"); }
    if (step === "checking") clock = setInterval(tell, 1000);
    send.textContent = next.file !== disk ? words.save : words.run;
  }
  fill();
}

/**
 * Gives the file that was saved, { file, id, revision }, the text that it had on disk, and the draft what it had besides.
 * A copy of the file, and a text that has changed since, stay as they are.
 */
export async function undo(app, saved, after, old) {
  const { draft } = app, { id, file, revision } = saved, seen = createSeen({ holds: () => model(draft) }), asked = { id, text: after, revision };
  if (draft.id !== id) { app.say(words.elsewhere(file), button(words.undo, () => undo(app, saved, after, old))); return; }
  // The text was the file itself, so it goes back without a check.
  if (!seen.take(asked, { text: old.disk, read: null })) { app.say(words.moved); return; }
  try {
    await seen.act(mine => app.save(mine))();
    if (draft.id === id && draft.text === old.disk) draft.edit(old.draft);
    app.say(words.undone(file));
  } catch (error) { app.say(error.message); }
}
