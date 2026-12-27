// Follows the failure of a case over time: writes the question into the model, saves it and runs it. NetLab says what
// the question is and what it needs. Nothing is written before the person has seen it.
import { button, dialog, element, field, form, input } from "../../frame/controls.js";
import { addedLines } from "../../editing/draft.js";
import { inputsOf } from "../model/inputs.js";
import { amount } from "../model/parts.js";
import { save } from "../model/save.js";
import { time } from "../../metrics/values.js";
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
  const { draft, files } = app, file = files.project.inventory.find(one => one.id === source.id);
  if (!file) { app.say(words.noFile); return false; }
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
 * Saves the text that was checked, and runs it with the versions of the other files that the check had. The rest goes on
 * also when another page is opened, but not with another file. Resolves with what stands in the way, or null.
 */
export async function agree(app, { answer: { answer, next, body }, still }, { row, done }) {
  const { draft } = app, { file, id, text: before, changed: unsaved } = draft, { inputs, libraries, results } = body, read = { inputs, libraries, results };
  if (app.running) return { problem: words.busy };
  let saved = { file, id, revision: draft.revision }, late = null;
  const changed = next.file !== before;
  if (changed || unsaved) {
    draft.edit(next.file);
    try {
      saved = await draft.save(async text => ({ file, id, revision: (await app.request("/save", { id, text, revision: saved.revision, ...read })).revision }));
    } catch (error) {
      if (still({ text: next.file })) draft.edit(before);
      return { problem: error.message, code: error.code };
    }
  }
  if (still({ text: next.file, revision: saved.revision })) {
    try {
      await app.run({ [answer.study ? "study" : "model"]: { id, revision: saved.revision, ...read, ...answer.study ? {} : { settings } } },
        { page: "case", row: answer.study ? row : null, state: { question: answer.question } });
    } catch (error) { late = error.message; }
  } else late = words.moved;
  done();
  const told = [...changed || unsaved ? [words.saved(file)] : [], ...late ? [words.idle(late)] : []].join(". ");
  if (told) app.say(told, ...changed ? [button(words.undo, () => undo(app, saved, next.file, before))] : []);
  return null;
}

/** Shows what the question over time adds to the model, and runs it when the person agrees. `title` names the failure. */
export async function simulate(app, { ask, source }, title, visit) {
  if (!await visit(openModel(app, source, visit))) return;
  const { draft } = app, { id, file, text: before, changed: unsaved } = draft;
  let body, first;
  try {
    body = { id, revision: draft.revision, text: before, ...await visit(inputsOf(app, before, id, visit)), name: source.row, ...ask };
    first = await visit.request("/preview/over-time", body);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    app.say(error.message, button(words.model, () => app.open("model", { file })));
    return;
  }
  let since = 0, clock = null, typing = null;
  const shown = element("div", {}), status = element("p", { class: "note check", role: "status" }), boxes = first.required.map(() => input({ inputmode: "decimal" }));
  const proposal = createProposal({ body, first, unsaved, request: app.request, holds: () => ({ ...model(draft), values: boxes.map(box => box.value) }), onChange, onReady: ready });
  const fill = () => proposal.fill(boxes.map(box => amount(box.value)));
  const again = () => { sheet.close(); return simulate(app, { ask, source }, title, visit).catch(error => { if (error.name !== "AbortError") app.say(error.message); }); };
  const sheet = dialog(title, form("simulate", [...first.required.map((one, i) => field(words.required(one.label, one.target), boxes[i], words.unknown, element("span", {}, one.unit))), shown, status],
    words.run, [button(words.cancel, () => sheet.close())], async () => {
      const refused = await proposal.act(mine => agree(app, mine, { row: source.row, done: () => sheet.close() }))();
      if (refused?.code === "conflict") refuse(refused);
      return refused?.code === "conflict" ? null : refused?.problem ?? null;
    }, () => proposal.ready), { onClose: end });
  const send = sheet.querySelector("button[type=submit]");
  for (const box of boxes) box.addEventListener("input", () => { proposal.change(); clearTimeout(typing); typing = setTimeout(fill, 400); });
  visit.signal.addEventListener("abort", () => sheet.close(), { once: true });

  function end() { clearTimeout(typing); clearInterval(clock); proposal.end(); }
  function ready() { send.disabled = !proposal.ready; }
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
    ready();
    send.textContent = next.file !== before || unsaved ? words.save : words.run;
  }
  fill();
}

/**
 * Writes the text from before the question again into the file that was saved: { file, id, revision }. A copy of it, and a
 * text that has changed since, stay as they are.
 */
export async function undo(app, saved, after, before) {
  const { draft } = app, seen = createSeen({ holds: () => model(draft) });
  if (draft.id !== saved.id) { app.say(words.elsewhere(saved.file), button(words.undo, () => undo(app, saved, after, before))); return; }
  if (!seen.take({ id: saved.id, text: after, revision: saved.revision }, before)) { app.say(words.moved); return; }
  await seen.act(async ({ answer: old, still }) => {
    draft.edit(old);
    try { await save(app, app); app.say(words.undone(saved.file)); } catch (error) {
      if (still({ text: old })) draft.edit(after);
      app.say(error.message);
    }
  })();
}
