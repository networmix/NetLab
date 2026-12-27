// Follows the failure of a case over time: writes the question into the model, saves it and runs it. NetLab says what
// the question is and what it needs. Nothing is written before the person has seen it.
import { button, dialog, element, field, form, input } from "../../frame/controls.js";
import { addedLines } from "../../editing/draft.js";
import { inputsOf } from "../model/inputs.js";
import { amount } from "../model/parts.js";
import { save } from "../model/save.js";
import { time } from "../../metrics/values.js";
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

/** Shows what the question over time adds to the model, and runs it when the person agrees. `title` names the failure. */
export async function simulate(app, { ask, source }, title, visit) {
  if (!await visit(openModel(app, source, visit))) return;
  const { draft } = app, { id, file, text: before, changed: unsaved } = draft;
  let body, first, inputs;
  try {
    inputs = await visit(inputsOf(app, before, id, visit));
    body = { id, revision: draft.revision, text: before, ...inputs, name: source.row, ...ask };
    first = await visit.request("/preview/over-time", body);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    app.say(error.message, button(words.model, () => app.open("model", { file: draft.file })));
    return;
  }
  let saved = { file, id, revision: draft.revision }, since = 0, clock = null, typing = null;
  const shown = element("div", {}), status = element("p", { class: "note check", role: "status" }), boxes = first.required.map(() => input({ inputmode: "decimal" }));
  const proposal = createProposal({ body, first, unsaved, request: app.request, onChange });
  const fill = () => proposal.fill(boxes.map(box => amount(box.value)));
  const sheet = dialog(title, form("simulate", [...first.required.map((one, i) => field(words.required(one.label, one.target), boxes[i], words.unknown, element("span", {}, one.unit))), shown, status],
    words.run, [button(words.cancel, () => sheet.close())], async () => {
      const { step, answer, next } = proposal.state;
      if (step !== "ready") return null;
      if (app.running) return words.busy;
      const changed = next.file !== before;
      // The person has agreed, so the rest goes on also when another page is opened.
      try {
        // The files that the text names have the versions of the check, or the server refuses the run.
        if (draft.id !== id || draft.text !== before) return words.moved;
        draft.edit(next.file);
        if (draft.changed) saved = await save(app, app);
        await app.run({ [answer.study ? "study" : "model"]: { id, revision: saved.revision, ...inputs, ...answer.study ? {} : { settings } } },
          { page: "case", row: answer.study ? source.row : null, state: { question: answer.question } });
      } catch (error) {
        if (draft.id === id && draft.changed && draft.text === next.file) draft.edit(before);
        return error.message;
      }
      sheet.close();
      if (changed) app.say(words.saved(file), button(words.undo, () => undo(app, saved, next.file, before)));
      return null;
    }), { onClose: end });
  const send = sheet.querySelector("button[type=submit]");
  for (const box of boxes) box.addEventListener("input", () => { proposal.change(); clearTimeout(typing); typing = setTimeout(fill, 400); });
  visit.signal.addEventListener("abort", () => sheet.close(), { once: true });

  function end() { clearTimeout(typing); clearInterval(clock); proposal.end(); }
  function onChange(state) {
    const { step, next, problem, again } = state, tell = () => { status.textContent = words.steps[step](Math.round((performance.now() - since) / 1000)); };
    shown.replaceChildren(...preview(state, unsaved));
    clearInterval(clock);
    since = performance.now();
    if (step === "refused") status.replaceChildren(problem, " ", again ? button(words.again, fill, { class: "quiet" }) : button(words.model, () => { sheet.close(); app.open("model", { file }); }, { class: "quiet" })); else tell();
    if (step === "checking") clock = setInterval(tell, 1000);
    status.classList.toggle("problem", step === "refused");
    send.disabled = step !== "ready";
    send.textContent = next.file !== before || unsaved ? words.save : words.run;
  }
  fill();
}

/**
 * Writes the text from before the question again into the file that was saved: { file, id, revision }. A copy of it, and a
 * text that has changed since, stay as they are.
 */
export async function undo(app, saved, after, before) {
  const { draft } = app, again = () => undo(app, saved, after, before);
  if (draft.id !== saved.id) { app.say(words.elsewhere(saved.file), button(words.undo, again)); return; }
  if (draft.revision !== saved.revision || draft.text !== after) { app.say(words.moved); return; }
  draft.edit(before);
  try { await save(app, app); app.say(words.undone(saved.file)); } catch (error) {
    if (draft.id === saved.id && draft.text === before) draft.edit(after);
    app.say(error.message);
  }
}
