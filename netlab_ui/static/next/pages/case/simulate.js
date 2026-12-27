// Follows the failure of a case over time: writes the question into the model, saves it and runs it. NetLab says what
// the question is and what it needs. Nothing is written before the person has seen it.
import { button, dialog, element, form } from "../../frame/controls.js";
import { Draft, addedLines } from "../../editing/draft.js";
import { inputsOf } from "../model/inputs.js";
import { save } from "../model/save.js";
import { time } from "../../metrics/values.js";
import { text } from "./text.js";

const words = text.simulate;
/** All that the pages of a failure show. A study keeps what its file asks for. */
const readings = { delivery: true, loads: true, recovery: true };
const settings = { outputs: { loads: true, cost_distribution: true, reference_cost: true }, time_outputs: { ...readings, tables_at: [] } };

/** The text with the changes that NetLab names, and nothing else changed. */
export function written(before, { changes, study }) {
  const draft = new Draft(before);
  for (const { path, value } of changes) draft.put(path, value);
  if (study) for (const [name, value] of Object.entries(readings)) if (!draft.value(["study", "time_outputs", name])) draft.put(["study", "time_outputs", name], value);
  return draft;
}

const said = (value, unit) => typeof value === "number" ? time(value, unit) : String(value);

/** What the run will take from the file, and the lines that it adds there. */
function preview(answer, lines, unsaved) {
  return [
    element("table", { class: "facts", "aria-label": words.times }, element("thead", {}, element("tr", {}, element("th", {}, words.time), element("th", {}, words.of), element("th", { class: "number" }, words.value), element("th", {}, words.from))),
      element("tbody", {}, ...answer.times.map(one => element("tr", {}, element("td", {}, one.label), element("td", {}, one.count > one.targets.length ? words.many(one.count) : one.targets.join(", ")),
        element("td", { class: "number" }, one.value === null ? words.missing : said(one.value, one.unit)), element("td", {}, one.stated ? words.file : words.standard))))),
    lines.length ? element("h3", {}, words.adds) : element("p", {}, words.exists(answer.question)),
    lines.length ? element("pre", { class: "added", tabindex: 0, "aria-label": words.adds }, ...lines.map(one => element("div", {}, element("span", { class: "line" }, String(one.number)), one.text))) : "",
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
  let answer;
  try {
    const inputs = await visit(inputsOf(app, before, id, visit));
    answer = await visit.request("/preview/over-time", { id, revision: draft.revision, text: before, ...inputs, name: source.row, ...ask });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    app.say(error.message, button(words.model, () => app.open("model", { file: draft.file })));
    return;
  }
  const next = written(before, answer), changed = next.file !== before;
  let saved = { file, id, revision: draft.revision };
  const sheet = dialog(title, form("simulate", preview(answer, addedLines(next), unsaved), changed || unsaved ? words.save : words.run, [button(words.cancel, () => sheet.close())], async () => {
    if (app.running) return words.busy;
    // The person has agreed, so the rest goes on also when another page is opened.
    try {
      const inputs = await inputsOf(app, next.file, id, app);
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
  }));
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
