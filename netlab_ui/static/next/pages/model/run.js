// Runs the open model. It is saved first, so that the results belong to a file.
import { inputsOf, save } from "./save.js";
import { text } from "./text.js";

/** Why the model cannot run now, or null. */
export const missing = ({ valid, questions }) => !valid ? text.run.mend : questions.length ? null : text.run.ask;

/** `checked()` waits for NetLab and gives { valid, questions, study } of the present text. */
export async function run(app, checked, visit) {
  const { draft } = app, now = await visit(checked()), problem = missing(now);
  if (problem) { app.say(problem); return; }
  if (draft.changed || !draft.id) await save(app, visit, text.run.save);
  if (draft.changed || !draft.id) return;
  // A new file has an address of its own, and this visit ended with the old one. The person still wants the run.
  const inputs = await inputsOf(app, draft.text, draft.id, app);
  await app.run({ [now.study ? "study" : "model"]: { id: draft.id, revision: draft.revision, inputs } });
}
