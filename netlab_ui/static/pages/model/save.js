// Saves the open model. A new one asks for its name. `mine` is what an action gets from `seen.act`.
import { button, dialog, field, form, input } from "../../frame/controls.js";
import { text } from "./text.js";

/** Asks for the name of a new file. Resolves with it when it is saved, or with null when the person has gone back. */
function name(app, mine, visit, { title, label, first }) {
  const { files } = app, { signal } = files;
  if (!files.project.can_create_model) throw new Error(text.save.folder);
  const place = new AbortController();
  let saved = null;
  return new Promise(done => {
    const box = input({ value: first }), sheet = dialog(title, form("", [field(text.save.name, box)], label, [button(text.cancel, () => sheet.close())], async () => {
      const entered = box.value.trim();
      const wanted = /\.ya?ml$/.test(entered) ? entered : `${entered}.yaml`;
      if (!/^[^/\\]+\.ya?ml$/.test(wanted)) return text.save.form;
      if (files.project.files.some(one => one.name === wanted)) return text.taken(wanted);
      let made;
      try { made = await app.save(mine, { name: wanted, place: place.signal }); } catch (error) { return error.message; }
      if (signal.aborted) return null;
      // The file was made although the person has closed the dialog, and the open one stays open.
      if (place.signal.aborted) { app.say(text.run.saved(made.file)); return null; }
      saved = made;
      if (!visit.signal.aborted) app.move({ file: saved.file }, { replace: true });
      sheet.close();
      return null;
    }), { onClose: () => { place.abort(); done(saved); } });
    box.focus();
    box.setSelectionRange(0, box.value.lastIndexOf("."));
  });
}

/** Saves the text on the page, or the checked one before a run. Resolves with the file, or with null when the person has gone back. `label` is on the button of a new file. */
export const save = (app, mine, visit, label = text.actions.save) =>
  app.draft.id ? app.save(mine) : name(app, mine, visit, { title: text.save.title, label, first: text.save.first });

/** Keeps the present file and goes on in a new one beside it, because the files that a model names are there. */
export async function saveCopy(app, mine, visit) {
  const { draft, files } = app;
  await files.openFolder(draft.file, visit);
  const stem = draft.file.split("/").at(-1).replace(/\.[^.]+$/, ""), taken = new Set(files.project.files.map(one => one.name));
  let n = 2;
  while (taken.has(`${stem}-${n}.yaml`)) n += 1;
  await name(app, mine, visit, { title: text.save.copy, label: text.actions.save, first: `${stem}-${n}.yaml` });
}
