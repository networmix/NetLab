// Saves the open model. A new one asks for its name.
import { button, dialog, field, form, input } from "../../frame/controls.js";
import { filesNamed } from "./check.js";
import { text } from "./text.js";

/** The files that a text names, with the versions that the server has read. */
export async function inputsOf(app, content, own, visit) {
  const found = [];
  for (const one of filesNamed(content, app.files.beside(app.draft.file), own)) {
    const { revision } = await visit.request("/input", { id: one.id });
    found.push({ id: one.id, revision });
  }
  return found;
}

async function create(app, name, visit) {
  const { new_model_prefix } = app.files.project;
  await app.draft.save(async content => {
    const saved = await visit.request("/save", { name, text: content, new_model_prefix });
    await app.files.refresh(visit);
    return { file: app.files.pathOf(saved), id: saved.id, revision: saved.revision };
  });
  app.move({ file: app.draft.file }, { replace: true });
}

/** Asks for the name of a new file. Resolves when it is saved or the person has gone back. */
function name(app, visit, { title, label, first }) {
  const { files } = app;
  if (!files.project.can_create_model) throw new Error(text.save.folder);
  return new Promise(done => {
    const box = input({ value: first }), sheet = dialog(title, form("", [field(text.save.name, box)], label, [button(text.cancel, () => sheet.close())], async () => {
      const wanted = box.value.trim();
      if (!/^[^/\\]+\.ya?ml$/.test(wanted)) return text.save.form;
      if (files.project.files.some(one => one.name === wanted)) return text.taken(wanted);
      try { await create(app, wanted, visit); } catch (error) { if (error.name === "AbortError") return null; return error.message; }
      sheet.close();
      return null;
    }), { onClose: done });
    box.focus();
    box.setSelectionRange(0, box.value.lastIndexOf("."));
  });
}

/** Saves the text into its own file, and resolves with { file, id, revision } when it is saved, or with nothing when a new one has its name or the person has gone back. `label` is on the button of a new file. */
export async function save(app, visit, label = text.actions.save) {
  const { draft } = app;
  // Another file can be open by the time the server answers.
  const { file, id, revision } = draft;
  if (!id) { await name(app, visit, { title: text.save.title, label, first: text.save.first }); return null; }
  return draft.save(async content => {
    const inputs = await inputsOf(app, content, id, visit), saved = await visit.request("/save", { id, text: content, revision, inputs });
    return { file, id, revision: saved.revision };
  });
}

/** Keeps the present file and goes on in a new one beside it, because the files that a model names are there. */
export async function saveCopy(app, visit) {
  const { draft, files } = app;
  await files.openFolder(draft.file, visit);
  const stem = draft.file.split("/").at(-1).replace(/\.[^.]+$/, ""), taken = new Set(files.project.files.map(one => one.name));
  let n = 2;
  while (taken.has(`${stem}-${n}.yaml`)) n += 1;
  await name(app, visit, { title: text.save.copy, label: text.actions.save, first: `${stem}-${n}.yaml` });
}
