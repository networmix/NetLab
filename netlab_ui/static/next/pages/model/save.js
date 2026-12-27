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

/** Saves the text, and resolves when it is saved or the person has gone back. `label` is on the button of a new file. */
export async function save(app, visit, label = text.actions.save) {
  const { draft, files } = app;
  if (draft.id) {
    await draft.save(async content => {
      const inputs = await inputsOf(app, content, draft.id, visit), saved = await visit.request("/save", { id: draft.id, text: content, revision: draft.revision, inputs });
      return { file: draft.file, id: draft.id, revision: saved.revision };
    });
    return;
  }
  if (!files.project.can_create_model) throw new Error(text.save.folder);
  await new Promise(done => {
    const name = input({ value: text.save.first }), sheet = dialog(text.save.title, form("", [field(text.save.name, name)], label, [button(text.cancel, () => sheet.close())], async () => {
      const wanted = name.value.trim();
      if (!/^[^/\\]+\.ya?ml$/.test(wanted)) return text.save.form;
      if (files.project.files.some(one => one.name === wanted)) return text.taken(wanted);
      try { await create(app, wanted, visit); } catch (error) { if (error.name === "AbortError") return null; return error.message; }
      sheet.close();
      return null;
    }), { onClose: done });
    name.focus();
    name.setSelectionRange(0, name.value.lastIndexOf("."));
  });
}
