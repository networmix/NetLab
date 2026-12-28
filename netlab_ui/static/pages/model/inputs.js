// The files that the open model is read with: those that its text names, and the libraries and results that a person
// chose for it. The choice stands in the address, as names in the folder of the model.
import { button, dialog, element, form } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { text } from "./text.js";

const words = text.inputs;
const split = said => (said ? said.split(",") : []).map(decodeURIComponent);
const joined = names => names.map(encodeURIComponent).join(",") || null;

/** The chosen files of an address: { libraries, results }. */
export const chosenFiles = state => ({ libraries: split(state.libraries), results: split(state.results) });

/** Restore the recorded file selections that can still be opened beside the draft. */
export function chosenFileAddress(read, files) {
  const available = new Map(files.map(one => [one.id, one.name]));
  return Object.fromEntries(["libraries", "results"].map(role => [
    role, joined((read?.[role] ?? []).flatMap(id => available.has(id) ? [available.get(id)] : [])),
  ]));
}

/** The files beside the model that a text names, such as the map of a recipe. */
export function filesNamed(text, files, own) {
  const words = new Set(text.match(/[^\s'"[\]{},]+/g) ?? []);
  return files.filter(one => ["model", "input"].includes(one.kind) && one.id !== own && (one.declared || words.has(one.name)));
}

/** All files that a text is read with, in the versions that they have now: { inputs, libraries, results }. */
export async function readWith(request, { text: content, files, id, chosen }) {
  const versions = new Map(), pick = name => {
    const found = files.find(one => one.name === name && one.kind === "model");
    if (!found) throw new Error(words.gone(name));
    return found;
  };
  const version = async one => {
    if (!versions.has(one.id)) versions.set(one.id, request("/input", { id: one.id }));
    return { id: one.id, revision: (await versions.get(one.id)).revision };
  };
  const all = { inputs: filesNamed(content, files, id), libraries: chosen.libraries.map(pick), results: chosen.results.map(pick) }, read = {};
  for (const [role, list] of Object.entries(all)) {
    read[role] = [];
    for (const one of list) read[role].push(await version(one));
  }
  return read;
}

/** The same for the text that is open. */
export const inputsOf = (app, content, own, visit) =>
  readWith(visit.request, { text: content, files: app.files.beside(app.draft.file), id: own, chosen: chosenFiles(app.state) });

/** Asks which models beside the open one it is read with. */
export function chooseFiles(app) {
  if (app.files.project.launch_file) {
    const sheet = dialog(words.title, element("div", {},
      element("p", {}, tip(element("span", {}, words.openFolder), words.openFolderTip)),
      element("div", { class: "buttons" }, button(text.close, () => sheet.close()))));
    return;
  }
  const { draft, files } = app, now = chosenFiles(app.state), models = files.beside(draft.file).filter(one => one.kind === "model" && one.id !== draft.id);
  const boxes = Object.fromEntries(["libraries", "results"].map(role => [role, models.map(({ name }) => {
    const node = element("input", { type: "checkbox", checked: now[role].includes(name) ? "" : null });
    return { name, node, row: element("label", { class: "choice" }, node, name) };
  })]));
  const sheet = dialog(words.title, form("model", !models.length ? [element("p", {}, tip(element("span", {}, words.none), words.noneTip))] : Object.entries(boxes).map(([role, all]) =>
    element("fieldset", {}, element("legend", {}, tip(element("span", {}, words[role]), words.tips[role])), element("div", { class: "menu-list" }, ...all.map(one => one.row)))),
  text.use, [button(text.cancel, () => sheet.close())], () => {
    const picked = role => joined(boxes[role].filter(one => one.node.checked).map(one => one.name));
    sheet.close();
    app.move({ libraries: picked("libraries"), results: picked("results") }, { replace: true });
    return null;
  }));
}
