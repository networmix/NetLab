// What the open text changes in the model of its saved file, as NetLab compares them.
import { button, dialog, element, focusOn } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { flow } from "../../editing/yaml.js";
import { tupleKey } from "../../identity.js";
import { inputsOf } from "./inputs.js";
import { text } from "./text.js";

const words = text.changes;
const shown = value => value === null ? words.unset : typeof value === "string" ? value : flow(value);

/** One change in words. `label(kind, field)` is the name of a field on the page. */
export function sentence({ kind, address, status, field, before, after }, label) {
  const of = `${words.kinds[kind] ?? text.words(kind)} ${address}`.trim();
  return status !== "changed" ? `${of} ${words.said[status]}` : `${of}${field ? `, ${label(kind, field)}` : ""}: ${words.from(shown(before), shown(after))}`;
}

/** Shows the whole set of changes made by the latest accepted edit. */
export function showEditTotals(readings, trigger) {
  const sheet = dialog(text.status.editTotals, element("div", {},
    element("ul", { class: "change-list", tabindex: 0 }, ...readings.map(([, value]) => element("li", {}, value))),
    element("div", { class: "buttons" }, button(text.close, () => sheet.close()))),
  { onClose: () => focusOn(trigger) });
}

/** Warnings can share a line when they name the same place in the model. */
export function warningLines(warnings, own) {
  return [...Map.groupBy(warnings, one => one.message)].flatMap(([message, same]) => {
    const groups = Map.groupBy(same, ({ place }, index) => {
      const { source, key_path: keys = [], line = 0, column = 0 } = place ?? {};
      return keys.length || line > 0 ? tupleKey([source, keys, line, line > 0 ? column : 0]) : index;
    });
    const split = groups.size > 1;
    const severalSources = new Set(same.map(one => one.place?.source)).size > 1;
    return [...groups.values()].map(group => {
      const { place } = group[0], { line, column, source, key_path: keys } = place ?? {};
      const variants = [...new Set(group.map(one => one.variant).filter(Boolean))];
      const position = line > 0 && (split && column > 0 ? text.warnings.position(line, column) : text.status.line(line));
      const jump = position && source === own ? { line, column, label: position } : null;
      const path = keys?.map(key => typeof key === "string" && /^[\p{L}_][\p{L}\p{N}_/-]*$/u.test(key)
        ? key : JSON.stringify(key)).join(".");
      const location = split ? [severalSources && source, path, !jump && position].filter(Boolean).join(" · ") : "";
      return { message, variants, jump, location, code: group[0].code, place };
    });
  });
}

/**
 * The same warnings for the card beside the model: [{ key, message, others, path, jump }], one for each kind of slip at one
 * place, with the number of the others there. The key stays when the numbers in the message change. `path` is for the file
 * `own` only, and has no line in a model with variants.
 */
export function slipsOf(lines, own) {
  const keyOf = ({ code, message, place }) => JSON.stringify([code, place?.source ?? null, place?.key_path?.length ? place.key_path : message]);
  return [...Map.groupBy(lines, keyOf)].map(([key, [{ message, jump, place }, ...others]]) => ({ key, message, others: others.length, path: place?.source === own ? place.key_path ?? [] : [], jump }));
}

/** Shows the settings that NetLab takes but that look like a slip. `reveal` leads to a line of the text. */
export function showWarnings(lines, reveal) {
  const entries = lines.map(({ message, variants, jump, location }) => element("li", {},
    variants.length ? element("strong", {}, `${variants.join(", ")} · `) : "",
    location ? `${location} · ` : "", message,
    ...(jump ? [" ", button(jump.label, () => {
      sheet.close();
      reveal(jump.line, jump.column);
    }, { class: "quiet" })] : [])));
  const sheet = dialog(text.warnings.title, element("div", {},
    element("ul", { class: "change-list" }, ...entries),
    element("div", { class: "buttons" }, button(text.close, () => sheet.close()))));
}

/** Shows the changes of a draft that has a file. */
export async function showChanges(app, row, label) {
  const { draft } = app, { text: asked, id, revision, saved, opening } = draft, gone = () => draft.opening !== opening || draft.text !== asked;
  const inputs = await inputsOf(app, asked, id, app);
  if (gone()) return;
  const { total, changes } = await app.request("/preview/changes", { id, revision, text: asked, before: saved, row, ...inputs });
  if (gone()) return;
  const said = total === null ? tip(element("span", {}, words.fresh), words.freshTip) : total ? "" : words.none;
  const sheet = dialog(words.title, element("div", {},
    said ? element("p", {}, said) : element("ul", { class: "change-list" }, ...changes.map(one => element("li", {}, sentence(one, label)))),
    total > changes.length ? element("p", { class: "note" }, words.more(total - changes.length)) : "",
    element("div", { class: "buttons" }, button(text.close, () => sheet.close()))));
}
