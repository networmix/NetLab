// What the open text changes in the model of its saved file, as NetLab compares them.
import { button, dialog, element, focusOn } from "../../frame/controls.js";
import { flow } from "../../editing/yaml.js";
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

/** One line per message, with every affected variant and each distinct link into this file. */
export function warningLines(warnings, own) {
  return [...Map.groupBy(warnings, one => one.message)].map(([message, same]) => {
    const variants = [...new Set(same.map(one => one.variant).filter(Boolean))];
    const places = new Map();
    for (const { place } of same) {
      if (place?.line > 0 && place.source === own) places.set(`${place.line}:${place.column}`, place);
    }
    return { message, variants, places: [...places.values()] };
  });
}

/** Shows the settings that NetLab takes but that look like a slip. `reveal` leads to a line of the text. */
export function showWarnings(lines, reveal) {
  const entries = lines.map(({ message, variants, places }) => element("li", {},
    variants.length ? element("strong", {}, `${variants.join(", ")} · `) : "", message,
    ...places.flatMap(({ line, column }) => [" ", button(text.status.line(line), () => {
      sheet.close();
      reveal(line, column);
    }, { class: "quiet" })])));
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
  const said = total === null ? words.fresh : total ? "" : words.none;
  const sheet = dialog(words.title, element("div", {},
    said ? element("p", {}, said) : element("ul", { class: "change-list" }, ...changes.map(one => element("li", {}, sentence(one, label)))),
    total > changes.length ? element("p", { class: "note" }, words.more(total - changes.length)) : "",
    element("div", { class: "buttons" }, button(text.close, () => sheet.close()))));
}
