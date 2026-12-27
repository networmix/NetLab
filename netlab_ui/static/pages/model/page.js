// The model page: opens the file of the address, and gives it to `work.js` to draw and to change.
import { element } from "../../frame/controls.js";
import { text as shared } from "../../frame/text.js";
import { readDrawingPath, writeDrawingPath } from "../../map/path.js";
import { text } from "./text.js";
import { createWork, readObject } from "./work.js";

/** Escape closes what is selected, and then goes one level up. */
export function up(state) {
  if (state.select) return { state: { ...state, select: null } };
  if (state.at) return { state: { ...state, at: writeDrawingPath(readDrawingPath(state.at)?.slice(0, -1) ?? []) } };
  return null;
}

export function mount(host, app, { work: make = createWork } = {}) {
  const { draft, files } = app, room = element("div", { class: "room" }), empty = element("p", { class: "empty", role: "alert" });
  const work = make(room, app);
  let problem = null, shown = null;

  function display(said) {
    problem = said;
    empty.replaceChildren(said ?? "");
    const next = said ? empty : room;
    // What stays in its place keeps the focus.
    if (next !== shown) host.replaceChildren(shown = next);
  }

  /** Says why the file cannot be shown. The frame goes back to the one before, if there is one. */
  function refuse(said) {
    display(said);
    return said;
  }

  async function show(state, visit, { again = false } = {}) {
    if (state.select !== undefined && !readObject(state.select)) return refuse(text.badSelectionAddress);
    if (state.at !== undefined && !readDrawingPath(state.at)) return refuse(text.badLevelAddress);
    if (!state.file && draft.file) { app.move({ file: draft.file }, { replace: true }); return null; }
    if (state.file && (again || state.file !== draft.file)) {
      const found = await visit(files.find(state.file, visit));
      if (!found) return refuse(shared.missing.file(state.file));
      const answer = await visit(draft.open(found, state.file, visit));
      if (answer.text === null) { display(text.tooLarge); return null; }
    }
    display(null);
    work.show(state);
    return null;
  }
  return { show, up, menu: () => problem ? [] : work.menu(), actions: () => problem ? [] : work.actions(), status: () => problem ? [] : work.status() };
}
