// The model page: opens the file of the address, and gives it to `work.js` to draw and to change.
import { element } from "../../frame/controls.js";
import { text as shared } from "../../frame/text.js";
import { text } from "./text.js";
import { createWork } from "./work.js";

/** Escape closes what is selected, and then goes one level up. */
export function up(state) {
  if (state.select) return { state: { ...state, select: null } };
  if (state.at) return { state: { ...state, at: state.at.split("/").slice(0, -1).join("/") } };
  return null;
}

export function mount(host, app, { work: make = createWork } = {}) {
  const { draft, files } = app, room = element("div", { class: "room" }), empty = element("p", { class: "empty" });
  const work = make(room, app);
  let problem = null, shown = null;

  function display(said) {
    problem = said;
    empty.replaceChildren(said ?? "");
    const next = said ? empty : room;
    // What stays in its place keeps the focus.
    if (next !== shown) host.replaceChildren(shown = next);
  }

  async function show(state, visit) {
    if (!state.file && draft.file) { app.move({ file: draft.file }, { replace: true }); return; }
    if (state.file && state.file !== draft.file) {
      const found = await visit(files.find(state.file, visit));
      if (!found) { display(shared.missing.file(state.file)); return; }
      const answer = await visit(draft.open(found, state.file, visit));
      if (answer.text === null) { display(text.tooLarge); return; }
    }
    display(null);
    work.show(state);
  }
  return { show, up, menu: () => problem ? [] : work.menu(), actions: () => problem ? [] : work.actions(), status: () => problem ? [] : work.status() };
}
