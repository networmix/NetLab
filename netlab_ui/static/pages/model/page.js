// The model page: opens the file of the address, and gives it to `work.js` to draw and to change.
import { element } from "../../frame/controls.js";
import { text as shared } from "../../frame/text.js";
import { createLarge } from "./large.js";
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
  const work = make(room, app), large = createLarge(app);
  let problem = null, shown = null;
  const part = () => draft.size === null ? work : large;

  function display(said) {
    problem = said;
    empty.replaceChildren(said ?? "");
    put(said ? empty : room);
  }

  /** Shows one of the parts of the page. */
  function put(next) {
    // What stays in its place keeps the focus.
    if (next !== shown) host.replaceChildren(shown = next);
  }

  /** Says why the file cannot be shown. The frame goes back to the one before, if there is one. */
  function refuse(said) {
    display(said);
    return said;
  }

  async function show(state, visit, { again = false } = {}) {
    if (!state.file && draft.file) { app.move({ file: draft.file }, { replace: true }); return null; }
    if (state.file && (again || state.file !== draft.file)) {
      const found = await visit(files.find(state.file, visit));
      if (!found) return refuse(shared.missing.file(state.file));
      await visit(draft.open(found, state.file, visit));
    }
    if (draft.size !== null) {
      problem = null;
      put(large.node);
      large.show(state);
      return null;
    }
    // A file that was open before is not read again, and until the page counts as shown nothing in it takes the focus.
    visit.opened();
    display(null);
    work.show(state, visit);
    return null;
  }
  return { show, up, menu: () => problem ? [] : part().menu(), actions: () => problem ? [] : part().actions(), status: () => problem ? [] : part().status() };
}
