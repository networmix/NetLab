// The text of the model in its editor. A change that is made by drawing or with a form is one step of Undo there.
// `onChange` gets the text, and whether the page itself has changed it. `onStep` is asked before each step of Undo or
// Redo, and returns true when it has done something else instead.
import { EditorView, isolateHistory, redo, undo } from "../../editor-deps.js";
import { createModelEditor } from "../../model-editor.js";
import { Draft } from "../../editing/draft.js";

export function createSource(host, onChange, onStep) {
  let own = false;
  const editor = createModelEditor(host, { onChange: ({ text }) => onChange(text, own), showSyntaxStatus: false }), code = EditorView.findFromDOM(host);
  const steps = { undo, redo };
  let read = null;
  const dispatch = change => { own = true; try { code.dispatch(change); } finally { own = false; } };
  const step = name => { if (!onStep()) editor[name](); };
  // The keys of the editor make the same steps as the buttons.
  host.addEventListener("keydown", event => {
    if (!(event.metaKey || event.ctrlKey) || event.altKey || !/^[zy]$/i.test(event.key) || !code.contentDOM.contains(event.target) || !onStep()) return;
    event.preventDefault();
    event.stopPropagation();
  }, true);

  return {
    get text() { return editor.getSnapshot().text; },
    /** The text as it is, to read values from. Changes go through `apply`. */
    get draft() {
      if (read?.origin !== this.text) read = new Draft(this.text);
      return read;
    },
    /** Opens another file, which starts without steps to undo. */
    open(text, format, readOnly = false) {
      editor.setDocument({ text, format, file: { id: null, source: null, revision: null } });
      editor.setView({ mode: "source", visible: true, readOnly });
    },
    /** Makes a change of a Draft and brings its last line into view. */
    apply(change) {
      const draft = new Draft(this.text), result = change(draft);
      if (!draft.changes) return result;
      let to = 0;
      draft.changes.iterChanges((a, b, from, end) => { to = Math.max(to, end); });
      const at = Math.min(to, draft.text.length);
      dispatch({ changes: draft.changes, selection: { anchor: at }, effects: EditorView.scrollIntoView(at, { y: "center" }), annotations: isolateHistory.of("full") });
      return result;
    },
    /** Puts another text in place of all of it, as one step of Undo. */
    write(text) { dispatch({ changes: { from: 0, to: code.state.doc.length, insert: text }, annotations: isolateHistory.of("full") }); },
    /** Shows a line, both counted from 1. */
    reveal(line, column = 1) {
      const row = code.state.doc.line(Math.max(1, Math.min(line, code.state.doc.lines)));
      code.dispatch({ selection: { anchor: Math.min(row.to, row.from + Math.max(1, column) - 1) }, effects: EditorView.scrollIntoView(row.from, { y: "center" }) });
      code.focus();
    },
    undo: () => step("undo"), redo: () => step("redo"),
    /** Tells whether there is a step to undo or to redo. The command answers this without making it. */
    can: name => steps[name]({ state: code.state, dispatch() {} }),
    /** The editor measures itself when it is seen again. */
    seen() { code.requestMeasure(); },
  };
}
