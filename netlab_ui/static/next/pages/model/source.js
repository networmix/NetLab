// The text of the model in its editor. A change that is made by drawing or with a form is one step of Undo there.
import { EditorView, isolateHistory, redo, undo } from "../../../editor-deps.js";
import { createModelEditor } from "../../../model-editor.js";
import { Draft } from "../../editing/draft.js";

export function createSource(host, onChange) {
  const editor = createModelEditor(host, { onChange: ({ text }) => onChange(text) }), code = EditorView.findFromDOM(host);
  const steps = { undo, redo };
  let read = null;

  return {
    get text() { return editor.getSnapshot().text; },
    /** The text as it is, to read values from. Changes go through `apply`. */
    get draft() {
      if (read?.origin !== this.text) read = new Draft(this.text);
      return read;
    },
    /** Opens another file, which starts without steps to undo. */
    open(text, format) { editor.setDocument({ text, format, file: { id: null, source: null, revision: null } }); },
    /** Makes a change of a Draft and brings its last line into view. */
    apply(change) {
      const draft = new Draft(this.text), result = change(draft);
      if (!draft.changes) return result;
      let to = 0;
      draft.changes.iterChanges((a, b, from, end) => { to = Math.max(to, end); });
      const at = Math.min(to, draft.text.length);
      code.dispatch({ changes: draft.changes, selection: { anchor: at }, effects: EditorView.scrollIntoView(at, { y: "center" }), annotations: isolateHistory.of("full") });
      return result;
    },
    /** Puts another text in place of all of it, as one step of Undo. */
    write(text) { code.dispatch({ changes: { from: 0, to: code.state.doc.length, insert: text }, annotations: isolateHistory.of("full") }); },
    /** Shows a line, both counted from 1. */
    reveal(line, column = 1) {
      const row = code.state.doc.line(Math.max(1, Math.min(line, code.state.doc.lines)));
      code.dispatch({ selection: { anchor: Math.min(row.to, row.from + Math.max(1, column) - 1) }, effects: EditorView.scrollIntoView(row.from, { y: "center" }) });
      code.focus();
    },
    undo: () => editor.undo(), redo: () => editor.redo(),
    /** Tells whether there is a step to undo or to redo. The command answers this without making it. */
    can: name => steps[name]({ state: code.state, dispatch() {} }),
    /** The editor measures itself when it is seen again. */
    seen() { code.requestMeasure(); },
  };
}
