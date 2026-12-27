// The text of the model in its editor. A change that is made by drawing or with a form is one step of Undo there.
// `onChange` gets the new text and the kind of change. `onStep` is asked before each step of Undo or
// Redo, and returns true when it has done something else instead.
import { EditorView, StateEffect, Transaction, isolateHistory, redo, undo } from "../../editor-deps.js";
import { sourceText } from "../../editor-line-endings.js";
import { createModelEditor } from "../../model-editor.js";
import { Draft } from "../../editing/draft.js";

export function createSource(host, onChange, onStep, keepChoices) {
  let kind = "typing";
  const editor = createModelEditor(host, { onChange: ({ text }) => onChange(text, kind), showSyntaxStatus: false }), code = EditorView.findFromDOM(host);
  const steps = { undo, redo };
  let read = null;
  const dispatch = (change, by = "edit") => { kind = by; try { code.dispatch(change); } finally { kind = "typing"; } };
  const replay = (command, state) => {
    let result;
    command({ state, dispatch: transaction => { result = transaction; } });
    return result;
  };
  const step = name => {
    if (code.state.readOnly || onStep()) return;
    steps[name]({ state: code.state, dispatch(transaction) {
      const restored = new Draft(sourceText(transaction.state, transaction.newDoc.toString()));
      keepChoices(restored);
      kind = name;
      try {
        if (!restored.changes) code.dispatch(transaction);
        else code.dispatch([transaction, transaction.state.update({
          changes: restored.changes, annotations: Transaction.addToHistory.of(false),
        })]);
      } finally { kind = "typing"; }
    } });
  };
  // The keys of the editor make the same steps as the buttons.
  host.addEventListener("keydown", event => {
    if (!(event.metaKey || event.ctrlKey) || event.altKey || !/^[zy]$/i.test(event.key) || !code.contentDOM.contains(event.target)) return;
    event.preventDefault();
    event.stopPropagation();
    step(event.shiftKey || event.key.toLowerCase() === "y" ? "redo" : "undo");
  }, true);

  host.addEventListener("beforeinput", event => {
    if (!/^(historyUndo|historyRedo)$/.test(event.inputType) || !code.contentDOM.contains(event.target)) return;
    event.preventDefault();
    event.stopPropagation();
    step(event.inputType === "historyUndo" ? "undo" : "redo");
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
      this.commit(draft);
      return result;
    },
    /** Commits a draft prepared against the current editor text. */
    commit(draft) {
      if (!draft.changes || draft.origin !== this.text) return;
      let to = 0;
      draft.changes.iterChanges((a, b, from, end) => { to = Math.max(to, end); });
      const at = Math.min(to, draft.text.length);
      dispatch({ changes: draft.changes, selection: { anchor: at }, effects: EditorView.scrollIntoView(at, { y: "center" }), annotations: isolateHistory.of("full") });
    },
    /** Finishes the current edit without creating another step or moving the selection. */
    amend(draft, retarget) {
      if (!draft.changes || draft.origin !== this.text || !this.can("undo")) return;
      // CodeMirror joins a composition to its preceding change even after a selection change or its normal history delay.
      const amendment = code.state.update({ changes: draft.changes, userEvent: "input.type.compose", annotations: isolateHistory.of("after") });
      const transactions = [amendment];
      let state = amendment.state, mapping = amendment.changes.desc, count = 0;
      // Rebase the Redo steps over the amendment. Apply and undo them in one view update so only the amended draft is seen.
      for (let next = replay(redo, code.state); next; next = replay(redo, next.state)) {
        const changes = next.changes.map(mapping);
        mapping = mapping.mapDesc(next.changes, true);
        const moved = state.update({ changes, selection: next.newSelection.map(mapping), effects: StateEffect.mapEffects(next.effects, mapping),
          annotations: isolateHistory.of("full"), filter: false });
        if (!moved.changes.empty || moved.effects.length) { transactions.push(moved); state = moved.state; count += 1; }
        retarget(sourceText(next.state, next.newDoc.toString()), sourceText(state, state.doc.toString()));
      }
      for (let i = 0; i < count; i += 1) {
        const back = replay(undo, state);
        transactions.push(back);
        state = back.state;
      }
      dispatch(transactions, "amend");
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
