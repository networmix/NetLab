// The open model and its text while a person changes it. The model page edits it, and every page can read it.
import { text as words } from "./text.js";

export function createDraft() {
  const change = new EventTarget();
  let turn = 0;  // Which opening this is. An answer about another one changes nothing.
  let state = { file: null, id: null, text: "", saved: "", revision: null, size: null };
  const set = next => { state = { ...state, ...next }; change.dispatchEvent(new Event("change")); };

  return {
    get file() { return state.file; },
    get id() { return state.id; },
    get text() { return state.text; },
    get revision() { return state.revision; },
    /** The bytes of a file that is too large for the editor, or null. Its text is not here, so nothing can change it. */
    get size() { return state.size; },
    /** The text of the file, as it was read or saved last. */
    get saved() { return state.saved ?? ""; },
    get changed() { return state.text !== state.saved; },
    /**
     * A number for each opening of a file or a new model, also of the same file again or of one with the same text.
     * What waits for an answer compares it, so that it never goes on with another file.
     */
    get opening() { return turn; },
    /** Calls back after every change. */
    on(listener, signal) { change.addEventListener("change", listener, { signal }); },
    /**
     * Reads a file of the project, which then takes the place of the open one. A file too large for an editor has no
     * text, and its answer says so. A text that has changed while the file was read stays.
     */
    async open(file, path, visit) {
      const before = state.text, answer = await visit.request("/source", { id: file.id });
      if (state.text !== before) throw new Error(words.leave.meanwhile);
      turn += 1;
      set({ file: path, id: file.id, text: answer.text ?? "", saved: answer.text ?? "", revision: answer.revision, size: answer.text === null ? answer.size : null });
      visit.opened();
      return answer;
    },
    /** A new model. A draft carried from another project stays unsaved even when its text is empty. */
    start(text = "", { unsaved = false } = {}) {
      turn += 1;
      set({ file: null, id: null, text, saved: unsaved ? null : "", revision: null, size: null });
    },
    edit(text) {
      if (text === state.text) return;
      if (state.size !== null) throw new TypeError("A file without its text cannot be edited.");
      set({ text });
    },
    /**
     * Saves the text with `send(text)`, which gives the file, id and revision that it has then. The person can go on
     * writing, or open another file, before the server has answered. When `place` has ended by then, the draft stays in
     * its file. Resolves with what `send` gave.
     */
    async save(send, place = null) {
      const mine = turn, { text } = state, { file, id, revision } = await send(text);
      if (mine === turn && !place?.aborted) set({ file, id, revision, saved: text });
      return { file, id, revision };
    },
  };
}
