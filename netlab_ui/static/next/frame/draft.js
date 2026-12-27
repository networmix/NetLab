// The open model and its text while a person changes it. The model page edits it, and every page can read it.

export function createDraft(transport) {
  const change = new EventTarget();
  let state = { file: null, id: null, text: "", saved: "", revision: null };
  const set = next => { state = { ...state, ...next }; change.dispatchEvent(new Event("change")); };

  return {
    get file() { return state.file; },
    get id() { return state.id; },
    get text() { return state.text; },
    get revision() { return state.revision; },
    get changed() { return state.text !== state.saved; },
    /** Calls back after every change. */
    on(listener, signal) { change.addEventListener("change", listener, { signal }); },
    /** Reads a file of the project. A file too large for an editor has no text, and its answer says so. */
    async open(file, path) {
      const answer = await transport.request("/source", { id: file.id });
      set({ file: path, id: file.id, text: answer.text ?? "", saved: answer.text ?? "", revision: answer.revision });
      return answer;
    },
    /** A new model, which has no file yet. */
    start(text = "") { set({ file: null, id: null, text, saved: "", revision: null }); },
    edit(text) { if (text !== state.text) set({ text }); },
    /** The server has saved a text. */
    keep({ file, id, revision, text }) { set({ file, id, revision, saved: text }); },
  };
}
