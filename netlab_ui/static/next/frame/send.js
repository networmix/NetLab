// The only way of a page to write a model or to run it. What goes to the server is the text of the answer that the
// action began with, and only while the page holds the same as at the press. A run goes with the versions of the files
// that the text was checked with. A save needs them only when it belongs to a check, and never waits for one.
import { text } from "./text.js";

/** `start(body, then)` starts a run of the server, see `jobs.js`. */
export function createSend({ request, draft, files, start }) {
  /** An error that tells the person that nothing was sent. The code sets it apart from a refusal of the server. */
  const changed = () => Object.assign(new Error(text.changed), { code: "changed" });
  function agreed({ answer, still }) {
    if (!still()) throw changed();
    return answer;
  }

  return {
    /**
     * Saves the text of an answer, where `mine` is what an action gets from `seen.act`. With `name` it makes a new file
     * beside the open one. A checked text that the draft does not have yet is written into it first, and taken back when
     * the server refuses. Nothing is sent for a text that the file has already. A save goes on when the person opens another page. Resolves with { file, id, revision }.
     */
    async save(mine, { name = null } = {}) {
      const { text: checked, read } = agreed(mine), { text: before, file, id, revision } = draft;
      draft.edit(checked);
      if (name === null && !draft.changed) { mine.keep({ text: checked }); return { file, id, revision }; }
      try {
        const saved = await draft.save(async () => {
          if (name === null) return { file, id, revision: (await request("/save", { id, text: checked, revision, ...read, check: false })).revision };
          const made = await request("/save", { name, text: checked, new_model_prefix: files.project.new_model_prefix, check: false });
          await files.refresh({ request });
          return { file: files.pathOf(made), id: made.id, revision: made.revision };
        });
        mine.keep({ text: checked, id: saved.id, revision: saved.revision });
        return saved;
      } catch (error) {
        if (before !== checked && mine.still({ text: checked })) draft.edit(before);
        throw error;
      }
    },
    /** Runs the saved file of an answer. `settings` is the rest of the request, and `then` says what opens with the results. */
    async run(mine, { study, settings }, then) {
      const { text: checked, read } = agreed(mine), { id, revision } = draft;
      if (!id || draft.changed || draft.text !== checked) throw changed();
      await start({ [study ? "study" : "model"]: { id, revision, ...read, ...settings } }, then);
    },
  };
}
