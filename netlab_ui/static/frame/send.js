// The only way of a page to write a model or to run it. What goes to the server is the text of the answer that the
// action began with, and only while the page holds the same as at the press. A run goes with the versions of the files
// that the text was checked with. A save needs them only when it belongs to a check, and never waits for one.
import { text } from "./text.js";

// What allows a run, as `proof` in the answer. A run promises results, so a permission to save is none to run.
/** NetLab has checked this very text. */
export const byCheck = text => ({ kind: "check", text });
/** The file stays as it is at this revision, and the run is the check: it publishes a refusal with its reason. */
export const byFile = ({ id, revision }) => ({ kind: "file", id, revision });

/**
 * `start(body, then)` starts a run of the server, see `jobs.js`, and sends it once. `request` sends a save again while the
 * server is busy, and asks `allow()` each time.
 */
export function createSend({ request, draft, files, start }) {
  let renewing = null;
  /** An error that tells the person that nothing was sent. The code sets it apart from a refusal of the server. */
  const changed = () => Object.assign(new Error(text.changed), { code: "changed" });
  /** What the action may send now. `own` is what it has changed itself, `left` tells that its place has ended, and `place` is a dialog of its own. */
  function agreed(mine, left, own, place) {
    if (mine.left || place?.aborted) throw Object.assign(new Error(left), { code: "left" });
    if (!mine.still(own)) throw changed();
    return mine.answer;
  }
  /** Any other permission is an error of the program, and not one that a person can meet. */
  function proven({ text: checked, proof }) {
    const file = proof?.kind === "file";
    if (!file && !(proof?.kind === "check" && proof.text === checked)) throw new TypeError("A run needs a check of its text, or the file as it is.");
    if (file && (draft.id !== proof.id || draft.revision !== proof.revision)) throw changed();
  }

  return {
    /**
     * Saves the text of an answer, where `mine` is what an action gets from `seen.act`. With `name` it makes a new file
     * beside the open one, and the draft goes on in it unless `place`, the signal of the dialog that asked for the name,
     * has ended before the answer. A checked text that the draft does not have yet is written into it first, and taken back when
     * the server refuses. Nothing is sent for a text that the file has already. A save goes on when the person opens another page. Resolves with { file, id, revision }.
     */
    async save(mine, { name = null, place = null } = {}) {
      const { text: checked, read } = agreed(mine, text.leftUnsaved), { text: before, file, id, revision, opening } = draft;
      // This is about the draft alone, so it does not matter whether the person is still there.
      const takeBack = () => { if (draft.opening === opening && draft.text === checked) draft.edit(before); };
      draft.edit(checked);
      if (name === null && !draft.changed) { mine.keep({ text: checked }); return { file, id, revision }; }
      const allow = () => { agreed(mine, text.leftUnsaved, { text: checked }, place); };
      try {
        const saved = await draft.save(async () => {
          if (name === null) {
            const saved = await request("/save", { id, text: checked, revision, ...read, check: false }, { allow });
            return { file, id, revision: saved.revision };
          }
          const made = await request("/save", { name, text: checked, new_model_prefix: files.project.new_model_prefix, check: false }, { allow });
          await files.refresh({ request });
          return { file: files.pathOf(made), id: made.id, revision: made.revision };
        }, place);
        if (place?.aborted) takeBack(); else mine.keep({ text: checked, id: saved.id, revision: saved.revision });
        if (name === null && files.project?.launch_file?.name === file) {
          renewing = files.refresh({ request }).catch(() => {});
        }
        return saved;
      } catch (error) {
        takeBack();
        throw error;
      }
    },
    /** Runs the saved file of an answer that has a `proof`. `settings` is the rest of the request, and `then` says what opens with the results. */
    async run(mine, { study, settings }, then) {
      if (renewing) await renewing;
      const answer = agreed(mine, text.left);
      proven(answer);
      const { text: checked, read } = answer, { id, revision } = draft;
      if (!id || draft.changed || draft.text !== checked) throw changed();
      await start({ [study ? "study" : "model"]: { id, revision, ...read, ...settings } }, then);
    },
  };
}
