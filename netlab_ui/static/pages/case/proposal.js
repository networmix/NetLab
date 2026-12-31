// The question over time that a failure needs, while the person fills in what the model leaves out. NetLab names the
// changes at once. The simulator checks them in a second request, which ends when a value changes or the person leaves.
import { Draft } from "../../editing/draft.js";
import { createSeen } from "../../frame/seen.js";
import { byCheck, byFile } from "../../frame/send.js";

/** All that the pages of a failure show. A study keeps what its file asks for. */
export const readings = { delivery: true, loads: true, recovery: true, fullest: true };

/** So many times the simulator is asked for the same check while other readings end it. */
export const triesOfCheck = 10;

/** The text with the times of `given`, the changes that NetLab names, and nothing else changed. */
export function written(before, { changes = [], study }, given = null) {
  const draft = new Draft(before);
  given?.write(draft);
  for (const { path, value } of changes) draft.put(path, given?.horizon && value.horizon ? { ...value, horizon: given.horizon } : value);
  if (study) for (const [name, value] of Object.entries(readings)) if (!draft.value(["study", "time_outputs", name])) draft.put(["study", "time_outputs", name], value);
  return draft;
}

/**
 * `body` is the question to NetLab with the text of the model and the files that it is read with, and `first` its answer.
 * The simulator checks the very text that would be written. Only the text that the file has on disk, `disk`, needs no
 * check, because nothing is written then and the run is the check. `holds()` gives what the answer depends on and `place()`
 * the signal of the dialog, as `createSeen` needs them, and
 * `onReady` is called when `ready` can differ.
 * `onChange` gets { step, answer, next, problem, code }: `next` is the draft that would be saved, and `step` one of
 *   changed   the person changes a value, and nothing that was checked holds;
 *   needed    a time is missing;
 *   asking    NetLab makes the question with the values;
 *   checking  the simulator checks it;
 *   ready     it can be saved and run;
 *   refused   it cannot, because of `problem`. The code `times` means that the model lacks a time of the simulation.
 */
export function createProposal({ body, first, disk, request, holds, place, onChange, onReady = () => {}, pause = 400 }) {
  const { text, inputs, libraries, results } = body, seen = createSeen({ holds, place, changed: onReady });
  let work = null, state = null;
  const set = next => { state = next; onChange(state); };
  /**
   * A check gives way when a page reads anything else meanwhile, and then the same is checked again a moment later. When
   * that goes on, the person is told and can ask again.
   */
  async function check(asked, signal) {
    for (let tries = 1; ; tries += 1) {
      try { return await request("/preview/over-time/check", asked, { signal }); } catch (error) {
        if (error.code !== "cancelled" || signal.aborted || tries === triesOfCheck) throw error;
      }
      await new Promise(done => { setTimeout(done, pause); });
      signal.throwIfAborted();
    }
  }
  return {
    get state() { return state; },
    /** Whether what the fields hold was checked and is shown. */
    get ready() { return state?.step === "ready" && seen.ready; },
    /** The button: see `act` of `createSeen`. `answer` has what NetLab said, the `text` that was checked, `read`, and the `proof`. */
    act: seen.act,
    /** Ends what goes on, at the moment when a value changes. */
    change() { work?.abort(); set({ ...state, step: "changed" }); },
    /**
     * Goes on with the times that the person has entered: `write(draft)` puts them into a draft, and `horizon` is the
     * simulated time of a new question. Nothing is given for a model that has its times, and null while one is missing.
     */
    async fill(given) {
      work?.abort();
      const { signal } = work = new AbortController(), { study } = first, asked = holds();
      if (given === null) { set({ step: "needed", answer: first, next: new Draft(text) }); return; }
      let now = { answer: first, next: written(text, { changes: first.changes, study }) };
      const complete = ({ missing }) => { if (missing) throw Object.assign(new Error(missing), { code: "times" }); };
      try {
        if (given) {
          now = { answer: first, next: written(text, {}, given) };
          set({ step: "asking", ...now });
          const answer = await request("/preview/over-time", { ...body, text: now.next.file }, { signal });
          signal.throwIfAborted();
          complete(answer);
          now = { answer, next: written(text, { changes: answer.changes, study }, given) };
        }
        const { file } = now.next;
        if (file !== disk) {
          set({ step: "checking", ...now });
          const said = await check({ ...body, text: file }, signal);
          signal.throwIfAborted();
          complete(said);
        }
        set({ step: "ready", ...now });
        seen.take(asked, { ...now.answer, text: file, read: { inputs, libraries, results }, proof: file === disk ? byFile(body) : byCheck(file) });
      } catch (error) {
        // Another value or the end of the dialog has taken its place.
        if (!signal.aborted) set({ step: "refused", ...now, problem: error.message, code: error.code });
      }
    },
    end() { work?.abort(); },
  };
}
