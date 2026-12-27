// The question over time that a failure needs, while the person fills in what the model leaves out. NetLab names the
// changes at once. The simulator checks them in a second request, which ends when a value changes or the person leaves.
import { Draft } from "../../editing/draft.js";
import { createSeen } from "../../frame/seen.js";

/** All that the pages of a failure show. A study keeps what its file asks for. */
export const readings = { delivery: true, loads: true, recovery: true };

/** The text with the changes that NetLab names, and nothing else changed. */
export function written(before, { changes, study }) {
  const draft = new Draft(before);
  for (const { path, value } of changes) draft.put(path, value);
  if (study) for (const [name, value] of Object.entries(readings)) if (!draft.value(["study", "time_outputs", name])) draft.put(["study", "time_outputs", name], value);
  return draft;
}

/** The changes without a horizon, which NetLab can only choose when it has every time. */
const unsettled = ({ changes }) => changes.map(({ path, value }) => {
  if (!value || typeof value !== "object" || !("horizon" in value)) return { path, value };
  const { horizon, ...rest } = value;
  return { path, value: rest };
});

/**
 * `body` is the question to NetLab with the text of the model and the files that it is read with, and `first` its answer.
 * `unsaved` tells that the file has another text, so that a question which the text already has needs the check too.
 * `holds()` gives the fields and the file as `createSeen` needs them, and `onReady` is called when `ready` can differ.
 * `onChange` gets { step, answer, next, problem, code }: `next` is the draft that would be saved, and `step` one of
 *   changed   the person changes a value, and nothing that was checked holds;
 *   needed    a value is missing;
 *   asking    NetLab makes the question with the values;
 *   checking  the simulator checks it;
 *   ready     it can be saved and run;
 *   refused   it cannot, because of `problem`.
 */
export function createProposal({ body, first, unsaved, request, holds, onChange, onReady = () => {} }) {
  const { text } = body, seen = createSeen({ holds, changed: onReady });
  let work = null, state = null;
  const set = next => { state = next; onChange(state); };
  return {
    get state() { return state; },
    /** Whether what the fields hold was checked and is shown. */
    get ready() { return state?.step === "ready" && seen.ready; },
    /** The button: `run({ answer, still })` with { answer, next, body } as `answer`, where `next` was checked with `body`. */
    act: seen.act,
    /** Ends what goes on, at the moment when a value changes. */
    change() { work?.abort(); set({ ...state, step: "changed" }); },
    /** Goes on with a value for each entry of `first.required`, where anything but a number of 0 or more is missing. */
    async fill(values) {
      work?.abort();
      const { signal } = work = new AbortController(), { study } = first, asked = holds();
      const given = first.required.map(({ path }, i) => ({ path, value: values[i] }));
      const known = given.filter(({ value }) => Number.isFinite(value) && value >= 0);
      if (known.length < given.length) { set({ step: "needed", answer: first, next: written(text, { changes: [...known, ...unsettled(first)], study }) }); return; }
      let now = { answer: first, next: written(text, { changes: first.changes, study }) };
      try {
        const filled = given.length ? { ...body, text: written(text, { changes: given }).file } : body;
        if (given.length) {
          now = { answer: first, next: written(text, { changes: [...given, ...unsettled(first)], study }) };
          set({ step: "asking", ...now });
          const answer = await request("/preview/over-time", filled, { signal });
          signal.throwIfAborted();
          now = { answer, next: written(text, { changes: [...given, ...answer.changes], study }) };
        }
        if (!now.answer.exists || unsaved || filled.text !== text) {
          set({ step: "checking", ...now });
          await request("/preview/over-time/check", filled, { signal });
          signal.throwIfAborted();
        }
        set({ step: "ready", ...now });
        seen.take(asked, { ...now, body });
      } catch (error) {
        // Another value or the end of the dialog has taken its place.
        if (!signal.aborted) set({ step: "refused", ...now, problem: error.message, code: error.code });
      }
    },
    end() { work?.abort(); },
  };
}
