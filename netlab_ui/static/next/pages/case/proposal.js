// The question over time that a failure needs, while the person fills in what the model leaves out. NetLab names the
// changes at once. The simulator checks them in a second request, which ends when a value changes or the person leaves.
import { Draft } from "../../editing/draft.js";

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
 * `body` is the question to NetLab with the text of the model, and `first` its answer. `unsaved` tells that the file has
 * another text, so that a question which the text already has needs the check too. `onChange` gets
 * { step, answer, next, problem, again }: `next` is the draft that would be saved, and `step` one of
 *   changed   the person changes a value, and nothing that was checked holds;
 *   needed    a value is missing;
 *   asking    NetLab makes the question with the values;
 *   checking  the simulator checks it;
 *   ready     it can be saved and run;
 *   refused   it cannot, because of `problem`. With `again` the same check can still give another answer.
 */
export function createProposal({ body, first, unsaved, request, onChange }) {
  const { text } = body;
  let work = null, state = null;
  const set = next => { state = next; onChange(state); };
  return {
    get state() { return state; },
    /** Ends what goes on, at the moment when a value changes. */
    change() { work?.abort(); set({ ...state, step: "changed" }); },
    /** Goes on with a value for each entry of `first.required`, where anything but a number of 0 or more is missing. */
    async fill(values) {
      work?.abort();
      const mine = work = new AbortController(), { signal } = mine, { study } = first;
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
      } catch (error) {
        // Another value or the end of the dialog has taken its place.
        if (!signal.aborted) set({ step: "refused", ...now, problem: error.message, again: ["busy", "cancelled", "timeout"].includes(error.code) });
      }
    },
    end() { work?.abort(); },
  };
}
