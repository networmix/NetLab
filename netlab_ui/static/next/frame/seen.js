// What an action acts on: what the person sees. An action is possible only while the fields hold what was checked, and
// the answer of that check is on the screen.

/**
 * `holds()` gives what the fields and the file hold now, as plain values: the text, the file with its revision, and every
 * choice that the answer depends on. `unfinished()` tells whether a field has something that is not taken yet.
 * `changed()` is called when an answer was taken or dropped, and when an action begins or ends. After a change of its
 * own fields a page asks `ready` at that event, and so its buttons are off at once. An action that needs no check, such as
 * a save, gives `itself()` instead of taking answers: what the page holds then is the answer, at every press.
 * `place()` is the signal of the dialog or page that the action stands on. What an action may do ends for good with its
 * place, also when the person comes back to the same address. A press there is a new one.
 */
export function createSeen({ holds, unfinished = () => false, changed = () => {}, itself = null, place = () => null }) {
  const key = value => JSON.stringify(value);
  let seen = null, acting = false;
  /** What an action has changed itself, as far as the page asks about it. */
  const own = (asked, more = {}) => Object.fromEntries(Object.entries(more).filter(([name]) => name in asked));
  const same = (one, more) => !one.dropped && key({ ...one.asked, ...own(one.asked, more) }) === key(holds());
  function current() {
    if (acting || unfinished() || place()?.aborted) return null;
    if (itself) return { asked: holds(), answer: itself(), dropped: false };
    return seen && same(seen) ? seen : null;
  }

  return {
    /** Whether an action is possible. */
    get ready() { return current() !== null; },
    /** Whether an action is under way. */
    get acting() { return acting; },
    /** The answer that an action would act on now, or null. */
    get answer() { return current()?.answer ?? null; },
    /**
     * The page shows the answer to a question now, where `asked` is what `holds()` gave when it was asked. An answer about a
     * model has the `text` that NetLab has read and `read`, the versions of the other files, because `send.js` sends these.
     * Then `holds()` has the `text`, `id` and `revision` of the draft. Gives false for
     * an answer about anything else than the present fields, which the page must not show.
     */
    take(asked, answer) {
      if (key(asked) !== key(holds())) return false;
      seen = { asked: { ...asked }, answer, dropped: false };
      changed();
      return true;
    },
    /** The answer does not hold any more although the fields are the same, as after a change of a file that it was read with. */
    drop() {
      if (!seen) return;
      seen.dropped = true;
      seen = null;
      changed();
    },
    /**
     * What a button does: `run({ answer, still, keep, left }, ...more)`. A press while the action is off does nothing, also later. The
     * action sends what stands in `answer`, and before each further request it asks `still(more)`, where `more` has what it
     * has changed itself, such as the revision after its own save. `keep(more)` asks the same, and the answer then stands
     * for the page with that change, so that the next action needs no new check. `left` tells that the place has ended.
     */
    act: run => async (...more) => {
      const mine = current();
      if (!mine) return undefined;
      const here = place();
      acting = true;
      changed();
      const still = more => !here?.aborted && same(mine, more), keep = more => still(more) && Boolean(Object.assign(mine.asked, own(mine.asked, more)));
      try { return await run({ answer: mine.answer, still, keep, get left() { return Boolean(here?.aborted); } }, ...more); } finally {
        acting = false;
        changed();
      }
    },
  };
}
