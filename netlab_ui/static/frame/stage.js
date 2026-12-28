// What the page shows: one file or record, with its name and its actions. Another one takes its place as a whole, and
// only after it has been read. Until then, and when it cannot be read, the name and the page are those of the one before.
import { createVisit } from "./visit.js";

/** `changed()` is called whenever something below has another value. */
export function createStage(request, changed) {
  let shown = null, wanted = null, visit = createVisit(request), opening = false, usable = false, place = new AbortController();
  const end = () => { visit.end(); place.abort(); };

  return {
    /** The target that the page shows: { page, state, address, record }, or null before the first. */
    get shown() { return shown; },
    /** The state that is asked for, which a page draws. */
    get state() { return wanted?.state ?? {}; },
    get page() { return wanted?.page ?? null; },
    get visit() { return visit; },
    /** Ends when another file or page is asked for, and a step inside the shown one does not end it. */
    get place() { return place.signal; },
    /** Whether another file or page is being read, and what is on the screen is not to be used. */
    get opening() { return opening; },
    /** Whether the actions of the page are about what it shows. */
    get usable() { return usable; },
    /** Ends the page's requests while leaving the page on the screen. */
    end,
    /** A project switch ends both the shown file and the one that was being read. */
    clear() {
      end();
      shown = wanted = null;
      usable = opening = false;
    },
    /**
     * Shows a target with `draw(visit)`. One that `covers` puts another file or page on the screen, and it counts from
     * the moment when `visit.opened()` says that its file has been read, or when it is drawn. Resolves to false when
     * the person has gone on before the end.
     */
    async show(target, draw, opened) {
      visit.end();
      if (target.covers) { place.abort(); place = new AbortController(); }
      // A step inside a record stays in that record, also while the page reads what the step asks for.
      else if (shown?.record) target.record ??= shown.record;
      wanted = target;
      const mine = visit = createVisit(request, take);
      let taken = false;
      function take() {
        if (taken || mine.signal.aborted) return;
        taken = true;
        usable = !target.blocked;
        opening = false;
        shown = target;
        if (usable) opened?.();
        changed();
      }
      if (target.covers || !usable) {
        opening = true;
        usable = false;
        changed();
      } else take();
      try {
        await mine(draw(mine));
        if (target.blocked) {
          place.abort();
          taken = false;
        }
        take();
        return true;
      } catch (error) {
        if (mine.signal.aborted) return false;
        opening = false;
        wanted = shown ?? target;
        changed();
        throw error;
      }
    },
  };
}
