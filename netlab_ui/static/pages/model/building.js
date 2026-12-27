// The build of the map from Census data. It takes longer than a check, so NetLab begins it only when the person asks,
// and one at a time. The map then serves every later check until the workspace is closed.
import { readWith } from "./inputs.js";

/** Whether NetLab refuses a text only because its map has to be built first. */
export const unbuilt = issues => issues?.length === 1 && issues[0].rule === "explicit-build";

/**
 * `changed()` is called with every new state, and `done()` when a map is there. `question()` gives what the page asks
 * NetLab about, see `check.js`.
 */
export function createBuilding(request, question, { changed, done, pause = 500 }) {
  let state = null, following = false, refused = null, asked = null;  // `asked` is the build that a person has begun and the server does not know yet.

  async function follow() {
    if (following) return;
    following = true;
    try {
      while (state?.status === "running") {
        changed();
        await new Promise(next => { setTimeout(next, pause); });
        state = await request("/preview/build/state", {});
      }
    } catch (error) { refused = error.message; state = null; } finally { following = false; }
    changed();
    if (state?.status === "completed") done();
  }

  return {
    /** The build that goes on now: { model, step: { index, name, total } | null, seconds }, or null. */
    get running() { return asked ?? (state?.status === "running" ? state : null); },
    /** Why the last build of a file gave no map, as the issues of NetLab. */
    issues(model) {
      if (refused) return [{ message: refused, places: [] }];
      if (state?.status !== "failed" || state.model !== model) return [];
      return state.issues?.length ? state.issues : [{ message: state.reason, places: [] }];
    },
    /** Learns of a build that was begun before the page was loaded. */
    async look() {
      if (state) return;
      state = await request("/preview/build/state", {}).catch(() => null);
      if (state?.status === "running") follow(); else changed();
    },
    async start() {
      const { text, id, revision, row, files, chosen } = question();
      const mine = asked = { model: id, step: null, seconds: 0 };
      const allow = () => { if (asked !== mine) throw new DOMException("The build was stopped.", "AbortError"); };
      refused = null;
      changed();
      try {
        const read = await readWith(request, { text, files, id, chosen });
        if (asked !== mine) return;
        state = await request("/preview/build", { text, ...id ? { id, revision } : {}, row, ...read }, { allow });
        if (asked !== mine) state = await request("/preview/build/cancel", {});
      } catch (error) { if (asked === mine) refused = error.message; }
      if (asked === mine) asked = null;
      follow();
    },
    async stop() {
      if (asked) asked = null; else state = await request("/preview/build/cancel", {});
      changed();
    },
  };
}
