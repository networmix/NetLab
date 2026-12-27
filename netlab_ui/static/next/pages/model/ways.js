// The routes over cables that NetLab suggests between two places of the text on the page. An answer belongs to the text
// that it was asked about, and is kept until that changes.
import { keyOf } from "./check.js";
import { readWith } from "./inputs.js";

/** `question()` is the same as for the check: what the page shows. */
export function createWays(request, question) {
  let about = null, held = new Map(), last = Promise.resolve();
  const now = () => {
    const key = keyOf(question());
    if (key !== about) { about = key; held = new Map(); }
    return held;
  };

  async function ask(source, destination) {
    const { text, id, revision, row, upto, files, chosen } = question(), read = await readWith(request, { text, files, id, chosen });
    return (await request("/preview/routes", { text, ...id ? { id, revision } : {}, row, ...upto == null ? {} : { upto }, ...read, source, destination })).routes;
  }

  return {
    /** Forgets all routes, after a file that the model is read with has changed. */
    forget() { about = null; },
    /** The routes that are known already, the best one first, or null. */
    known: (from, to) => now().get(JSON.stringify([from, to]))?.ways ?? null,
    /** Resolves with the routes, or with null when the text has changed before the answer. The server reads one at a time. */
    async find(from, to) {
      const mine = now(), pair = JSON.stringify([from, to]);
      if (!mine.has(pair)) {
        const one = { ways: null, asked: last.then(() => now() === mine ? ask(from, to) : null) };
        mine.set(pair, one);
        last = one.asked.then(ways => { one.ways = ways; }, () => { mine.delete(pair); });
      }
      const ways = await mine.get(pair).asked;
      return now() === mine ? ways : null;
    },
  };
}
