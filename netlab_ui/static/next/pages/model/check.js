// What NetLab says about the text while a person changes it. Only the newest text counts: a question that is under way
// is answered to its end, because the reader of the server would start anew after a stop, and then the newest one goes.
import { emptyAnswer } from "../../editing/view.js";

/** How many runs of a study are built after each change. */
const most = 40;
const blank = text => !text.replace(/^\s*#.*$/gm, "").trim();

/** The files beside the model that a text names, such as the map of a recipe. */
export function filesNamed(text, files, own) {
  const words = new Set(text.match(/[^\s'"[\]{},]+/g) ?? []);
  return files.filter(one => ["model", "input"].includes(one.kind) && one.id !== own && words.has(one.name));
}

/**
 * `question()` is what the page shows: { text, id, revision, row, upto, files }, where `upto` is the number of steps
 * after which it stops. `onAnswer` gets { answer } for a network, or
 * { issues } for a text that NetLab refuses, and `onWait` is called when a question begins or ends. The other runs of a
 * study are built one after another, and `onRow(row, issue)` tells of each, with null for a good one. The server stops
 * such a build when anything else is asked, and then it is asked for again.
 */
export function createCheck(request, question, { onAnswer, onWait, onRow }) {
  let round = 0, wanted = null, answered = null, timer = null, busy = false, settled = [];
  const key = ({ text, id, revision, row, upto }) => JSON.stringify([text, id, revision, row, upto]);

  async function ask({ text, id, revision, row, upto, files }, path = "/preview/drawing") {
    if (blank(text)) return { answer: emptyAnswer() };
    try {
      const inputs = await Promise.all(filesNamed(text, files, id).map(async one => {
        const { revision: version } = await request("/input", { id: one.id });
        return { id: one.id, revision: version };
      }));
      return { answer: await request(path, { text, ...id ? { id, revision } : {}, row, ...upto == null ? {} : { upto }, inputs }) };
    } catch (error) {
      // Without an answer about the text itself, the next look at the page asks again.
      return error.issues?.length ? { issues: error.issues } : { issues: [{ message: error.message, places: [] }], lost: true, stopped: error.code === "cancelled" };
    }
  }

  /** Builds the runs that are not on the screen, until the text changes. */
  async function others(asked, rows) {
    const mine = round += 1;
    for (let row = 0; row < Math.min(rows, most); row += 1) {
      if (row === asked.row) continue;
      let said;
      do {
        said = await ask({ ...asked, row, upto: null }, "/preview/row");
        if (mine !== round || key(asked) !== key(question())) return;
      } while (said.stopped);
      if (said.lost) return;
      onRow(row, said.issues?.[0] ?? null);
    }
  }

  async function run() {
    if (busy) return;
    busy = true;
    round += 1;
    onWait();
    let last = null;
    while (wanted !== null) {
      const asked = wanted, said = await ask(asked.question);
      if (wanted !== asked) continue;
      wanted = null;
      // The person may have opened another file, and then nobody asks about this one any more.
      if (asked.key !== key(question())) continue;
      if (!said.lost) answered = asked.key;
      onAnswer(said);
      last = { question: asked.question, rows: said.answer?.rows?.length ?? 0 };
    }
    busy = false;
    onWait();
    for (const done of settled.splice(0)) done();
    if (last?.rows > 1) others(last.question, last.rows);
  }

  return {
    get waiting() { return busy || wanted !== null; },
    /** Resolves when NetLab has answered about the newest text. */
    async settled() { while (this.waiting) await new Promise(done => { settled.push(done); }); },
    /** Asks about what the page shows now, after `delay` milliseconds without another change. */
    start(delay = 0) {
      const now = question(), asked = key(now);
      if (asked === answered) { wanted = null; for (const done of settled.splice(0)) done(); return; }
      answered = null;
      if (wanted?.key !== asked) wanted = { key: asked, question: now };
      clearTimeout(timer);
      timer = setTimeout(run, delay);
    },
    /** Tells why NetLab refuses a text, or null, before it takes the place of the present one. */
    async refusal(text) { return (await ask({ ...question(), text, upto: null })).issues?.[0].message ?? null; },
  };
}
