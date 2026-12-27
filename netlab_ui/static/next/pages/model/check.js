// What NetLab says about the text while a person changes it. Only the newest text counts: a question that is under way
// is answered to its end, because the reader of the server would start anew after a stop, and then the newest one goes.
import { emptyAnswer } from "../../editing/view.js";
import { readWith } from "./inputs.js";

/** How many runs of a study are built after each change. */
const most = 40;
/** What tells one question from another. */
export const keyOf = ({ text, id, revision, row, upto, chosen, opening }) => JSON.stringify([text, id, revision, row, upto, chosen, opening]);
const blank = text => !text.replace(/^\s*#.*$/gm, "").trim();

/**
 * `question()` is what the page shows: { text, id, revision, row, upto, files, chosen, opening }, where `chosen` has the libraries and
 * results that it is read with, `upto` is the number of steps
 * after which it stops, and `opening` tells one opening of a file from the next. `onAnswer` gets { answer } for a network, or
 * { issues } for a text that NetLab refuses, and `onWait` is called when a question begins or ends. The other runs of a
 * study are built one after another, and `onRow(row, issue)` tells of each, with null for a good one. The server stops
 * such a build when anything else is asked, and then it is asked for again.
 */
export function createCheck(request, question, { onAnswer, onWait, onRow }) {
  let round = 0, read = null, wanted = null, answered = null, timer = null, busy = false, settled = [];

  async function ask({ text, id, revision, row, upto, files, chosen }, path = "/preview/drawing") {
    if (blank(text)) return { answer: emptyAnswer() };
    try {
      const read = await readWith(request, { text, files, id, chosen });
      return { read, answer: await request(path, { text, ...id ? { id, revision } : {}, row, ...upto == null ? {} : { upto }, ...read }) };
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
        if (mine !== round || keyOf(asked) !== keyOf(question())) return;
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
      if (asked.key !== keyOf(question())) continue;
      if (!said.lost) { answered = asked.key; read = said.read ?? null; }
      onAnswer(said);
      last = { question: asked.question, rows: said.answer?.rows?.length ?? 0 };
    }
    busy = false;
    onWait();
    for (const done of settled.splice(0)) done();
    if (last?.rows > 1) others(last.question, last.rows);
  }

  return {
    /** The files that the answered text was read with, in the versions that NetLab has read, or null without an answer. */
    get read() { return answered === null ? null : read; },
    get waiting() { return busy || wanted !== null; },
    /** Resolves when NetLab has answered about the newest text. */
    async settled() { while (this.waiting) await new Promise(done => { settled.push(done); }); },
    /** Asks about what the page shows now, after `delay` milliseconds without another change. */
    start(delay = 0) {
      const now = question(), asked = keyOf(now);
      if (asked === answered) { wanted = null; for (const done of settled.splice(0)) done(); return; }
      answered = null;
      if (wanted?.key !== asked) wanted = { key: asked, question: now };
      clearTimeout(timer);
      timer = setTimeout(run, delay);
    },
    /** Asks again when files that the answered text was read with have another version now, and gives their names. */
    async look() {
      const before = answered, now = question();
      if (before === null || read === null || this.waiting) return [];
      const next = await readWith(request, now).catch(() => null);
      if (answered !== before || JSON.stringify(next) === JSON.stringify(read)) return [];
      const old = new Set(Object.values(read).flat().map(one => `${one.id} ${one.revision}`)), changed = new Set(Object.values(next ?? {}).flat().filter(one => !old.has(`${one.id} ${one.revision}`)).map(one => one.id));
      answered = null;
      this.start();
      return now.files.filter(one => changed.has(one.id)).map(one => one.name);
    },
    /** Tells why NetLab refuses a text, or null, before it takes the place of the present one. */
    async refusal(text) { return (await ask({ ...question(), text, upto: null })).issues?.[0].message ?? null; },
  };
}
