// What NetLab says about the text while a person changes it. Only the newest text counts: a question that is under way
// is answered to its end, because the reader of the server would start anew after a stop, and then the newest one goes.
import { emptyAnswer } from "../../editing/view.js";
import { readWith } from "./inputs.js";

/** How many runs of a study are built after each change. */
const most = 40;
/**
 * What an answer depends on, without the list of files that may serve it. A save gives the file another version and keeps
 * the text, so the answer stays. Another program that changes the file is noticed by the server.
 */
export const subjectOf = ({ text, id, row, upto, chosen, opening }) => ({ text, id, row, upto, chosen, opening });
/** What tells one question from another. */
export const keyOf = question => JSON.stringify(subjectOf(question));
const blank = text => !text.replace(/^\s*#.*$/gm, "").trim();

/**
 * `question()` is what the page shows: { text, id, revision, row, upto, files, chosen, opening }, where `chosen` has the libraries and
 * results that it is read with, `upto` is the number of steps
 * after which it stops, and `opening` tells one opening of a file from the next. `onAnswer` gets { answer, read } for a network, or
 * { issues, read } for a text that NetLab refuses, with the versions of the files that it was read with, and the question. `onWait` is called when a question begins or ends,
 * and `onStale` when one of those files has another version now. The other runs of a study are built one after another, and
 * so is the whole of a recipe that stops after a step. `onRow(row, issue)` tells of each, with null for a good one. The server stops
 * such a build when anything else is asked, and then it is asked for again. `onMissingRow()` selects the first
 * row after a refused drawing address. `saving()` is the save that is under way, or null.
 */
export function createCheck(request, question, { onAnswer, onWait, onRow, onStale, onMissingRow, saving = () => null }) {
  let round = 0, read = null, wanted = null, answered = null, timer = null, busy = false;

  /**
   * Asks about a text, with the version that its file has now. A save during the reading gives the file another version, and
   * NetLab then refuses the reading, which says nothing about the text. So the same is asked again.
   */
  async function ask(asked, path) {
    const { revision } = question(), said = await answerTo({ ...asked, revision }, path);
    if (!said.issues) return said;
    await saving()?.catch(() => {});
    return question().revision !== revision && keyOf(asked) === keyOf({ ...question(), row: asked.row, upto: asked.upto }) ? ask(asked, path) : said;
  }

  async function answerTo({ text, id, revision, row, upto, files, chosen }, path = "/preview/drawing") {
    if (blank(text)) return { answer: emptyAnswer(), read: null };
    let read = null;
    try {
      read = await readWith(request, { text, files, id, chosen });
      return { read, answer: await request(path, { text, ...id ? { id, revision } : {}, row, ...upto == null ? {} : { upto }, ...read }) };
    } catch (error) {
      // Without an answer about the text itself, the next look at the page asks again.
      return error.issues?.length ? { read, issues: error.issues } : { read, issues: [{ message: error.message, places: [] }], lost: true, stopped: error.code === "cancelled", missingRow: error.code === "row_not_found" };
    }
  }

  /** Builds the runs that are not on the screen, until the text changes. */
  async function others(asked, rows, shown) {
    const mine = round += 1;
    // The run on the screen comes first when its network was made only up to a step.
    const others = Array.from({ length: Math.min(rows, most) }, (_, row) => row).filter(row => row !== shown);
    for (const row of [...asked.upto == null ? [] : [shown], ...others]) {
      let said;
      do {
        said = await ask({ ...asked, row, upto: null }, "/preview/row");
        if (mine !== round || keyOf(asked) !== keyOf(question())) return;
      } while (said.stopped);
      if (said.lost && row !== shown) return;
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
      if (said.missingRow && asked.question.row !== 0) { onMissingRow(); continue; }
      if (!said.lost) { answered = asked.key; read = said.read; }
      onAnswer(said, asked.question);
      last = { question: asked.question, rows: said.answer?.rows?.length ?? 0, whole: Boolean(said.answer) && asked.question.upto != null, shown: said.answer?.row ?? asked.question.row };
    }
    busy = false;
    onWait();
    if (last?.rows > 1 || last?.whole) others(last.question, last.rows, last.shown);
  }

  return {
    get waiting() { return busy || wanted !== null; },
    /** Asks about what the page shows now, after `delay` milliseconds without another change. */
    start(delay = 0) {
      const now = question(), asked = keyOf(now);
      if (asked === answered) { wanted = null; return; }
      answered = null;
      if (wanted?.key !== asked) wanted = { key: asked, question: now };
      clearTimeout(timer);
      timer = setTimeout(run, delay);
    },
    /** Asks once more about the same text, because NetLab can say something else now. */
    again() { answered = null; this.start(); },
    /** Asks again when files that the answered text was read with have another version now, and gives their names. */
    async look() {
      const before = answered, now = question();
      if (before === null || read === null || this.waiting) return [];
      const next = await readWith(request, now).catch(() => null);
      if (answered !== before || JSON.stringify(next) === JSON.stringify(read)) return [];
      const old = new Set(Object.values(read).flat().map(one => `${one.id} ${one.revision}`)), changed = new Set(Object.values(next ?? {}).flat().filter(one => !old.has(`${one.id} ${one.revision}`)).map(one => one.id));
      answered = null;
      onStale();
      this.start();
      return now.files.filter(one => changed.has(one.id)).map(one => one.name);
    },
    /** Tells why NetLab refuses a text, or null, before it takes the place of the present one. */
    async refusal(text) { return (await ask({ ...question(), text, upto: null })).issues?.[0].message ?? null; },
  };
}
