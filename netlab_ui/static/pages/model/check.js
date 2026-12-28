// What NetLab says about the text while a person changes it. Only the newest text counts: a question that is under way
// is answered to its end while the draft is open, except when the person chooses another variant.
import { emptyAnswer } from "../../editing/view.js";
import { readWith } from "./inputs.js";

/** How many runs of a study are built after each change. */
const rowsToCheck = (rows, all = false) => all ? rows : Math.min(rows, 40);
/**
 * What an answer depends on, without the list of files that may serve it. A save gives the file another version and keeps
 * the text, so the answer stays. Another program that changes the file is noticed by the server.
 */
export const subjectOf = ({ text, id, row, upto, chosen, opening }) => ({ text, id, row, upto, chosen, opening });
/** What tells one question from another. */
export const keyOf = question => JSON.stringify(subjectOf(question));
export const variantsKey = question => keyOf({ ...question, row: undefined, upto: null });
const blank = text => !text.replace(/^\s*#.*$/gm, "").trim();

/**
 * `question()` is what the page shows: { text, id, revision, row, upto, files, chosen, opening }, where `chosen` has the libraries and
 * results that it is read with, `upto` is the number of steps
 * after which it stops, and `opening` tells one opening of a file from the next. `onAnswer` gets { answer, read } for a network, or
 * { issues, read } for a text that NetLab refuses, with the versions of the files that it was read with, and the question. `onWait` is called when a question begins or ends,
 * and `onStale` when one of those files has another version now. The other runs of a study are built one after another, and
 * so is the whole of a recipe that stops after a step. `onRow(row, issue, answer)` tells of each, with no issue for a good one. The server stops
 * a background build to give way to a foreground request. A break in the connection is retried once. Rows without an
 * answer are left unchecked. `onMissingRow()` selects the first
 * row after a refused drawing address. `saving()` is the save that is under way, or null. When `hasVariants()`
 * says the text may declare a batch, `onVariants(rows, key)` gets its roster before the drawing is built.
 */
export function createCheck(request, question, { onAnswer, onWait, onRow, onStale, onMissingRow,
  allRows = () => false, saving = () => null, hasVariants = () => false, onVariants }) {
  let read = null, wanted = null, answered = null, timer = null, busy = false, place = null, watching = null, draft = null, pending = null;
  let rosterKey = null, drawing = null;
  const where = () => place?.aborted ? watching : place;
  const used = () => !place?.aborted || Boolean(watching && !watching.aborted);
  const at = (signal, allow) => (path, body) => request(path, body, { signal, allow });

  /**
   * Asks about a text, with the version that its file has now. A save during the reading gives the file another version, and
   * NetLab then refuses the reading, which says nothing about the text. So the same is asked again.
   */
  async function ask(asked, path, send = request) {
    const { revision } = question(), said = await answerTo({ ...asked, revision }, path, send);
    if (!said.issues) return said;
    await saving()?.catch(() => {});
    return question().revision !== revision && keyOf(asked) === keyOf({ ...question(), row: asked.row, upto: asked.upto }) ? ask(asked, path, send) : said;
  }

  async function answerTo({ text, id, revision, row, upto, files, chosen, metricChoices, capacityComparison }, path = "/preview/drawing", send) {
    if (blank(text)) return { answer: emptyAnswer(), read: null };
    let read = null;
    try {
      read = await readWith(send, { text, files, id, chosen });
      return { read, answer: await send(path, { text, ...id ? { id, revision } : {}, row, ...upto == null ? {} : { upto },
        ...metricChoices ? { metric_choices: true } : {},
        ...path === "/preview/drawing" && capacityComparison ? { capacity_comparison: capacityComparison } : {}, ...read }) };
    } catch (error) {
      // Without an answer about the text itself, the next look at the page asks again.
      return error.issues?.length ? { read, issues: error.issues } : { read, issues: [{ message: error.message, places: [] }], lost: true, interrupted: error.unanswered, stopped: error.code === "cancelled", missingRow: error.code === "row_not_found" };
    }
  }

  /** Builds the remaining runs while this drawing is on the page. A return to Model can finish them. */
  async function others() {
    const work = pending, here = where();
    if (!work || work.place === here || here?.aborted) return;
    work.place = here;
    const current = () => used() && pending === work && where() === here && !here?.aborted && work.asked.key === answered && answered === keyOf(question());
    // The shared request function waits and sends again on busy. Check the place before every sending.
    const allow = () => { if (!current()) throw new DOMException("The drawing has changed or closed.", "AbortError"); };
    const send = at(here, allow);
    while (work.rows.length && current()) {
      const [row] = work.rows;
      const metricChoices = work.whole && row === work.shown;
      const asked = { ...work.asked.question, row, upto: null, metricChoices };
      let said, retried = false;
      while (true) {
        said = await ask(asked, "/preview/row", send);
        if (!current()) return;
        if (said.stopped) continue;
        if (!said.interrupted || retried) break;
        retried = true;
      }
      work.rows.shift();
      const same = JSON.stringify(said.read) === work.inputs;
      if (row !== work.shown && (said.lost || !same)) continue;
      const answer = same ? said.answer : null;
      const issue = said.issues?.[0] ?? answer?.report_issues?.[0] ?? null;
      onRow(row, issue, answer);
    }
  }

  async function run() {
    if (busy || !used()) return;
    busy = true;
    pending = null;
    onWait();
    let last = null;
    while (wanted !== null && used()) {
      const asked = wanted;
      if (asked.draft?.aborted) { wanted = null; continue; }
      const roster = variantsKey(asked.question), study = hasVariants();
      if (study && roster !== rosterKey && !asked.said) {
        const { answer } = await ask({ ...asked.question, row: undefined, upto: null }, "/preview/variants", at(asked.draft));
        if (answer && !asked.draft?.aborted && roster === variantsKey(question())) {
          rosterKey = roster;
          onVariants(answer.rows ?? [], roster);
        }
        if (wanted !== asked) continue;
        if (!used()) break;
      }
      const controller = study ? new AbortController() : null;
      const signal = !controller ? asked.draft : asked.draft ? AbortSignal.any([asked.draft, controller.signal]) : controller.signal;
      drawing = controller && { asked, roster, controller };
      const said = asked.said ?? await ask(asked.question, undefined, at(signal));
      drawing = null;
      if (wanted !== asked) continue;
      if (!used() && !asked.draft?.aborted) {
        // Keep the answer for Model, where choosing a row or opening its card can change the address.
        if (!said.lost) asked.said = said;
        break;
      }
      wanted = null;
      // The person may have opened another file, and then nobody asks about this one any more.
      if (asked.draft?.aborted || asked.key !== keyOf(question())) continue;
      if (said.missingRow && asked.question.row !== 0) { onMissingRow(); continue; }
      if (!said.lost) { answered = asked.key; read = said.read; }
      onAnswer(said, asked.question);
      last = { asked, inputs: JSON.stringify(said.read), rows: said.answer?.rows?.length ?? 0, whole: Boolean(said.answer) && asked.question.upto != null, shown: said.answer?.row ?? asked.question.row };
    }
    busy = false;
    if (used()) onWait();
    if (last && !last.asked.draft?.aborted && (last.rows > 1 || last.whole)) {
      const { asked, inputs, rows, whole, shown } = last;
      // The run on the screen comes first when its network was made only up to a step.
      const count = rowsToCheck(rows, allRows(asked.question));
      const remaining = Array.from({ length: count }, (_, row) => row).filter(row => row !== shown);
      if (whole) remaining.unshift(shown);
      pending = { asked, inputs, shown, whole, rows: remaining };
      others();
    }
  }

  return {
    get waiting() { return busy || wanted !== null; },
    /** Whether NetLab has said something about the text on the page. A request that broke off says nothing. */
    get answered() { return !this.waiting && answered !== null && answered === keyOf(question()); },
    show(here, checking = null) { place = here; watching = null; draft = checking; this.start(); },
    /** The results of this draft also offer to run it. */
    watch(here) { watching = here; this.start(); },
    /** Asks about what the page shows now, after `delay` milliseconds without another change. */
    start(delay = 0) {
      if (!used() || draft?.aborted) return;
      const now = question(), asked = keyOf(now);
      if (asked === answered) { wanted = null; others(); return; }
      answered = null;
      if (wanted?.key !== asked || wanted.draft !== draft) {
        wanted = { key: asked, question: { ...now }, draft };
        if (drawing?.asked.draft === draft && drawing?.roster === variantsKey(now) && drawing.asked.question.row !== now.row) {
          drawing.controller.abort();
        }
      }
      clearTimeout(timer);
      timer = setTimeout(run, delay);
    },
    /** Asks once more about the same text, because NetLab can say something else now. */
    again() { answered = null; this.start(); },
    /** Asks again when files that the answered text was read with have another version now, and gives their names. */
    async look() {
      const before = answered, now = question(), here = where();
      if (!used() || before === null || read === null || this.waiting) return [];
      const next = await readWith(at(here), now).catch(() => null);
      if (here?.aborted || answered !== before || JSON.stringify(next) === JSON.stringify(read)) return [];
      const old = new Set(Object.values(read).flat().map(one => `${one.id} ${one.revision}`)), changed = new Set(Object.values(next ?? {}).flat().filter(one => !old.has(`${one.id} ${one.revision}`)).map(one => one.id));
      answered = null;
      rosterKey = null;
      onStale();
      this.start();
      return now.files.filter(one => changed.has(one.id)).map(one => one.name);
    },
    /** Tells why NetLab refuses a text, or null, before it takes the place of the present one. */
    async refusal(text) { return (await ask({ ...question(), text, upto: null }, undefined, at(place))).issues?.[0].message ?? null; },
  };
}
