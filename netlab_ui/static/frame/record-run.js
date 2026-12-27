// A result names the model that was run. Check the saved source and its inputs before offering another run.
import { text } from "./text.js";

export function createRecordRun(request, start, changed, { pause = 400 } = {}) {
  let current = null;

  /** Checks the saved file. Any other reading of the server goes before this one and ends it, and then it is asked again. */
  async function preview(body, signal) {
    while (true) {
      try { return await request("/preview/file", { ...body, background: true }, { signal }); } catch (error) {
        if (error.code !== "cancelled" || signal.aborted) throw error;
        await new Promise(done => { setTimeout(done, pause); });
        signal.throwIfAborted();
      }
    }
  }

  async function check(record, signal, again = false) {
    const source = record?.source;
    if (!source?.id || !source.read || signal.aborted) return;
    if (current?.record === record && current.signal === signal && (!again || current.checking || current.starting)) return;
    const mine = current = { record, signal, body: null, rows: 0, problem: text.run.checking, checking: true, starting: false };
    changed();
    const revision = id => request("/input", { id }, { signal });
    try {
      const { id } = source;
      const [file, ...inputs] = await Promise.all([
        revision(id),
        ...Object.entries(source.read).map(async ([role, files]) => [role, await Promise.all(files.map(revision))]),
      ]);
      const body = { id, revision: file.revision, ...Object.fromEntries(inputs) };
      const { study, questions, rows } = await preview(body, signal);
      signal.throwIfAborted();
      mine.rows = study ? rows : 0;
      mine.problem = !study && !questions.length ? text.record.noQuestions : null;
      mine.body = mine.problem ? null : { [study ? "study" : "model"]: body };
    } catch (error) {
      if (signal.aborted) return;
      mine.problem = error.message;
    }
    mine.checking = false;
    if (current === mine) changed();
  }

  return {
    check,
    action(record, signal, dirty, running) {
      if (!record) return null;
      const checked = current?.record === record && current.signal === signal && !signal.aborted ? current : null;
      const problem = dirty ? text.unsaved : checked ? checked.problem : record.source?.read ? text.run.checking : text.run.sourceUnavailable;
      return {
        id: "run", label: text.run.start(checked?.rows), primary: true, disabled: running || !checked?.body || dirty || checked.starting,
        about: problem,
        status: dirty ? [text.unsaved] : checked?.body ? [text.run.good, text.saved]
          : !record.source?.read ? [text.run.sourceUnavailable] : !checked || checked.checking ? [text.run.checking]
          : problem === text.record.noQuestions ? [problem] : [text.run.checkFailed],
        async run() {
          if (!checked?.body || checked.starting || current !== checked || signal.aborted) return;
          checked.starting = true;
          changed();
          let stale = false;
          try { await start(checked.body); } catch (error) {
            stale = error.code === "conflict";
            throw error;
          } finally {
            checked.starting = false;
            if (stale && current === checked) check(record, signal, true);
            else changed();
          }
        },
      };
    },
  };
}
