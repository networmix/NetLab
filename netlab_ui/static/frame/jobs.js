import { text } from "./text.js";

// The run that the server computes now. It goes on while the person is on another page, so the frame follows it.
const pause = 1000, tries = 5;  // A lost connection is tried again this often before the person is asked.
export const active = job => job?.status === "running" || job?.status === "cancelling";
export const jobState = job => ({
  running: text.run.running, cancelling: text.run.stopping, cancelled: text.run.stopped, failed: text.run.failed,
})[job?.status];

/** The page that shows the records of a run: a study has its variants side by side. */
export const shownBy = ({ rows }) => rows.length > 1 || Object.keys(rows[0]?.coordinates ?? {}).length ? "study" : "results";

/**
 * What opens after a run: { page, state, missing }, or null without any record. `then` names a page in place of the
 * results, see `app.run`. When the row that it is about has no record, `missing` is its name and the other rows open.
 */
export function outcome(job, then) {
  const paths = job.rows.filter(row => row.record), mine = then?.row ? paths.find(row => row.name === then.row) : paths[0];
  if (!paths.length) return null;
  const { path: record, content_sha256: revision } = (mine ?? paths[0]).record;
  if (then && mine) return { missing: null, page: then.page, state: { ...then.state, record, revision } };
  return { missing: mine ? null : then.row, page: shownBy(job), state: { record, revision } };
}

/** Whether a page itself shows how much of a run is ready. Only the study of its records does. */
export function tellsHowMuch(job, { page, state }) {
  const folder = path => path.split("/").slice(0, -1).join("/");
  return page === "study" && Boolean(state.record) && job.rows.some(row => row.record && folder(row.record.path) === folder(state.record));
}

/** The result of a job in the frame, even when its records open elsewhere. A stopped one tells how much of it is there. */
export function jobMessage(job, found) {
  if (job.status === "cancelled") return `${jobState(job)} · ${text.run.ready(job.rows.filter(row => row.record).length, job.rows.length)}`;
  if (job.status === "failed") return [jobState(job), job.reason ?? (!found ? text.run.none : null)].filter(Boolean).join(" · ");
  if (job.reason != null) return job.reason;
  if (!found) return text.run.none;
  if (found.missing) return text.run.without(found.missing);
  const statuses = job.rows.filter(row => row.record).map(row => row.status);
  if (!statuses.some(status => text.record.status[status])) {
    return job.model ? text.run.result(job.model, text.run.status.completed) : text.run.done;
  }
  const file = job.source ?? job.model;
  if (statuses.length === 1) {
    return file ? text.run.result(file, text.run.status[statuses[0]]) : `${text.record.status[statuses[0]]}.`;
  }
  const summary = Object.entries(text.run.status).flatMap(([status, label]) => {
    const count = statuses.filter(value => value === status).length;
    return count ? [`${count} ${label.toLowerCase()}`] : [];
  }).join(" · ");
  return text.run.result(file, summary);
}

/**
 * `job` is the run that the server had when the page was opened. `onChange` is called with every new state,
 * `onRecord(path, job)` when the first record can be opened, `onEnd(job)` at the end, and `onLost(again)` when the
 * server does not answer.
 */
export function createJobs({ request, stream }, job, { onChange, onRecord, onEnd, onLost, wait = pause }) {
  let known = null, wanted = null;  // The run whose first record was told, and the row that it is about.
  let watching = new AbortController();
  let reading = performance.now(), submitting = null, stopping = null;
  const record = () => job.rows.find(row => row.record && (wanted === null || row.name === wanted))?.record.path;

  async function accept(next, signal) {
    if (signal.aborted || next.id !== job?.id || next.revision < job.revision) return;
    job = next;
    reading = performance.now();
    if (known !== job.id && record()) { known = job.id; await onRecord(record(), job, signal); }
    if (!signal.aborted) onChange();
  }

  async function follow(signal) {
    if (signal.aborted) return;
    const { id } = job;
    for (let left = tries; left && active(job) && !signal.aborted; left -= 1) {
      try {
        for await (const next of stream(`/jobs/${encodeURIComponent(id)}/events`, { signal })) {
          if (signal.aborted) return;
          left = tries;
          await accept(next, signal);
        }
      } catch { /* The next try tells whether the server is there. */ }
      if (active(job) && !signal.aborted) await new Promise(done => { setTimeout(done, wait); });
    }
    if (signal.aborted) return;
    if (active(job)) onLost(() => follow(signal)); else onEnd(job);
  }

  function replace(next, row = null, cancelling = null) {
    watching.abort();
    watching = new AbortController();
    job = next;
    reading = performance.now();
    submitting = null;
    stopping = cancelling;
    known = null;
    wanted = row;
    onChange();
    if (active(job)) follow(watching.signal);
    else if (job) onEnd(job);
  }
  if (active(job)) follow(watching.signal);

  async function cancel() {
    const cancelling = stopping, { signal } = watching, { id } = job;
    try {
      await accept(await request(`/jobs/${encodeURIComponent(id)}/cancel`, {}, { signal }), signal);
    } finally {
      if (stopping === cancelling) { stopping = null; onChange(); }
    }
  }

  return {
    get job() { return job; },
    get id() { return job?.id; },
    get model() { return job?.model; },
    get running() { return active(job); },
    get preparing() { return submitting !== null; },
    get stopping() { return submitting?.stop || stopping !== null || job?.status === "cancelling"; },
    get source() { return submitting ? submitting.source : job?.model; },
    get elapsed() { return Math.floor((job?.elapsed_seconds ?? 0) + (active(job) ? (performance.now() - reading) / 1000 : 0)); },
    /** How many runs have finished, and how many there are. */
    get progress() {
      const rows = job?.rows ?? [];
      return [rows.filter(row => ["published", "failed", "cancelled"].includes(row.state)).length, rows.length];
    },
    /** Takes the run of a newly opened project, including one that has already finished. */
    replace: next => replace(next),
    /** Starts the run of a saved file: { model: … } or { study: … }. `row` is the only one whose record is told. */
    async start(body, row = null, source = null) {
      if (submitting) return;
      const { signal } = watching;
      const sending = submitting = { source, stop: false };
      onChange();
      try {
        const next = await request("/jobs", body);
        if (signal.aborted) return;
        const cancelling = sending.stop && next.status === "running" ? {} : null;
        replace(next, row, cancelling);
        if (cancelling) await cancel();
      } finally {
        if (submitting === sending) { submitting = null; onChange(); }
      }
    },
    async stop() {
      if (submitting) {
        if (!submitting.stop) { submitting.stop = true; onChange(); }
        return;
      }
      if (!active(job) || stopping || job.status === "cancelling") return;
      stopping = {};
      onChange();
      await cancel();
    },
  };
}
