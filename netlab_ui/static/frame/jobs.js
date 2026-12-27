import { text } from "./text.js";

// The run that the server computes now. It goes on while the person is on another page, so the frame follows it.
const pause = 1000, tries = 5;  // A lost connection is tried again this often before the person is asked.
const active = job => job?.status === "running" || job?.status === "cancelling";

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

/** The result of a job in the frame, even when its records open elsewhere. */
export function jobMessage(job, found) {
  if (job.reason != null) return job.reason;
  if (!found) return text.run.none;
  if (found.missing) return text.run.without(found.missing);
  const statuses = job.rows.filter(row => row.record).map(row => row.status);
  if (statuses.length === 1 && text.record.status[statuses[0]]) return `${text.record.status[statuses[0]]}.`;
  if (!statuses.some(status => text.record.status[status])) return text.run.done;
  return Object.entries(text.run.status).flatMap(([status, label]) => {
    const count = statuses.filter(value => value === status).length;
    return count ? [`${count} ${label}`] : [];
  }).join(" · ");
}

/**
 * `job` is the run that the server had when the page was opened. `onChange` is called with every new state,
 * `onRecord(path, job)` when the first record can be opened, `onEnd(job)` at the end, and `onLost(again)` when the
 * server does not answer.
 */
export function createJobs({ request, stream }, job, { onChange, onRecord, onEnd, onLost, wait = pause }) {
  let known = null, wanted = null;  // The run whose first record was told, and the row that it is about.
  const record = () => job.rows.find(row => row.record && (wanted === null || row.name === wanted))?.record.path;

  async function accept(next) {
    if (job && (next.id !== job.id || next.revision < job.revision)) return;
    job = next;
    if (known !== job.id && record()) { known = job.id; await onRecord(record(), job); }
    onChange();
  }

  async function follow() {
    const { id } = job;
    for (let left = tries; left && active(job) && job.id === id; left -= 1) {
      try {
        for await (const next of stream(`/jobs/${encodeURIComponent(id)}/events`)) { left = tries; await accept(next); }
      } catch { /* The next try tells whether the server is there. */ }
      if (active(job)) await new Promise(done => { setTimeout(done, wait); });
    }
    if (job.id !== id) return;
    if (active(job)) onLost(follow); else onEnd(job);
  }
  if (active(job)) follow();

  return {
    get running() { return active(job); },
    get stopping() { return job?.status === "cancelling"; },
    /** How many runs have finished, and how many there are. */
    get progress() { return [job.rows.filter(row => row.state === "published").length, job.rows.length]; },
    /** Starts the run of a saved file: { model: … } or { study: … }. `row` is the only one whose record is told. */
    async start(body, row = null) {
      wanted = row;
      job = await request("/jobs", body);
      onChange();
      follow();
    },
    async stop() { await accept(await request(`/jobs/${encodeURIComponent(job.id)}/cancel`, {})); },
  };
}
