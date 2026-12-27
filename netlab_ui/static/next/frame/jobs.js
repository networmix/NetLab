// The run that the server computes now. It goes on while the person is on another page, so the frame follows it.
const pause = 1000, tries = 5;  // A lost connection is tried again this often before the person is asked.
const active = job => job?.status === "running" || job?.status === "cancelling";

/** The page that shows the records of a run: a study has its variants side by side. */
export const shownBy = ({ rows }) => rows.length > 1 || Object.keys(rows[0]?.coordinates ?? {}).length ? "study" : "results";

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
