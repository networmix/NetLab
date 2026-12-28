// The study that the server computes, or computed last. Its plan is written at the end, so until then the records in
// its folder lead to it, and afterwards the plan stands for them.
const folderOf = path => path.split("/").slice(0, -1).join("/");

/** Whether a run of the server has variants to set side by side. */
export const isStudy = job => Boolean(job) && (job.rows.length > 1 || Object.keys(job.rows[0]?.coordinates ?? {}).length > 0);

/** Whether a record belongs to the study that the server computes. */
export const holds = (job, record) => isStudy(job) && folderOf(record) === job.location.split("/").at(-1);

/** How many runs of a study are finished and how many it has. The job counts publications as soon as they happen,
 * including after it ends while the server is still reading the records. */
export const finished = (job, answer) => job
  ? [job.rows.filter(row => row.record).length, job.rows.length]
  : [answer.progress.total - (answer.records_unavailable?.reduce((sum, item) => sum + item.count, 0)
    ?? answer.run_status.missing ?? 0), answer.progress.total];

/** The file that opens this study now, or undefined before its first record. */
export const fileOf = (job, files) => files.find(one => holds(job, one.name));

/** The plan that stands for a record, if the project lists it instead of the record. */
export function planOf(record, files) {
  const plans = files.filter(one => one.kind === "plan" && folderOf(one.name) === folderOf(record));
  return files.some(one => one.name === record) || plans.length !== 1 ? null : plans[0].name;
}

/** Whether an answer that is still being read has fewer runs than what the page already shows of the study. */
export const behind = (shown, { progress }) => Boolean(shown && progress.running && progress.ready < shown.progress.ready);
