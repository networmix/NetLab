// A run goes on in the server. The page follows it through lost connections and tells its first record once.
import assert from "node:assert/strict";
import test from "node:test";
import { createJobs, jobMessage, outcome, shownBy, tellsHowMuch } from "../../../netlab_ui/static/frame/jobs.js";

const row = (n, more = {}) => ({ id: `r${n}`, name: `m-${n}`, coordinates: { load: n }, state: "pending", ...more });
const done = n => row(n, { state: "published", record: { path: `results/${n}.run.json`, content_sha256: `revision-${n}` } });
const state = (revision, status, ...rows) => ({ id: "j", revision, status, reason: null, rows });
const settle = () => new Promise(resolve => { setTimeout(resolve, 20); });
/** Waits until something holds. A busy computer takes longer for it, so the time is not a part of the test. */
async function until(holds) { for (let left = 200; left && !holds(); left -= 1) await settle(); }

function follow(streams, first = null) {
  const said = [], asked = [];
  async function* stream(path) {
    asked.push(path);
    const next = streams.shift();
    if (!next) throw new Error("Connection lost");
    yield* next;
  }
  const request = async (path, body) => { asked.push([path, body]); return path === "/jobs" ? state(0, "running", row(1), row(2)) : state(9, "cancelling", row(1), row(2)); };
  const jobs = createJobs({ request, stream }, first, {
    wait: 0, onChange: () => said.push(jobs.progress.join("/")), onRecord: async path => said.push(path), onEnd: job => said.push(job.status), onLost: again => { said.push("lost"); jobs.again = again; },
  });
  return { jobs, said, asked };
}

test("a run is followed to its end, and its first record is told once", async () => {
  const { jobs, said } = follow([[state(1, "running", done(1), row(2))], [state(1, "running", done(1), row(2)), state(2, "completed", done(1), done(2))]]);
  assert.equal(jobs.running, false);
  await jobs.start({ study: {} });
  assert.equal(jobs.running, true);
  await until(() => said.includes("completed"));
  assert.deepEqual(said, ["0/0", "0/2", "results/1.run.json", "1/2", "1/2", "2/2", "completed"]);
  assert.equal(jobs.running, false);
});

test("a run that is asked for one row of a study tells the record of that row", async () => {
  const { jobs, said } = follow([[state(1, "running", done(1), row(2)), state(2, "completed", done(1), done(2))]]);
  await jobs.start({ study: {} }, done(2).name);
  await until(() => said.includes("completed"));
  assert.deepEqual(said.filter(one => one.endsWith(".json")), [done(2).record.path]);
});

test("a run of the time before the page was opened is followed too", async () => {
  const { said } = follow([[state(5, "failed", row(1))]], state(4, "running", row(1)));
  await until(() => said.includes("failed"));
  assert.deepEqual(said, ["0/1", "failed"]);
});

test("another project takes its own run and drops a late result of the old one", async () => {
  const first = state(1, "running", row(1)), next = { ...first, id: "next" };
  const heard = [];
  let release, oldSignal;
  async function* stream(path, { signal }) {
    if (path === "/jobs/j/events") {
      oldSignal = signal;
      yield state(2, "running", done(1));
      yield state(3, "completed", done(1));
    } else {
      yield { ...state(2, "completed", done(2)), id: "next" };
    }
  }
  const jobs = createJobs({ stream }, first, {
    onChange() {},
    async onRecord(path, job) {
      if (job.id === first.id) await new Promise(done => { release = done; });
      else heard.push(path);
    },
    onEnd: job => heard.push(job.id),
    onLost: () => heard.push("lost"),
  });
  await until(() => release);
  jobs.replace(next);
  assert.equal(oldSignal.aborted, true);
  await until(() => heard.includes("next"));
  release();
  await settle();
  assert.deepEqual(heard, [done(2).record.path, "next"]);
  jobs.replace({ ...state(2, "completed", done(3)), id: "finished" });
  jobs.replace(null);
  assert.deepEqual(heard, [done(2).record.path, "next", "finished"]);
  assert.equal(jobs.running, false);
});

test("a server that does not answer is tried again and then told", async () => {
  const { jobs, said, asked } = follow([], state(1, "running", row(1)));
  await until(() => said.length);
  assert.deepEqual([said, asked.length, jobs.running], [["lost"], 5, true]);
  jobs.again();
  await until(() => said.length > 1);
  assert.equal(asked.length, 10);
});

test("a run that is being stopped takes no older state", async () => {
  const { jobs, asked } = follow([[]], state(3, "running", row(1), row(2)));
  await jobs.stop();
  assert.deepEqual([asked.at(-1)[0], jobs.stopping, jobs.running], ["/jobs/j/cancel", true, true]);
});

test("Stop during preparation cancels only the returned active job, once", async () => {
  for (const status of ["running", "completed", "replaced"]) {
    const asked = [];
    let launched;
    const request = async path => {
      asked.push(path);
      if (path === "/jobs") return new Promise(resolve => { launched = resolve; });
      return state(1, "cancelled", row(1));
    };
    async function* stream() { yield state(0, "running", row(1)); }
    const jobs = createJobs({ request, stream }, null, {
      onChange() {}, onRecord() {}, onEnd() {}, onLost() {}, wait: 0,
    });
    const pending = jobs.start({ model: {} }, null, "model.yaml");
    await jobs.stop();
    await jobs.stop();
    assert.equal(jobs.preparing, true);
    assert.equal(jobs.stopping, true);
    assert.equal(jobs.source, "model.yaml");
    assert.deepEqual(asked, ["/jobs"]);
    if (status === "replaced") jobs.replace(null);
    launched({ ...state(0, status === "completed" ? status : "running", row(1)), model: "model.yaml" });
    await pending;
    assert.deepEqual(asked, status === "running" ? ["/jobs", "/jobs/j/cancel"] : ["/jobs"]);
    assert.equal(jobs.preparing, false);
    assert.equal(jobs.stopping, false);
  }
});

test("a study opens with its variants, and a plain model with its results", () => {
  assert.equal(shownBy(state(1, "completed", row(1))), "study");
  assert.equal(shownBy(state(1, "completed", row(1, { coordinates: {} }))), "results");
  assert.equal(shownBy(state(1, "completed", row(1, { coordinates: {} }), row(2, { coordinates: {} }))), "study");
});

test("a study without the row that was asked for names it, and opens with the rows that it has", () => {
  const then = { page: "case", row: "m-2", state: { question: "static" } }, partial = state(3, "failed", done(1), row(2, { state: "failed" })), first = "results/1.run.json";
  assert.deepEqual(outcome(partial, then), { missing: "m-2", page: "study", state: { record: first, revision: "revision-1" } });
  assert.deepEqual(outcome(state(3, "completed", done(1), done(2)), then), { missing: null, page: "case", state: { question: "static", record: "results/2.run.json", revision: "revision-2" } });
  assert.deepEqual(outcome(partial, null), { missing: null, page: "study", state: { record: first, revision: "revision-1" } });
  assert.equal(outcome(state(3, "failed", row(1), row(2)), then), null);
});


test("a completed job reports the statuses of its published records", () => {
  for (const [status, message] of Object.entries({
    completed: "Run finished", refused: "Run refused.", timeout: "Run timed out.",
    failed: "Run failed.", not_answered: "Run not answered.",
  })) {
    const job = state(1, "completed", { ...done(1), status });
    assert.equal(jobMessage(job, outcome(job)), message);
  }
  const job = state(1, "completed", { ...done(1), status: "completed" }, { ...done(2), status: "refused" });
  assert.equal(jobMessage(job, outcome(job)), "1 finished · 1 refused");
  assert.equal(jobMessage({ ...job, model: "north/gate.yaml" }, outcome(job)), "north/gate · 1 finished · 1 refused");
  const refused = { ...state(1, "completed", { ...done(1), status: "refused" }), model: "gate.yaml" };
  assert.equal(jobMessage(refused, outcome(refused)), "gate · Refused");
  const completed = { ...state(1, "completed", { ...done(1), status: "completed" }), model: "trunks.yaml" };
  assert.equal(jobMessage(completed, outcome(completed)), "trunks · Finished");
});

test("a stopped run names its state before the count of available runs", () => {
  const stopped = (...rows) => { const job = state(1, "cancelled", ...rows); return jobMessage(job, outcome(job)); };
  const left = n => row(n, { state: "cancelled" }), ready = { ...done(1), status: "completed" };
  assert.deepEqual([stopped(left(1), left(2)), stopped(ready, left(2)), stopped(left(1))], ["Stopped · 0 of 2 runs finished", "Stopped · 1 of 2 runs finished", "Stopped · 0 of 1 run finished"]);
});

test("a failed batch names its state before the recorded reason", () => {
  const job = { ...state(1, "failed", row(1)), reason: "The result folder was removed." };
  assert.equal(jobMessage(job, outcome(job)), "Failed · The result folder was removed.");
});

test("only the study of a run shows how much of it is ready", () => {
  const job = state(1, "cancelled", done(1), row(2)), shown = (page, record) => tellsHowMuch(job, { page, state: { record } });
  assert.deepEqual([shown("study", "results/1.run.json"), shown("study", "results/plan.json")], [true, true]);
  assert.deepEqual([shown("results", "results/1.run.json"), shown("study", "other/plan.json"), shown("study"), shown("model")], [false, false, false, false]);
});
