// The header of a result offers another run of its model once the saved file is checked.
import assert from "node:assert/strict";
import { test } from "node:test";

import { createRecordRun } from "../../../netlab_ui/static/frame/record-run.js";

const record = { source: { id: "net", read: {} } };
const refused = code => Object.assign(new Error("The operation was cancelled."), { code });
/** A header whose checks of the file give these answers in turn. */
function header(answers, started = []) {
  const place = new AbortController(), asked = [];
  const request = async path => {
    asked.push(path);
    if (path === "/input") return { revision: "one" };
    const answer = answers.shift();
    if (answer instanceof Error) throw answer;
    return answer;
  };
  const run = createRecordRun(request, async body => { started.push(body); }, () => {}, { pause: 0 });
  return { place, asked, run, check: () => run.check(record.source, place.signal), action: () => run.action(record, record.source, place.signal, false, false) };
}

test("a check that gave way to another reading is asked again, and then the model can run", async () => {
  const started = [], one = header([refused("cancelled"), refused("cancelled"), { study: false, questions: ["q"] }], started);
  assert.deepEqual(one.action().status, ["Checking the model"], "nothing has failed before the check");
  const checking = one.check();
  assert.deepEqual([one.action().disabled, one.action().about], [true, "Checking the model"]);
  await checking;
  assert.equal(one.asked.filter(path => path === "/preview/file").length, 3);
  assert.deepEqual([one.action().disabled, one.action().about, one.action().label], [false, null, "Run"]);
  await one.action().run();
  assert.deepEqual(started, [{ model: { id: "net", revision: "one" } }]);
});

test("a check that is refused says why, and one of a page that was left is not asked again", async () => {
  const broken = header([refused("timeout")]);
  await broken.check();
  assert.deepEqual([broken.action().disabled, broken.action().about], [true, "The operation was cancelled."]);
  const left = header([refused("cancelled"), { study: false, questions: ["q"] }]), checking = left.check();
  left.place.abort();
  await checking;
  assert.ok(left.asked.filter(path => path === "/preview/file").length <= 1);
});

test("a check holds for the revision of the file that it has read", async () => {
  const one = header([{ study: false, questions: ["q"] }]), { source } = record, { signal } = one.place;
  assert.equal(one.run.checked(source, signal, "one"), false);
  await one.check();
  assert.deepEqual(["one", "two"].map(revision => one.run.checked(source, signal, revision)), [true, false]);
});

test("the Run label counts the rows of the checked source study", async () => {
  const started = [], one = header([{ study: true, rows: 9, questions: [] }], started);
  await one.check();
  assert.equal(one.action().label, "Run 9");
  await one.action().run();
  assert.deepEqual(started, [{ study: { id: "net", revision: "one" } }]);
});

test("in a study of several files the file of the chosen run can run", async () => {
  const files = ["small", "large"].map(id => ({ id, name: `${id}.yaml`, read: {}, rows: [id] }));
  const study = { study: { name: "sizes", sources: files } }, place = new AbortController(), started = [];
  const run = createRecordRun(async path => path === "/input" ? { revision: "one" } : { study: false, questions: ["q"] },
    async body => { started.push(body); }, () => {}, { pause: 0 });
  const action = source => run.action(study, source, place.signal, false, false);
  await run.check(undefined, place.signal);
  assert.deepEqual([action().status, action().about, action().disabled], [["Choose a run of the study."], "Choose a run of the study.", true]);
  for (const file of files) {
    await run.check(file, place.signal);
    assert.deepEqual([action(file).status, action(file).disabled], [["✓ No errors", "Saved"], false]);
    await action(file).run();
  }
  assert.deepEqual(started.map(one => one.model.id), ["small", "large"]);
  assert.deepEqual(action(files[0]).status, ["Checking the model"], "what was checked is of the other file");
  const missing = action({ name: "gone.yaml", id: null });
  assert.deepEqual([missing.status, missing.about, missing.sourceUnavailable], [["Unavailable"], null, true]);
});
