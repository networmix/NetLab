// What a person starts belongs to the file that was open then, also when they open another one before it is ready.
import assert from "node:assert/strict";
import test from "node:test";
import { createDraft } from "../../../netlab_ui/static/next/frame/draft.js";
import { createVisit } from "../../../netlab_ui/static/next/frame/visit.js";
import { showChanges } from "../../../netlab_ui/static/next/pages/model/changes.js";
import { run } from "../../../netlab_ui/static/next/pages/model/run.js";
import { save } from "../../../netlab_ui/static/next/pages/model/save.js";

const library = { id: "lib", name: "lib.yaml", kind: "model" }, model = "network: {nodes: {A: {}}}\n";

/** The file A is open and is read with a library, whose version comes when the test lets it. */
async function opened() {
  const draft = createDraft(), sent = [], started = [];
  let give;
  const request = (path, body) => {
    if (path === "/source") return Promise.resolve({ text: model, revision: `of ${body.id}` });
    if (path === "/input") return new Promise(done => { give = () => done({ revision: "1" }); });
    sent.push([path, body]);
    return Promise.resolve({ total: 0, changes: [], revision: "new" });
  };
  const visit = createVisit(request), app = { draft, request, state: { libraries: "lib.yaml" }, files: { beside: () => [library] }, say() {}, run: async body => { started.push(body); } };
  const open = name => draft.open({ id: name }, `${name}.yaml`, createVisit(request));
  await open("A");
  return { app, draft, sent, started, visit, open, give: async () => { while (!give) await new Promise(setImmediate); give(); } };
}

test("a run does not start for a file that was opened after it was asked for", async () => {
  const { app, started, visit, open } = await opened();
  let answer;
  const asked = run(app, () => new Promise(done => { answer = () => done({ valid: true, questions: [{ name: "q", type: "placement" }], study: false }); }), {}, visit);
  await open("B");
  answer();
  await asked;
  assert.deepEqual(started, []);
});

test("a text that is changed while another file is read stays", async () => {
  const { draft, open } = await opened(), reading = open("B");
  draft.edit(`${model}# mine\n`);
  await assert.rejects(reading);
  assert.deepEqual([draft.file, draft.text, draft.changed], ["A.yaml", `${model}# mine\n`, true]);
});

test("the changes of a file are not those of another file with the same text", async () => {
  const { app, sent, open, give } = await opened(), asked = showChanges(app, 0, String);
  await open("B");
  await give();
  await asked;
  assert.deepEqual(sent, []);
});

test("a text is saved only into its own file", async () => {
  const { app, draft, sent, visit, open, give } = await opened();
  draft.edit(`${model}# mine\n`);
  const asked = save(app, visit);
  await open("B");
  await give();
  await asked.catch(() => {});
  assert.deepEqual(sent.map(([, { id, revision }]) => [id, revision]), [["A", "of A"]]);
  assert.deepEqual([draft.file, draft.saved, draft.revision], ["B.yaml", model, "of B"]);
});

test("a draft tells another opening from the same text and from a new name", async () => {
  const { draft, open } = await opened(), first = draft.opening;
  await draft.save(async () => ({ file: "copy.yaml", id: "copy", revision: "1" }));
  assert.equal(draft.opening, first);
  await open("B");
  assert.notEqual(draft.opening, first);
});
