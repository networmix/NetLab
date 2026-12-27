// What a page writes or runs is the text that was checked, with the versions of that check.
import assert from "node:assert/strict";
import test from "node:test";
import { createDraft } from "../../../netlab_ui/static/next/frame/draft.js";
import { createSeen } from "../../../netlab_ui/static/next/frame/seen.js";
import { createSend } from "../../../netlab_ui/static/next/frame/send.js";

const read = { inputs: [], libraries: [{ id: "lib", revision: "1" }], results: [] };

/** A page with the file A open. `answer(path, body)` is what the server says. */
async function page(answer = () => ({ revision: "2" })) {
  const sent = [], draft = createDraft(), files = { project: { new_model_prefix: "p" }, pathOf: one => one.path, refresh: async () => {} };
  const request = async (path, body) => { sent.push([path, body]); return answer(path, body); };
  await draft.open({ id: "A" }, "A.yaml", { request: async () => ({ text: "a", revision: "1" }), opened() {} });
  const holds = () => ({ text: draft.text, id: draft.id, revision: draft.revision }), seen = createSeen({ holds });
  return { sent, draft, seen, holds, send: createSend({ request, draft, files, start: async body => { sent.push(["/jobs", body]); } }) };
}

test("a save and a run send the checked text and the versions of the check", async () => {
  const { sent, draft, seen, holds, send } = await page();
  draft.edit("b");
  seen.take(holds(), { text: "b", read });
  await seen.act(async mine => { await send.save(mine); await send.run(mine, { study: false, settings: { questions: [] } }); })();
  assert.deepEqual(sent, [["/save", { id: "A", text: "b", revision: "1", ...read, check: false }], ["/jobs", { model: { id: "A", revision: "2", ...read, questions: [] } }]]);
  assert.equal(draft.changed, false);
  assert.equal(seen.ready, true);
});

test("nothing is written or run when the page holds another text than at the press", async () => {
  const { sent, draft, seen, holds, send } = await page();
  seen.take(holds(), { text: "a", read });
  await seen.act(async mine => {
    draft.edit("c");
    await assert.rejects(send.save(mine), { code: "changed" });
    await assert.rejects(send.run(mine, { study: false }), /has changed/);
  })();
  assert.deepEqual(sent, []);
  assert.equal(draft.text, "c");
});

test("a run does not go on with what was typed while the text was saved", async () => {
  let typed = () => {};
  const { sent, draft, seen, holds, send } = await page(() => { typed(); return { revision: "2" }; });
  typed = () => draft.edit("c");
  draft.edit("b");
  seen.take(holds(), { text: "b", read });
  await assert.rejects(seen.act(async mine => { await send.save(mine); await send.run(mine, { study: false }); })(), /has changed/);
  assert.deepEqual(sent.map(([path]) => path), ["/save"]);
  assert.deepEqual([draft.text, draft.saved, draft.revision], ["c", "b", "2"]);
});

test("a proposed text is written only as it was checked, and is taken back when the server refuses", async () => {
  let refuse = true;
  const { sent, draft, seen, holds, send } = await page(() => { if (refuse) throw new Error("conflict"); return { revision: "2" }; });
  seen.take(holds(), { text: "a and more", read });
  await seen.act(mine => assert.rejects(send.save(mine), /conflict/))();
  assert.deepEqual([draft.text, draft.changed], ["a", false]);
  refuse = false;
  await seen.act(mine => send.save(mine))();
  assert.equal(sent[1][1].text, "a and more");
  assert.deepEqual([draft.text, draft.changed, draft.revision], ["a and more", false, "2"]);
});

test("a text that the file has already is run without a save", async () => {
  const { sent, seen, holds, send } = await page();
  seen.take(holds(), { text: "a", read });
  await seen.act(async mine => { assert.equal((await send.save(mine)).revision, "1"); await send.run(mine, { study: true }); })();
  assert.deepEqual(sent, [["/jobs", { study: { id: "A", revision: "1", ...read } }]]);
});

test("a new file gets the checked text and its own address", async () => {
  const { sent, draft, seen, holds, send } = await page(() => ({ id: "B", path: "B.yaml", revision: "9" }));
  seen.take(holds(), { text: "a", read });
  await seen.act(mine => send.save(mine, { name: "B.yaml" }))();
  assert.deepEqual(sent, [["/save", { name: "B.yaml", text: "a", new_model_prefix: "p", check: false }]]);
  assert.deepEqual([draft.file, draft.id, seen.ready], ["B.yaml", "B", true]);
});
