// What a page writes or runs is the text that was checked, with the versions of that check.
import assert from "node:assert/strict";
import test from "node:test";
import { createDraft } from "../../../netlab_ui/static/next/frame/draft.js";
import { createSeen } from "../../../netlab_ui/static/next/frame/seen.js";
import { byCheck, byFile, createSend } from "../../../netlab_ui/static/next/frame/send.js";
import { patient } from "../../../netlab_ui/static/next/frame/visit.js";

const read = { inputs: [], libraries: [{ id: "lib", revision: "1" }], results: [] };

/** A page with the file A open. `answer(path, body)` is what the server says. */
async function page(answer = () => ({ revision: "2" }), more = {}) {
  const sent = [], draft = createDraft(), files = { project: { new_model_prefix: "p" }, pathOf: one => one.path, refresh: async () => {} };
  const request = async (path, body) => { sent.push([path, body]); return answer(path, body); };
  await draft.open({ id: "A" }, "A.yaml", { request: async () => ({ text: "a", revision: "1" }), opened() {} });
  const holds = () => ({ text: draft.text, id: draft.id, revision: draft.revision }), seen = createSeen({ holds, ...more });
  return { sent, draft, seen, holds, send: createSend({ request, draft, files, start: async body => { sent.push(["/jobs", body]); } }) };
}

test("a save and a run send the checked text and the versions of the check", async () => {
  const { sent, draft, seen, holds, send } = await page();
  draft.edit("b");
  seen.take(holds(), { text: "b", read, proof: byCheck("b") });
  await seen.act(async mine => { await send.save(mine); await send.run(mine, { study: false, settings: { questions: [] } }); })();
  assert.deepEqual(sent, [["/save", { id: "A", text: "b", revision: "1", ...read, check: false }], ["/jobs", { model: { id: "A", revision: "2", ...read, questions: [] } }]]);
  assert.equal(draft.changed, false);
  assert.equal(seen.ready, true);
});

test("nothing is written or run when the page holds another text than at the press", async () => {
  const { sent, draft, seen, holds, send } = await page();
  seen.take(holds(), { text: "a", read, proof: byCheck("a") });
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
  seen.take(holds(), { text: "b", read, proof: byCheck("b") });
  await assert.rejects(seen.act(async mine => { await send.save(mine); await send.run(mine, { study: false }); })(), /has changed/);
  assert.deepEqual(sent.map(([path]) => path), ["/save"]);
  assert.deepEqual([draft.text, draft.saved, draft.revision], ["c", "b", "2"]);
});

test("a proposed text is written only as it was checked, and is taken back when the server refuses", async () => {
  let refuse = true;
  const { sent, draft, seen, holds, send } = await page(() => { if (refuse) throw new Error("conflict"); return { revision: "2" }; });
  seen.take(holds(), { text: "a and more", read, proof: byCheck("a and more") });
  await seen.act(mine => assert.rejects(send.save(mine), /conflict/))();
  assert.deepEqual([draft.text, draft.changed], ["a", false]);
  refuse = false;
  await seen.act(mine => send.save(mine))();
  assert.equal(sent[1][1].text, "a and more");
  assert.deepEqual([draft.text, draft.changed, draft.revision], ["a and more", false, "2"]);
});

test("a text that the file has already is run without a save", async () => {
  const { sent, draft, seen, holds, send } = await page();
  seen.take(holds(), { text: "a", read, proof: byFile(draft) });
  await seen.act(async mine => { assert.equal((await send.save(mine)).revision, "1"); await send.run(mine, { study: true }); })();
  assert.deepEqual(sent, [["/jobs", { study: { id: "A", revision: "1", ...read } }]]);
});

test("a new file gets the checked text and its own address", async () => {
  const { sent, draft, seen, holds, send } = await page(() => ({ id: "B", path: "B.yaml", revision: "9" }));
  seen.take(holds(), { text: "a", read, proof: byCheck("a") });
  await seen.act(mine => send.save(mine, { name: "B.yaml" }))();
  assert.deepEqual(sent, [["/save", { name: "B.yaml", text: "a", new_model_prefix: "p", check: false }]]);
  assert.deepEqual([draft.file, draft.id, seen.ready], ["B.yaml", "B", true]);
});

test("a permission to save is none to run", async () => {
  const kept = await page(undefined, { itself: () => ({ text: "a", read: null }) });
  await kept.seen.act(mine => assert.rejects(kept.send.run(mine, { study: false }), TypeError))();
  const { sent, draft, seen, holds, send } = await page();
  for (const proof of [undefined, null, true, {}, byCheck("another text")]) {
    seen.take(holds(), { text: "a", read, proof });
    await seen.act(mine => assert.rejects(send.run(mine, { study: false }), TypeError))();
  }
  // The file as it is proves nothing about another file, another version or a changed text.
  for (const one of [{ id: "B", revision: "1" }, { id: "A", revision: "0" }]) {
    seen.take(holds(), { text: "a", read, proof: byFile(one) });
    await seen.act(mine => assert.rejects(send.run(mine, { study: false }), { code: "changed" }))();
  }
  draft.edit("b");
  seen.take(holds(), { text: "b", read, proof: byFile(draft) });
  await seen.act(mine => assert.rejects(send.run(mine, { study: false }), { code: "changed" }))();
  assert.deepEqual([...kept.sent, ...sent], []);
});

test("a write that was sent is finished after its place has ended, and nothing follows it", async () => {
  let place = new AbortController(), leave = () => {};
  const { sent, draft, seen, holds, send } = await page(() => { leave(); return { revision: "2" }; }, { place: () => place.signal });
  // The person goes away, and comes back to the same page before the answer.
  leave = () => { place.abort(); place = new AbortController(); };
  draft.edit("b");
  seen.take(holds(), { text: "b", read, proof: byCheck("b") });
  await assert.rejects(seen.act(async mine => { await send.save(mine); await send.run(mine, { study: false }); })(), { code: "left" });
  assert.deepEqual([sent.map(([path]) => path), draft.saved], [["/save"], "b"]);
  // A new press has a permission of its own.
  seen.take(holds(), { text: "b", read, proof: byCheck("b") });
  await seen.act(mine => send.run(mine, { study: false }))();
  assert.deepEqual(sent.map(([path]) => path), ["/save", "/jobs"]);
});

test("a busy server gets no second request when its place has ended", async () => {
  for (const options of [{}, { name: "B.yaml" }]) {
    const place = new AbortController(), tried = [], draft = createDraft(), holds = () => ({ text: draft.text, id: draft.id, revision: draft.revision });
    await draft.open({ id: "A" }, "A.yaml", { request: async () => ({ text: "a", revision: "1" }), opened() {} });
    const request = patient(async one => { tried.push(one); place.abort(); throw Object.assign(new Error("Busy"), { code: "busy" }); }, { pause: 0 });
    const send = createSend({ request, draft, files: { project: {} }, start: assert.fail }), seen = createSeen({ holds, place: () => place.signal });
    seen.take(holds(), { text: "b", read, proof: byCheck("b") });
    await assert.rejects(seen.act(mine => send.save(mine, options))(), { code: "left" });
    assert.deepEqual([tried, draft.text], [["/save"], "a"]);
  }
});

test("a busy server gets no second request for a copy whose dialog was closed", async () => {
  const dialog = new AbortController(), tried = [];
  const { draft, seen, holds } = await page(), request = patient(async one => { tried.push(one); dialog.abort(); throw Object.assign(new Error("Busy"), { code: "busy" }); }, { pause: 0, tries: 2 });
  const send = createSend({ request, draft, files: { project: {} }, start: assert.fail });
  seen.take(holds(), { text: "a", read });
  await assert.rejects(seen.act(mine => send.save(mine, { name: "C.yaml", place: dialog.signal }))(), { code: "left" });
  assert.deepEqual([tried, draft.file], [["/save"], "A.yaml"]);
});

test("a proposed text is taken back also when the server refuses it after its place has ended", async () => {
  const place = new AbortController();
  const { draft, seen, holds, send } = await page(() => { place.abort(); throw new Error("conflict"); }, { place: () => place.signal });
  seen.take(holds(), { text: "a and more", read, proof: byCheck("a and more") });
  await seen.act(mine => assert.rejects(send.save(mine), /conflict/))();
  assert.deepEqual([draft.text, draft.changed, seen.ready], ["a", false, false]);
});

test("a copy whose dialog was closed before the answer leaves the open file as it is", async () => {
  const dialog = new AbortController();
  const { sent, draft, seen, holds, send } = await page(() => { dialog.abort(); return { id: "C", path: "C.yaml", revision: "9" }; });
  draft.edit("b");
  seen.take(holds(), { text: "b", read });
  const made = await seen.act(mine => send.save(mine, { name: "C.yaml", place: dialog.signal }))();
  assert.deepEqual([made.file, draft.file, draft.id, draft.revision, draft.text, draft.changed], ["C.yaml", "A.yaml", "A", "1", "b", true]);
  // The next save goes to the open file, at its own version.
  seen.take(holds(), { text: "b", read });
  await seen.act(send.save)();
  assert.deepEqual([sent[1][1].id, sent[1][1].revision, draft.changed], ["A", "1", false]);
});
