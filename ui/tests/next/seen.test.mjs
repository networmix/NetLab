// An action acts on what the person sees: it is possible only while the fields hold what was checked and shown.
import assert from "node:assert/strict";
import { test } from "node:test";
import { createSeen } from "../../../netlab_ui/static/next/frame/seen.js";

function page(fields = { text: "a", revision: 1 }) {
  const one = { fields, typing: false, calls: 0 };
  one.seen = createSeen({ holds: () => one.fields, unfinished: () => one.typing, changed: () => { one.calls += 1; } });
  return one;
}
const later = () => { let done; const promise = new Promise(end => { done = end; }); return { promise, done }; };

test("an action is off until the answer about the present fields is shown, and at once when a field changes", () => {
  const one = page();
  assert.equal(one.seen.ready, false);
  assert.equal(one.seen.take({ text: "a", revision: 1 }, "drawn"), true);
  assert.equal(one.seen.ready, true);
  assert.equal(one.seen.answer, "drawn");
  one.fields = { text: "b", revision: 1 };
  assert.equal(one.seen.ready, false);
  assert.equal(one.seen.answer, null);
});

test("an answer about earlier fields changes nothing", () => {
  const one = page();
  one.fields = { text: "b", revision: 1 };
  assert.equal(one.seen.take({ text: "a", revision: 1 }, "old"), false);
  assert.equal(one.seen.ready, false);
  assert.equal(one.calls, 0);
});

test("a press while the action is off is not kept for later", async () => {
  const one = page(), sent = [], press = one.seen.act(({ answer }) => { sent.push(answer); });
  await press();
  one.seen.take(one.fields, "drawn");
  await Promise.resolve();
  assert.deepEqual(sent, []);
  await press();
  assert.deepEqual(sent, ["drawn"]);
});

test("a field that is being typed in keeps the actions off, and the answer that comes meanwhile is not lost", () => {
  const one = page();
  one.typing = true;
  one.seen.take(one.fields, "drawn");
  assert.equal(one.seen.ready, false);
  one.typing = false;
  assert.equal(one.seen.ready, true);
});

test("a file that was read for the answer and has changed ends it, also for an action under way", async () => {
  const one = page(), wait = later(), said = [];
  one.seen.take(one.fields, "drawn");
  const under = one.seen.act(async mine => { await wait.promise; said.push(mine.still()); })();
  one.seen.drop();
  assert.equal(one.seen.ready, false);
  one.seen.take(one.fields, "drawn again");
  wait.done();
  await under;
  assert.deepEqual(said, [false]);
  assert.equal(one.seen.answer, "drawn again");
});

test("an action goes on after its own save, and not after another change", async () => {
  const one = page(), said = [];
  one.seen.take(one.fields, "drawn");
  await one.seen.act(mine => {
    one.fields = { text: "a", revision: 2 };
    said.push(mine.still(), mine.still({ revision: 2 }));
    one.fields = { text: "b", revision: 2 };
    said.push(mine.still({ revision: 2 }));
  })();
  assert.deepEqual(said, [false, true, false]);
});

test("after a save of the same text the next action is possible at once", async () => {
  const one = page(), asked = one.fields;
  one.seen.take(asked, "drawn");
  await one.seen.act(mine => { one.fields = { text: "a", revision: 2 }; mine.keep({ revision: 2 }); })();
  assert.equal(one.seen.ready, true);
  assert.deepEqual(asked, { text: "a", revision: 1 });
  await one.seen.act(mine => { one.fields = { text: "b", revision: 3 }; assert.equal(mine.keep({ revision: 3 }), false); })();
  assert.equal(one.seen.ready, false);
});

test("an action that needs no check acts on what the page holds at the press", async () => {
  const page = { text: "a", id: "A" }, sent = [];
  let half = false;
  const kept = createSeen({ holds: () => ({ ...page }), unfinished: () => half, itself: () => page.text });
  page.text = "b";
  half = true;
  assert.equal(kept.ready, false);
  half = false;
  await kept.act(mine => { sent.push(mine.answer, mine.still()); page.id = "B"; sent.push(mine.still()); })();
  assert.deepEqual(sent, ["b", true, false]);
});

test("one action at a time, and a failed one leaves the next possible", async () => {
  const one = page(), wait = later(), sent = [];
  one.seen.take(one.fields, "drawn");
  const press = one.seen.act(async () => { sent.push(1); await wait.promise; throw new Error("refused"); });
  const first = press();
  assert.equal(one.seen.ready, false);
  await press();
  wait.done();
  await assert.rejects(first, /refused/);
  assert.deepEqual(sent, [1]);
  assert.equal(one.seen.ready, true);
});
