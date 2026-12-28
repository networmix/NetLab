// A choice that a person makes before NetLab has answered waits, and none is lost without a word.
import assert from "node:assert/strict";
import test from "node:test";
import { createChoices } from "../../../netlab_ui/static/pages/model/early.js";

const later = () => new Promise(done => setTimeout(done, 1));
/** A page whose text is a list of what was chosen, with an answer of NetLab for one text. */
function page() {
  const now = { text: "", answered: null, opening: 1, asked: 0, turn: 0 };
  const choices = createChoices({ answered: () => now.answered === now.text, text: () => now.text, opening: () => now.opening, ask: () => { now.asked += 1; }, stop: () => { now.turn += 1; }, changed() {} });
  /** Changes the text at once, as BGP does. */
  const write = name => () => { now.text += name; };
  /** Changes it after NetLab has accepted it, as the AS of a node does. */
  const accepted = name => async () => {
    const before = now.text, { turn } = now;
    await later();
    if (now.turn !== turn) return false;
    if (now.text !== before) return "The text has changed";
    now.text += name;
    return null;
  };
  const answer = async () => { now.answered = now.text; choices.take(); await later(); await later(); };
  return { now, choices, write, accepted, answer };
}

test("two early choices are both made, each after the answer about the one before", async () => {
  const { now, choices, accepted, answer } = page();
  const said = [choices.choose("b", accepted("b")), choices.choose("c", accepted("c"))];
  await answer();
  assert.equal(now.text, "b", "the second waits for the answer about the first");
  assert.ok(choices.waiting);
  await answer();
  assert.deepEqual([now.text, await Promise.all(said), choices.waiting], ["bc", [null, null], false]);
});

test("a choice waits for one that NetLab is looking at, and goes on after another change of the text", async () => {
  const { now, choices, accepted, answer } = page();
  now.answered = "";
  const first = choices.choose("b", accepted("b")), second = choices.choose("c", accepted("c"));
  now.text += "typed ";
  await later(); await later();
  assert.equal(now.text, "typed ");
  await answer(); await answer();
  assert.deepEqual([now.text, await first, await second], ["typed bc", null, null]);
});

test("without an answer nothing is made, and a choice asks for it", async () => {
  const { now, choices, write, answer } = page(), said = choices.choose("routing", write("bgp"));
  choices.take();
  await later();
  assert.deepEqual([now.text, now.asked, choices.waiting], ["", 1, true]);
  await answer();
  assert.deepEqual([now.text, await said], ["bgp", undefined]);
  await answer();
  assert.equal(choices.choose("routing", () => "used"), "used", "with an answer it is made at once");
});

test("a new choice in the same field takes the place of the one that waits", async () => {
  const { now, choices, write, answer } = page(), first = choices.choose("routing", write("bgp")), other = choices.choose("node", write(" as "));
  const second = choices.choose("routing", write("pinned"));
  assert.equal(await first, false);
  second.drop();
  assert.equal(await second, false);
  await answer();
  assert.deepEqual([now.text, await other], [" as ", undefined]);
});

test("each Undo takes back the last choice only", async () => {
  const { now, choices, accepted, answer } = page(), said = ["b", "c", "d"].map(name => choices.choose(name, accepted(name)));
  assert.equal(choices.undo(), true);
  assert.deepEqual([await said[2], choices.early("d"), choices.early("c")], [false, null, said[1]]);
  await answer(); await answer();
  assert.deepEqual([now.text, await said[0], await said[1], choices.undo()], ["bc", null, null, false]);
});

test("Undo ends a choice that NetLab is looking at when no other waits", async () => {
  const { now, choices, accepted, answer } = page();
  now.answered = "";
  const first = choices.choose("b", accepted("b")), second = choices.choose("c", accepted("c"));
  assert.deepEqual([choices.undo(), choices.early("b"), choices.undo(), choices.undo(), choices.waiting], [true, first, true, false, false]);
  assert.deepEqual([await first, await second], [false, false]);
  await answer();
  assert.equal(now.text, "");
});

test("a choice that something else has stopped is made again", async () => {
  const { now, choices, accepted, answer } = page();
  now.answered = "";
  const said = choices.choose("b", accepted("b"));
  now.turn += 1;
  await later(); await later(); await later();
  await answer();
  assert.deepEqual([now.text, await said], ["b", null]);
});

test("another file takes a waiting choice back", async () => {
  const { now, choices, write, answer } = page(), second = choices.choose("routing", write("bgp"));
  now.opening = 2;
  await answer();
  assert.deepEqual([now.text, await second, choices.waiting], ["", false, false]);
});

test("an error of a choice is told and the next one is made", async () => {
  const { now, choices, write, answer } = page(), bad = choices.choose("a", async () => { throw new Error("broken"); }), good = choices.choose("b", write("b"));
  const told = assert.rejects(bad, /broken/);
  await answer();
  await told;
  assert.deepEqual([now.text, await good], ["b", undefined]);
});
