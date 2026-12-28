import assert from "node:assert/strict";
import test from "node:test";
import "./document.mjs";
import { watchPress } from "../../../netlab_ui/static/frame/controls.js";

const send = (target, name, more = {}) => target.dispatchEvent(Object.assign(new Event(name), more));
const later = (ms = 5) => new Promise(done => { setTimeout(done, ms); });
/** A header that is drawn as in the frame: now, or after the press if there is one. */
function header(longest) {
  const host = new EventTarget(), seen = { drawn: 0, owed: false };
  const pressing = watchPress([host], () => { if (seen.owed) seen.draw(); }, longest);
  seen.draw = () => { seen.owed = pressing(); if (!seen.owed) seen.drawn += 1; };
  return { host, seen };
}

test("the header waits for the release of Space and of the pointer, and for the click after it", async () => {
  for (const [down, up, more] of [["keydown", "keyup", { key: " " }], ["pointerdown", "pointerup", {}], ["pointerdown", "pointercancel", {}]]) {
    const { host, seen } = header();
    send(host, down, more);
    seen.draw();
    await later();
    assert.equal(seen.drawn, 0, down);
    send(window, up, more);
    assert.equal(seen.drawn, 0, "the click comes after the release");
    await later();
    assert.equal(seen.drawn, 1, up);
    seen.draw();
    assert.equal(seen.drawn, 2);
  }
});

test("a key whose release does not come lets the header go", async () => {
  for (const leave of [host => send(host, "focusout"), () => send(window, "blur"), () => send(window, "visibilitychange")]) {
    const { host, seen } = header();
    send(host, "keydown", { key: " " });
    seen.draw();
    leave(host);
    await later();
    assert.equal(seen.drawn, 1);
  }
  const { host, seen } = header(20);
  send(host, "keydown", { key: " " });
  seen.draw();
  for (let step = 0; step < 6; step += 1) { await later(10); send(host, "keydown", { key: " ", repeat: true }); }
  assert.equal(seen.drawn, 1, "a key that stays down");
  seen.draw();
  assert.equal(seen.drawn, 2, "its repeats begin no press");
});

test("one press does not end another, and other keys are no press", async () => {
  const { host, seen } = header();
  send(host, "keydown", { key: "Tab" });
  seen.draw();
  assert.equal(seen.drawn, 1);
  send(host, "pointerdown");
  send(host, "focusout");
  send(window, "keyup", { key: " " });
  seen.draw();
  await later();
  assert.equal(seen.drawn, 1, "the pointer is still down");
  send(window, "pointerup");
  send(host, "keydown", { key: " " });
  await later();
  assert.equal(seen.drawn, 1, "a new press has begun at once");
  send(window, "keyup", { key: " " });
  await later();
  assert.equal(seen.drawn, 2);
});
