// What the frame shows: the name, the page and the actions belong to one file, and change together when it has been read.
import assert from "node:assert/strict";
import test from "node:test";
import { createStage } from "../../../netlab_ui/static/frame/stage.js";

const model = file => ({ page: "model", state: { file }, address: `#/model?file=${file}`, covers: true });

test("the shown file stays the shown one until the next has been read", async () => {
  const stage = createStage(async () => ({}), () => {}), seen = [];
  await stage.show(model("A"), async () => {});
  let read;
  const opening = stage.show(model("B"), () => { seen.push(stage.state.file); return new Promise(done => { read = done; }); });
  assert.deepEqual([stage.shown.state.file, stage.opening, stage.usable], ["A", true, false]);
  assert.deepEqual(seen, ["B"], "the page draws for the new state");
  read();
  assert.equal(await opening, true);
  assert.deepEqual([stage.shown.state.file, stage.opening, stage.usable], ["B", false, true]);
});

test("a file that could not be read leaves the shown one, with its address", async () => {
  const stage = createStage(async () => ({}), () => {});
  await stage.show(model("A"), async () => {});
  await assert.rejects(stage.show(model("B"), async () => { throw new Error("gone"); }), { message: "gone" });
  assert.deepEqual([stage.shown.address, stage.state.file], ["#/model?file=A", "A"]);
  assert.equal(stage.usable, false, "the page may have been changed on the way, so it is shown again first");
  await stage.show(model("A"), async () => {});
  assert.equal(stage.usable, true);
});

test("when the person goes on, the older opening ends without an effect", async () => {
  const stage = createStage(async () => ({}), () => {});
  await stage.show(model("A"), async () => {});
  let read;
  const first = stage.show(model("B"), () => new Promise(done => { read = done; })), second = stage.show(model("C"), async () => {});
  read();
  assert.deepEqual([await first, await second, stage.shown.state.file], [false, true, "C"]);
});

test("a step inside the shown file keeps the page in use", async () => {
  const stage = createStage(async () => ({}), () => {});
  await stage.show(model("A"), async () => {});
  let drawn;
  const step = stage.show({ ...model("A"), state: { file: "A", row: "1" }, covers: false }, () => new Promise(done => { drawn = done; }));
  assert.deepEqual([stage.opening, stage.usable], [false, true]);
  drawn();
  await step;
  assert.equal(stage.shown.state.row, "1");
});

test("a step inside a record keeps the record, so that the header can name its model and run it", async () => {
  const stage = createStage(async () => ({}), () => {}), record = { source: { name: "net.yaml" } };
  const target = { page: "results", state: { record: "a.run.json" }, record };
  await stage.show({ ...target, covers: true }, async () => {});
  let drawn;
  const step = stage.show({ page: "results", state: { record: "a.run.json", versus: "b.run.json" }, covers: false }, () => new Promise(done => { drawn = done; }));
  assert.equal(stage.shown.record, record);
  drawn();
  await step;
  const opening = stage.show({ page: "results", state: { record: "b.run.json" }, covers: true }, async () => {});
  await opening;
  assert.equal(stage.shown.record, undefined);
});

test("a stale address takes the page and disables its actions", async () => {
  const stage = createStage(async () => ({}), () => {});
  const target = { page: "tables", state: { record: "a.plan.json" }, covers: true };
  await stage.show(target, async visit => {
    visit.opened();
    target.blocked = true;
  });
  assert.equal(stage.shown, target);
  assert.equal(stage.usable, false);
  assert.equal(stage.place.aborted, true);
  await stage.show({ ...target, blocked: false }, async () => {});
  assert.equal(stage.usable, true);
});

test("the place of an action ends with the file and the page, and not with a step inside them", async () => {
  const stage = createStage(async () => ({}), () => {});
  await stage.show(model("A"), async () => {});
  const { place } = stage;
  await stage.show({ ...model("A"), covers: false }, async () => {});
  assert.deepEqual([stage.place === place, place.aborted], [true, false]);
  await stage.show(model("B"), async () => {});
  await stage.show(model("A"), async () => {});
  assert.deepEqual([place.aborted, stage.place.aborted], [true, false]);
});
