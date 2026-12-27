// The build of the map from Census data, which a person starts and can stop.
import assert from "node:assert/strict";
import test from "node:test";
import { mostToBuild } from "../../../netlab_ui/static/pages/model/run.js";
import { createBuilding, unbuilt } from "../../../netlab_ui/static/pages/model/building.js";

const question = { text: "recipe: []\n", id: "a", revision: "r", row: 2, files: [{ id: "z", name: "roads.zip", kind: "input" }], chosen: { libraries: [], results: [] } };
const running = { id: "1", model: "a", status: "running", step: null, seconds: 0 };

/** A server that answers the state requests with `states`, one after another. */
function page(states, more = {}) {
  const asked = [], done = [];
  const request = async (path, body) => {
    asked.push([path, body]);
    if (path === "/input") return { revision: "1" };
    if (path === "/preview/build") return { ...running, ...more };
    return states.shift();
  };
  const building = createBuilding(request, () => ({ ...question, text: "recipe: [{geography_from_census: {tiger_roads: roads.zip}}]\n" }), { changed() {}, done: () => done.push(true), pause: 1 });
  const quiet = async () => { do await new Promise(next => setTimeout(next, 5)); while (building.running); };
  return { building, asked, done, quiet };
}

test("only a map that has to be built asks for a build", () => {
  assert.equal(unbuilt([{ rule: "explicit-build" }]), true);
  assert.equal(unbuilt([{ rule: "explicit-build" }, { rule: "other" }]), false);
  assert.equal(unbuilt([]), false);
  assert.equal(unbuilt(undefined), false);
});

test("a build goes on with the files of the text, and the page checks again after it", async () => {
  const step = { index: 2, name: "geography_from_census", total: 3 };
  const { building, asked, done, quiet } = page([{ ...running, step, seconds: 1 }, { ...running, status: "completed", step, seconds: 2 }]);
  await building.start();
  assert.equal(building.running.model, "a");
  await quiet();
  const [, body] = asked.find(([path]) => path === "/preview/build");
  assert.deepEqual([body.id, body.revision, body.row, body.inputs], ["a", "r", 2, [{ id: "z", revision: "1" }]]);
  assert.deepEqual(done, [true]);
  assert.deepEqual(building.issues("a"), []);
});

test("a build that failed tells its reason for its own model only, and a stopped one tells nothing", async () => {
  const failed = page([{ ...running, status: "failed", reason: "No roads.", seconds: 2 }]);
  await failed.building.start();
  await failed.quiet();
  assert.deepEqual(failed.building.issues("a"), [{ message: "No roads.", places: [] }]);
  assert.deepEqual(failed.building.issues("b"), []);
  assert.deepEqual(failed.done, []);
  const stopped = page([{ ...running, status: "cancelled" }, { ...running, status: "cancelled" }]);
  await stopped.building.start();
  await stopped.building.stop();
  await stopped.quiet();
  assert.deepEqual(stopped.building.issues("a"), []);
  assert.deepEqual(stopped.done, []);
});

test("a build is shown from the press on, and can be stopped before the server knows of it", async () => {
  const { building, asked } = page([]), began = building.start();
  assert.deepEqual(building.running, { model: "a", step: null, seconds: 0 });
  await building.stop();
  assert.equal(building.running, null);
  await began;
  assert.deepEqual(asked.map(([path]) => path), ["/input"]);
});

test("a build that is stopped while the server begins it is cancelled there", async () => {
  const sent = [], held = Promise.withResolvers();
  const building = createBuilding(async path => {
    sent.push(path);
    if (path === "/input") return { revision: "1" };
    if (path === "/preview/build") { held.begun?.(); await held.promise; return running; }
    return { ...running, status: "cancelled" };
  }, () => ({ ...question, text: "tiger_roads: roads.zip" }), { changed() {}, done() {}, pause: 1 });
  const reached = new Promise(next => { held.begun = next; }), began = building.start();
  await reached;
  await building.stop();
  held.resolve();
  await began;
  assert.deepEqual(sent.slice(-2), ["/preview/build", "/preview/build/cancel"]);
  assert.equal(building.running, null);
});

test("a page that is loaded again follows the build that goes on", async () => {
  const { building, done, quiet } = page([running, { ...running, status: "completed" }]);
  await building.look();
  assert.equal(building.running.id, "1");
  await quiet();
  assert.deepEqual(done, [true]);
});

test("a build that the server refuses tells why", async () => {
  const building = createBuilding(async path => { if (path === "/preview/build") throw new Error("Busy."); return { revision: "1" }; }, () => question, { changed() {}, done() {} });
  await building.start();
  assert.equal(building.running, null);
  assert.deepEqual(building.issues("a"), [{ message: "Busy.", places: [] }]);
});

test("only a model with a map from Census data has the longer time to build", () => {
  const limits = { build_seconds: 30, longest_build_seconds: 600 };
  assert.equal(mostToBuild({ text: "# geography_from_census was too coarse", census: false }, limits), 30);
  assert.equal(mostToBuild({ text: 'recipe: [{"geography\\u005ffrom_census": {}}]', census: true }, limits), 600);
});
