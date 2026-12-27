// NetLab's answer about a text belongs to one opening of one file, and a run takes the versions that were checked.
import assert from "node:assert/strict";
import test from "node:test";
import { createCheck } from "../../../netlab_ui/static/next/pages/model/check.js";
import { run } from "../../../netlab_ui/static/next/pages/model/run.js";

function page(library = { revision: "1" }) {
  const asked = [], answers = [], question = { text: "network: {}\n", id: "a", revision: "r", row: 0, opening: 1, files: [{ id: "lib", name: "lib.yaml", kind: "model" }], chosen: { libraries: ["lib.yaml"], results: [] } };
  const request = async (path, body) => { asked.push([path, body]); return path === "/input" ? { ...library } : { nodes: [], rows: null }; };
  const check = createCheck(request, () => question, { onAnswer: said => answers.push(said), onWait() {}, onRow() {} });
  return { check, question, library, asked, answers };
}

test("a file that is opened again gets its answer again", async () => {
  const { check, question, answers } = page();
  check.start();
  await check.settled();
  check.start();
  await check.settled();
  assert.equal(answers.length, 1, "nothing has changed");
  question.opening = 2;
  check.start();
  await check.settled();
  assert.equal(answers.length, 2);
});

test("a run takes the library that was checked, and not the one that came after it", async () => {
  const { check, library } = page(), started = [];
  check.start();
  await check.settled();
  library.revision = "2";
  const draft = { changed: false, id: "a", revision: "r", text: "network: {}\n", opening: 1 };
  await run({ draft, say() {}, run: async body => { started.push(body.model); } }, async () => ({ valid: true, questions: [{ name: "q", type: "placement" }], study: false, read: check.read }), {}, work => work);
  assert.deepEqual(started.map(one => [one.id, one.libraries]), [["a", [{ id: "lib", revision: "1" }]]]);
  assert.deepEqual(await check.look(), ["lib.yaml"], "the page names what has changed and checks again");
  await check.settled();
  assert.deepEqual(check.read.libraries, [{ id: "lib", revision: "2" }]);
  assert.deepEqual(await check.look(), []);
});
