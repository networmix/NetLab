// The routes that the page asks NetLab for belong to one text, and say what is not known about them.
import assert from "node:assert/strict";
import test from "node:test";
import { routeName } from "../../../netlab_ui/static/next/pages/model/forms.js";
import { createWays } from "../../../netlab_ui/static/next/pages/model/ways.js";

const way = more => ({ cables: ["ab"], through: [], length: { approx: 12.4, unit: "km" }, estimated: [], unknown: [], shared: [[]], ...more });

/** The page with a text that the test changes, and requests that it answers. */
function page() {
  const waiting = [], question = { text: "one", id: null, row: 0, files: [], chosen: { libraries: [], results: [] } };
  const request = (path, body) => new Promise((resolve, reject) => waiting.push({ path, body, resolve, reject }));
  return { question, waiting, ways: createWays(request, () => question), next: async () => { while (!waiting.length) await new Promise(setImmediate); return waiting.shift(); } };
}

test("routes are asked for once, one pair at a time, and are then known", async () => {
  const { ways, waiting, next } = page(), first = ways.find("a", "b"), again = ways.find("a", "b"), other = ways.find("b", "c"), asked = await next();
  assert.deepEqual([asked.path, asked.body.source, asked.body.destination, waiting.length], ["/preview/routes", "a", "b", 0]);
  assert.equal(ways.known("a", "b"), null);
  asked.resolve({ routes: [way()] });
  (await next()).resolve({ routes: [] });
  assert.deepEqual([await first, await again, await other], [[way()], [way()], []]);
  assert.deepEqual(ways.known("a", "b"), [way()]);
});

test("routes of an older text are not given for a newer one", async () => {
  const { ways, question, next } = page(), asked = ways.find("a", "b");
  const request = await next();
  question.text = "two";
  request.resolve({ routes: [way()] });
  assert.equal(await asked, null);
  assert.equal(ways.known("a", "b"), null);
});

test("a failure is told, and the next question goes to NetLab again", async () => {
  const { ways, next } = page(), asked = ways.find("a", "b");
  (await next()).reject(new Error("no"));
  await assert.rejects(asked, { message: "no" });
  const again = ways.find("a", "b");
  (await next()).resolve({ routes: [] });
  assert.deepEqual(await again, []);
});

test("a route says whether its length is known, estimated or missing, and what it shares", () => {
  assert.equal(routeName(way()), "ab, 12 km");
  assert.equal(routeName(way({ estimated: ["ab"] })), "ab, about 12 km");
  assert.equal(routeName(way({ length: null, unknown: ["ab"] })), "ab, length not known");
  assert.equal(routeName(way({ cables: ["ab", "bc"], through: ["b"], shared: [["ab"], []] })), "Through b, 12 km, shares ab with the first");
});
