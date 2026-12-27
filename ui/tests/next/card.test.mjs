// What the panel shows after a change of its own object.
import assert from "node:assert/strict";
import test from "node:test";
import { renamed } from "../../../netlab_ui/static/next/pages/model/card.js";

test("a renamed object keeps its card, also a node that stands in a place", () => {
  assert.deepEqual(renamed({ kind: "node", path: [">Boston", ">Hall", "MIT"] }, "BBN"), { kind: "node", address: "BBN" });
  assert.deepEqual(renamed({ kind: "node", path: ["pod", "leaf"] }, "spine"), { kind: "node", address: "pod/spine" });
  assert.deepEqual(renamed({ kind: "place", path: [">Boston", ">Hall"] }, "Room"), { kind: "physical", address: "Boston/Room" });
});
