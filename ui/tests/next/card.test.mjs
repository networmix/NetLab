// Where the open card goes on after its own object got another name.
import assert from "node:assert/strict";
import test from "node:test";
import { renamed } from "../../../netlab_ui/static/next/pages/model/card.js";

test("a renamed place, node or family is found by its path in the drawing", () => {
  assert.deepEqual(renamed({ kind: "node", path: [">Boston", ">Hall", "MIT"] }, "BBN"), [">Boston", ">Hall", "BBN"]);
  assert.deepEqual(renamed({ kind: "group", path: ["pod", "leaf"] }, "spine"), ["pod", "spine"]);
  assert.deepEqual(renamed({ kind: "place", path: [">Boston", ">Hall"] }, "Room"), [">Boston", ">Room"]);
});
