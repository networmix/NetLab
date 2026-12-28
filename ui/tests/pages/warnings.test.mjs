// The settings that look like a slip, as the status line counts them and as the card beside the model says them.
import assert from "node:assert/strict";
import test from "node:test";
import { slipsOf, warningLines } from "../../../netlab_ui/static/pages/model/changes.js";

const at = (keys, line) => ({ source: "m.yaml", key_path: keys, line, column: 3 });
const small = (node, part = "Core", line = 2) => ({ code: "platform-too-small", message: `The links of node '${node}' need 2 Gb/s`, place: at(["components", part, "attrs.capacity"], line) });

test("nodes with the same small platform are one slip, and each keeps its line", () => {
  const lines = warningLines([small("a"), small("b"), small("c", "Edge", 3), { code: "power-max-below-power", message: "Component 'Core'", place: at(["components", "Core", "power_max"], 2) }], "m.yaml");
  assert.equal(lines.length, 4);
  assert.deepEqual(slipsOf(lines, "m.yaml").map(one => [one.message, one.others, one.path, one.jump.line]), [
    ["The links of node 'a' need 2 Gb/s", 1, ["components", "Core", "attrs.capacity"], 2],
    ["The links of node 'c' need 2 Gb/s", 0, ["components", "Edge", "attrs.capacity"], 3],
    ["Component 'Core'", 0, ["components", "Core", "power_max"], 2],
  ]);
});

test("a slip has the same key after its numbers change, and one without a place has its own", () => {
  const key = (...found) => slipsOf(warningLines(found, "m.yaml"), "m.yaml").map(one => one.key);
  assert.deepEqual(key(small("a")), key({ ...small("b"), place: at(["components", "Core", "attrs.capacity"], 9) }));
  assert.equal(new Set(key({ code: "x", message: "one", place: null }, { code: "x", message: "two", place: null })).size, 2);
  const one = place => slipsOf(warningLines([{ ...small("a"), place }], "m.yaml"), "m.yaml").map(({ path, jump }) => [path, jump?.line ?? null])[0];
  assert.deepEqual(one({ ...at(["components", "Core"], 2), source: "base.yaml" }), [[], null], "another file is not on the page");
  assert.deepEqual(one(at(["components", "Core"], 0)), [["components", "Core"], null], "in a model with variants no place has a line");
});
