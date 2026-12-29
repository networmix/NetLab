// The fields of the model language, as NetLab-Model describes them, for the panels that show and change records.
import assert from "node:assert/strict";
import test from "node:test";
import { readFields } from "../../../netlab_ui/static/editing/schema.js";
import { languageFields } from "./netlab.mjs";

const listed = await languageFields();
const { fieldsOf, specOf } = readFields(listed);
const names = (kind, value) => fieldsOf(kind, value).map(one => one.name), common = (kind, value) => fieldsOf(kind, value).filter(one => one.common).map(one => one.name);

test("the fields that most models state come first, in the order of the panel", () => {
  assert.deepEqual(common("demand"), ["source", "destination", "rate", "mode", "priority"]);
  assert.deepEqual(names("demand").slice(0, 3), ["source", "destination", "rate"]);
  assert.ok(names("demand").includes("exclude"));
  assert.deepEqual(common("node"), ["location", "asn", "ebgp_export", "allowas_in"]);
});

test("a question has the fields of its type", () => {
  assert.deepEqual(common("question", { type: "max_scale" }), ["type", "demands", "resolution", "failures"]);
  assert.ok(!names("question", { type: "max_scale" }).includes("max_loss"));
  assert.ok(names("question", { type: "placement" }).includes("max_loss"));
  assert.ok(names("question", { type: "loss_over_time" }).includes("horizon"));
  assert.ok(names("question", { type: "$kind" }).includes("horizon"));
});

test("a field that a record cannot be without is needed", () => {
  const needed = fieldsOf("demand").filter(one => one.needed).map(one => one.name);
  assert.deepEqual(needed, ["source", "destination", "rate"]);
});

test("the usual fields are fields of the language", () => {
  for (const kind of ["node", "link", "physical", "domain", "demand", "component", "units"]) for (const name of common(kind)) assert.ok(listed.some(one => one.path === `${kind}.${name}`), `${kind}.${name}`);
});

test("a path of the model leads to the description of its field", () => {
  assert.equal(specOf(["demands", "all-pairs", "rate"]).unit, "rate");
  assert.deepEqual(specOf(["domains", "net", "forwarding", "admission"]).allowed, ["controlled", "none"]);
  assert.equal(specOf(["network", "nodes", "pod", "nodes", "leaf", "asn"]).label, "AS number");
  const announced = specOf(["network", "nodes", "S", "ebgp_export"]);
  assert.deepEqual([announced.label, announced.allowed, announced.standard], ["eBGP export", ["all", "own"], "all"]);
  assert.equal(specOf(["failures", "mix", "modes", 0, "weight"]).name, "weight");
  assert.equal(specOf(["units", "rate"]).allowed.includes("kb/s"), true);
  assert.equal(specOf(["rules", 0, "set"]).name, "set");
  assert.equal(specOf(["demands", "a", "nothing"]), null);
});
