import assert from "node:assert/strict";
import { test } from "node:test";
import { readLink, writeLink } from "../../netlab_ui/static/link.js";
import { exactDecimal, nameText, quantityText } from "../../netlab_ui/static/quantity.js";

const quantity = (exact, approx, unit = null) => ({ exact, approx, unit });

test("a link gives back the state it was made from", () => {
  const state = { filters: { "p99": "> 5", "Город": "a/b?c#d%" }, group: ["from", "to"], seed: 11 };
  assert.deepEqual(readLink(writeLink("tables", state)), { screen: "tables", state });
  assert.equal(writeLink("study"), "#/study");
  assert.equal(writeLink("study", { snapshot: undefined }), "#/study");
  assert.deepEqual(readLink("#/study"), { screen: "study", state: {} });
});

test("a session key, a broken link and a state that is not an object are not links", () => {
  for (const text of ["", `#${"k".repeat(43)}`, "#/study?%7B", "#/study?%zz", "#/study?%5B1%5D", "#/study?null", "#/Study/x"]) {
    assert.equal(readLink(text), null, text);
  }
});

test("a rounded share does not claim all or nothing", () => {
  assert.equal(quantityText(quantity("1/1", 1), "percent"), "100%");
  assert.equal(quantityText(quantity("99999/100000", 0.99999), "percent"), ">99.99%");
  assert.equal(quantityText(quantity("1/100000", 0.00001), "percent"), "<0.01%");
  assert.equal(quantityText(quantity("0/1", 0), "percent"), "0%");
  assert.equal(quantityText(quantity("851/1250", 0.6808), "percent"), "68.08%");
});

test("numbers keep their unit, their absence and their exact form", () => {
  assert.equal(quantityText(quantity("120954/1", 120954, "Gb/s"), "number", true), "120\u202f954 Gb/s");
  assert.equal(quantityText(quantity("2907/1000", 2.907), "ratio"), "2.91×");
  assert.equal(quantityText(quantity("12/1", 12, ["Gb/s", "s"]), "number", true), "12 Gb/s × s");
  assert.equal(quantityText({ status: "unavailable", reason: "no-delivered-paths" }), "–");
  assert.equal(quantityText(null), "–");
  assert.equal(quantityText(quantity("9007199254740993/1", null)), "9007199254740993");
  assert.equal(nameText({ design: "Clos", ports: 16 }), "design Clos · ports 16");
  assert.equal(nameText(0), "0");
});

test("a typed decimal becomes the exact fraction it says", () => {
  assert.equal(exactDecimal("0.955"), "955/1000");
  assert.equal(exactDecimal("5"), "5/1");
  assert.equal(exactDecimal(".5"), "5/10");
  assert.equal(exactDecimal("-1.50"), "-150/100");
  for (const text of ["", ".", "1e3", "5x", "1 000"]) assert.equal(exactDecimal(text), null, text);
});
