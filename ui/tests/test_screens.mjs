import assert from "node:assert/strict";
import { test } from "node:test";
import { readLink, writeLink } from "../../netlab_ui/static/link.js";
import { curveDomain, limitText, niceStep, shareAt, typedLimit } from "../../netlab_ui/static/distribution.js";
import { exactDecimal, isLong, nameText, quantityText } from "../../netlab_ui/static/quantity.js";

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

test("units of volume and long times agree with the text of an answer", () => {
  assert.equal(quantityText(quantity("12/1", 12, ["Gb/s", "ms"]), "number", true), "12 Mb");
  for (const [unit, threshold] of [["s", 600], ["ms", 600000]]) {
    assert.equal(isLong({ unit, approx: threshold - 1 }), false);
    assert.equal(isLong({ unit, approx: threshold }), true);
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
  assert.equal(quantityText(quantity("2907/1000", 2.907), "ratio"), "2.907×");
  assert.equal(quantityText(quantity("12/1", 12, ["Gb/s", "s"]), "number", true), "12 Gb");
  assert.equal(quantityText({ status: "unavailable", reason: "no-delivered-paths" }), "–");
  assert.equal(quantityText(null), "–");
  assert.equal(quantityText({ approx: 1.375, unit: null }, "ratio"), "1.375×");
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

// Ten draws: two at 0.8, three at 0.95, four at 1, and one without a reading.
const curve = {
  total_weight: quantity("10/1", 10),
  measured_weight: quantity("9/1", 9),
  points: [[0.8, 9, 7], [0.95, 7, 4], [1, 4, 0]].map(([value, from, above]) => ({
    value: quantity("", value), at_or_above: quantity("", from), above: quantity("", above),
  })),
};

test("a draw equal to the limit is at or above it and not above it", () => {
  const heights = (kind, values) => values.map(value => shareAt(curve, kind, value));
  assert.deepEqual(heights("at_or_above", [0.5, 0.8, 0.81, 0.95, 0.96, 1, 1.1]), [0.9, 0.9, 0.7, 0.7, 0.4, 0.4, 0]);
  assert.deepEqual(heights("above", [0.5, 0.8, 0.81, 0.95, 0.96, 1, 1.1]), [0.9, 0.7, 0.7, 0.4, 0.4, 0, 0]);
  assert.equal(shareAt({ ...curve, total_weight: quantity("0/1", 0) }, "above", 1), 0);
});

test("the plot holds every value and the limit", () => {
  const { low, high, step } = curveDomain([curve], "percent", 0.55);
  assert.ok(low <= 0.55 && high === 1 && step > 0);
  assert.deepEqual([0.3, 0.05, 7, 10].map(value => Number(niceStep(value).toPrecision(6))), [0.2, 0.05, 5, 10]);
  const single = { ...curve, points: [curve.points[2]] };
  assert.equal(curveDomain([single], "percent").high, 1);
  assert.equal(curveDomain([{ ...curve, points: [] }], "ratio"), null);
});

test("a limit is typed in the form it is shown", () => {
  assert.equal(typedLimit("95", "percent"), "95/100");
  assert.equal(typedLimit("99.5%", "percent"), "995/1000");
  assert.equal(typedLimit("5×", "ratio"), "5/1");
  assert.equal(typedLimit("most", "percent"), null);
  assert.equal(limitText(0.955, "percent"), "95.5");
  assert.equal(limitText(5.4, "ratio"), "5.4");
});
