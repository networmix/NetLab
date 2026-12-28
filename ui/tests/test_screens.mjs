import assert from "node:assert/strict";
import { test } from "node:test";
import { exactInputText, exactText, isLong, momentText, nameText, percent, pointsText, quantityReadingText, quantityReadingTexts, quantityText, readableQuantities, readableReadingFormatter, runClock, scaleReading, shareDifference, timeText, timeTexts, tooltipPointsText, tooltipQuantityText, tooltipShareText, volumeInUnit } from "../../netlab_ui/static/quantity.js";

const quantity = (exact, approx, unit = null) => ({ exact, approx, unit });

test("bounds round outwards from the exact value and keep a tiny positive bound", () => {
  const share = (exact, approx, bound) => quantityReadingText({ value: quantity(exact, approx), bound }, { display: "percent" });
  assert.equal(share("49999/100000", 0.5, "at_least"), "49.9%");
  assert.equal(share("50001/100000", 0.5, "at_most"), "50.1%");
  assert.equal(share("1/100000", 0.00001, "at_least"), "0.001%");
  assert.equal(share("5/6", 5 / 6, "at_most"), "83.4%");
  assert.equal(share("1/6", 1 / 6, "at_least"), "16.6%");
  assert.equal(share("1/30000000", null, "at_least"), "0.0000033%");
  assert.equal(share("328061/655361", 328061 / 655361, "at_least"), "50.0%");
  assert.equal(share("328061/655361", 328061 / 655361, "exact"), "50.1%");
  const volume = quantity("906549/1", 906549, ["Gb/s", "ms"]), write = readableReadingFormatter([volume]);
  assert.deepEqual(write([{ value: volume, bound: "at_least" }, { value: volume, bound: "at_most" }]), ["906 Gb", "907 Gb"]);
  const duration = { value: quantity("29551/1000000", 0.029551, "s"), bound: "at_least" };
  assert.equal(quantityReadingText(scaleReading(duration, 3, "ms")), "29.55");
});

test("bounds of an amount share just enough precision to keep numerical order", () => {
  const values = [491515 / 16384, 122875 / 4096, 25.00019, 21].map(value => ({ value, bound: "at_least" }));
  assert.deepEqual(quantityReadingTexts(values), ["29.999", "29.998", "25", "21"]);
  assert.deepEqual(quantityReadingTexts(values.toReversed()), ["21", "25", "29.998", "29.999"]);
});

test("readable quantities use one display unit without changing the original amounts", () => {
  const volume = quantity("906549/1", 906549, ["Gb/s", "ms"]);
  assert.deepEqual(readableQuantities([volume, quantity("3/2", 1.5, ["Gb/s", "s"]), null]),
    ["907 Gb", "1.5 Gb", "–"]);
  assert.deepEqual(volume, quantity("906549/1", 906549, ["Gb/s", "ms"]));
  assert.deepEqual(readableQuantities([quantity("4900/1", 4900, "ms")]), ["4.9 s"]);
  assert.deepEqual(readableQuantities([quantity("1/100", 0.01, "Gb/s")]), ["10 Mb/s"]);
  assert.deepEqual(readableQuantities([quantity("4900/1", 4900, "ms"), quantity("350/1", 350, "ms")]),
    ["4.9 s", "0.35 s"]);
});

test("a rounded display amount promotes the whole group to the next unit", () => {
  assert.deepEqual(readableQuantities([quantity("99996/10", 9999.6, "Mb"), quantity("350/1", 350, "Mb")]),
    ["10 Gb", "0.35 Gb"]);
  assert.deepEqual(readableQuantities([quantity("99994/10", 9999.4, "Mb")]), ["9,999 Mb"]);
  assert.deepEqual(readableQuantities([quantity("-1999/2", -999.5, "Mb/s")]), ["−1 Gb/s"]);
  assert.deepEqual(readableQuantities([quantity("9999/10", 999.9, "ms")]), ["1 s"]);
  assert.deepEqual(readableQuantities([quantity("9999/10", 999.9, "Eb")]), ["1,000 Eb"]);
});

test("volumes stay in the unit of the model up to four digits, and the largest chooses the unit of all", () => {
  const over = (approx, rate, time) => quantity(`${approx}/1`, approx, [rate, time]);
  assert.deepEqual(readableQuantities([over(2318772, "Gb/s", "ms"), over(1858000, "Gb/s", "ms"), over(13800, "Gb/s", "ms")]), ["2,319 Gb", "1,858 Gb", "13.8 Gb"]);
  assert.deepEqual(readableQuantities([over(23187720, "Gb/s", "ms"), over(1858000, "Gb/s", "ms")]), ["23.2 Tb", "1.86 Tb"]);
  assert.deepEqual([9999, 10000].map(size => readableQuantities([over(size, "Gb/s", "s")])[0]), ["9,999 Gb", "10 Tb"]);
  assert.deepEqual(readableQuantities([quantity("99997/10", 9999.7, "kb")]), ["10 Mb"]);
  assert.deepEqual(readableQuantities([over(906549, "Gb/s", "ms"), quantity("2318772/1", 2318772, "Mb")]), ["907 Gb", "2,319 Gb"]);
  assert.deepEqual(readableQuantities([over(12, "Gb/s", "ms")]), ["0.012 Gb"]);
});

test("a compared volume keeps its smaller readings legible", () => {
  assert.deepEqual(readableQuantities([quantity("2318772/1", 2318772, "Mb"), quantity("76200/1", 76200, "Mb"),
    quantity("0/1", 0, "Mb")]), ["2,319 Gb", "76.2 Gb", "0 Gb"]);
});

test("compared quantities get enough digits to tell different readings apart", () => {
  const volume = (value, unit) => quantity(`${value}/1`, value, unit);
  assert.deepEqual(readableQuantities([volume(2318772, "Mb"), volume(2315400, "Mb"), volume(906549, "Mb")]),
    ["2,319 Gb", "2,315 Gb", "907 Gb"]);
  assert.deepEqual(readableQuantities([volume(4836, "kb"), volume(4841, "kb"), quantity("9672/2", 4836, "kb")]),
    ["4,836 kb", "4,841 kb", "4,836 kb"]);
  const values = [volume(4836, "kb"), volume(4841, "kb")];
  const format = readableReadingFormatter(values);
  assert.deepEqual(format([{ value: values[1], bound: "at_least" }, { value: values[0] }]),
    ["4,841 kb", "4,836 kb"]);
  assert.deepEqual(format([{ value: values[0] }, { value: values[0], bound: "at_most" }, { value: values[1] }]),
    ["4,836 kb", "4,836 kb", "4,841 kb"]);
});

test("tooltips round decimal readings while fields keep their exact values", () => {
  const moment = quantity("5387166884078595/2097152", 2568801347.77002, "ms");
  assert.equal(tooltipQuantityText(moment), "≈ 2,568,801,347.770021 ms");
  assert.equal(exactText(moment), "5387166884078595/2097152 ms");
  assert.equal(tooltipQuantityText(quantity("4836/1", 4836, "kb")), "4,836 kb");
  assert.equal(tooltipQuantityText(quantity("1/8", 0.125)), "0.125");
  assert.equal(tooltipQuantityText(quantity("1/3", 1 / 3)), "≈ 0.333333");
  assert.equal(tooltipQuantityText(quantity("1/10000000", 1e-7)), "0.0000001");
  // Ten decimal places are whole. What goes on has at least six of them, two digits, and no zeros that hide the rest.
  assert.deepEqual([["225400000001/10000000000"], ["1/209104896"], ["-1/209104896"], ["1000000003/20000000000"], ["3000001/60000000"], ["1/10000000000000"]].map(([exact]) => tooltipQuantityText({ exact })),
    ["22.5400000001", "≈ 0.0000000048", "≈ −0.0000000048", "≈ 0.0500000002", "≈ 0.05000002", "≈ 0.0000000000001"]);
  assert.equal(tooltipQuantityText(quantity("0/1", 0)), "0");

  const s = (exact, approx) => quantity(exact, approx, "s");
  assert.deepEqual([s("7000000001/10000000", 700.0000001), s("7000000002/10000000", 700.0000002), s("1000/1", 1000), s("0/1", 0)].map(momentText),
    ["700.0000001 s", "700.0000002 s", "1,000 s", "0 s"]);
  assert.equal(momentText(s("1/3", 1 / 3)), "≈ 0.333333 s (1/3 s)");
  assert.equal(momentText(moment), "≈ 2,568,801,347.770021 ms (5387166884078595/2097152 ms)");

  const limit = volumeInUnit({ exact: "36/10", unit: "Mb" }, ["Mb/s", "ms"]);
  assert.deepEqual(limit.unit, ["Mb/s", "ms"]);
  assert.equal(exactInputText(limit), "3600");
  assert.equal(exactInputText(volumeInUnit(limit, "Mb")), "3.6");
  assert.equal(exactInputText(volumeInUnit({ exact: "1/3", unit: "Mb" }, "kb")), "1000/3");
  assert.equal(exactInputText(volumeInUnit({ exact: "1000/3", unit: "kb" }, "Mb")), "1/3");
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
  assert.equal(quantityText(quantity("99999/100000", 0.99999), "percent"), "99.999%");
  assert.equal(quantityText(quantity("1/100000", 0.00001), "percent"), "0.001%");
  assert.equal(quantityText(quantity("0/1", 0), "percent"), "0%");
  assert.equal(quantityText(quantity("851/1250", 0.6808), "percent"), "68.1%");
});

test("a share has one decimal place, alone or beside another one, and more only near nothing or all", () => {
  // The same share reads alike whether an answer carries its fraction or only a number.
  assert.deepEqual([quantity("451/2000", 0.2255), { approx: 0.2255 }, 0.2255].map(percent), Array(3).fill("22.6%"));
  assert.deepEqual([0, 1.75e-7, 0.00052, 0.001, 0.0014, 0.998, 0.99952, 1, 1.2].map(percent), ["0%", "0.000018%", "0.052%", "0.1%", "0.1%", "99.8%", "99.952%", "100%", "120.0%"]);
  // What the last place cannot tell from nothing or all says so.
  assert.deepEqual([1e-9, 1 - 1e-9, 0.99999999999999, 1 + 2e-16].map(percent), ["<0.000001%", ">99.999999%", ">99.999999%", ">100%"]);
  assert.deepEqual([null, undefined, NaN].map(percent), ["–", "–", "–"]);
  const row = (...shares) => quantityReadingTexts(shares.map(([value, bound]) => ({ value, bound })), { display: "percent" });
  assert.deepEqual(row([0.2251], [0.2254], [0.4]), ["22.5%", "22.5%", "40.0%"]);
  assert.deepEqual(row([0.99256], [0.99257]), ["99.3%", "99.3%"]);
  assert.deepEqual(row([0.50001, "at_most"], [0.50001, "at_least"]), ["50.1%", "50.0%"]);
  // A bound is rounded outward from its exact value, also where only its last digits lack to the next step.
  for (const value of [0.22599999999999, quantity("22599999999999/100000000000000", 0.22599999999999)]) assert.deepEqual(row([value, "at_least"]), ["22.5%"]);
  assert.deepEqual(row([0.22600000000001, "at_most"]), ["22.7%"]);
});

test("a difference of two shares is written from 0.05 percentage points on, and a tooltip has the exact one", () => {
  const less = (one, other) => shareDifference(quantity(one, null), quantity(other, null)), points = (...pair) => pointsText(less(...pair));
  assert.deepEqual([points("2005/10000", "2/10"), points("2/10", "2005/10000"), points("20049999/100000000", "2/10"), points("1/3", "1/3")], ["+0.1 pp", "−0.1 pp", "", ""]);
  assert.deepEqual([0.0895, -0.00786, 1, { approx: 0.00049 }, null].map(pointsText), ["+9.0 pp", "−0.8 pp", "+100.0 pp", "", ""]);
  assert.equal(shareDifference(null, quantity("1/2", 0.5)), null);
  assert.deepEqual([["1/2", "1/4"], ["1/3", "1/2"], ["1/3", "1/3"], ["100000001/500000000", "1/5"], ["1/5", "1000000001/5000000000"]].map(pair => tooltipPointsText(...pair.map(exact => quantity(exact, null)))),
    ["+25 pp", "≈ −16.666667 pp", "0 pp", "+0.0000002 pp", "−0.00000002 pp"]);
  // The difference tells a value at the limit of 0.05 from one just above it, and is as long as the two numbers.
  assert.deepEqual([[0.225400000001, 0.2249], [0.2254, 0.2249], [quantity("1/209104896", null), 0]].map(pair => tooltipPointsText(...pair)), ["+0.0500000001 pp", "+0.05 pp", "≈ +0.00000048 pp"]);
  assert.deepEqual([quantity("4/15", null), 0.5, quantity("0/1", 0)].map(tooltipShareText), ["≈ 26.666667%", "50%", "0%"]);
});

test("numbers keep their unit, their absence and their exact form", () => {
  assert.equal(quantityText(quantity("120954/1", 120954, "Gb/s"), "number", true), "120,954 Gb/s");
  assert.equal(quantityText(quantity("2907/1000", 2.907), "ratio"), "2.907×");
  assert.equal(quantityText(quantity("12/1", 12, ["Gb/s", "s"]), "number", true), "12 Gb");
  assert.equal(quantityText({ status: "unavailable", reason: "no-delivered-paths" }), "–");
  assert.equal(quantityText(null), "–");
  assert.equal(quantityText({ approx: 1.375, unit: null }, "ratio"), "1.375×");
  assert.equal(quantityText(quantity("9007199254740993/1", null)), "9,007,199,254,740,993");
  assert.equal(nameText({ design: "Clos", ports: 16 }), "design Clos · ports 16");
  assert.equal(nameText(0), "0");
});

test("a time of ten minutes or more is in days, hours, minutes and seconds", () => {
  const at = (above, below = 1, unit = "s") => timeText(quantity(`${above}/${below}`, above / below, unit));
  assert.equal(at(599), "599 s");
  assert.equal(at(599949, 1000), "599.9 s");
  assert.equal(at(59995, 100), "10 min");
  assert.equal(at(599999, 1, "ms"), "599,999 ms");
  assert.equal(at(1199999, 2, "ms"), "10 min");
  assert.equal(at(600), "10 min");
  assert.equal(at(59999999, 100000), "10 min");
  assert.equal(at(86399), "23 h 59 min 59 s");
  assert.equal(at(86400), "1 d");
  assert.equal(at(86400000), "1,000 d");
  assert.equal(at(8639999999, 100000), "1 d");
  assert.equal(at(2700003, 10), "3 d 3 h 0.3 s");
  assert.equal(at(5400250, 1, "ms"), "1 h 30 min 0.25 s");
  assert.equal(at(10801, 3), "1 h 0.3333 s");
  assert.equal(at(365999999, 100000), "1 h 1 min");
});

test("different moments have distinct times in their original order", () => {
  const at = ms => quantity(`${ms}/1000`, ms / 1000, "s");
  assert.deepEqual(timeTexts([3612342, 3612341, 3612342, 4000000].map(at)),
    ["1 h 12.342 s", "1 h 12.341 s", "1 h 12.342 s", "1 h 6 min 40 s"]);
});

test("the times of a run have one unit, chosen from its length", () => {
  const ms = approx => ({ approx, unit: "ms" }), exact = (value, unit) => ({ exact: value, approx: value.split("/").reduce((a, b) => a / b), unit });
  const said = (length, ...times) => { const clock = runClock(ms(length), times.map(ms)); return [clock.unit, ...times.map(at => clock.text(ms(at)))]; };
  assert.deepEqual(said(9999, 4321, 9999), ["ms", "4,321 ms", "9,999 ms"]);
  assert.deepEqual(said(10000, 4321), ["s", "4.321 s"]);
  assert.deepEqual(said(120000, 75432, 120000), ["s", "75.432 s", "120 s"]);
  assert.deepEqual(said(599999, 543210), ["s", "543.21 s"]);
  assert.deepEqual(said(7200000, 0, 37647, 599999, 600119, 5400123, 5400000), [null, "0:00:00", "0:00:37", "0:09:59", "0:10:00", "1:30:00.123", "1:30:00"]);
  assert.equal(runClock({ approx: 5, unit: "s" }).text(exact("3/2", "s")), "1,500 ms");
  assert.equal(runClock({ approx: 12, unit: "ticks" }).text(exact("3/1", "ticks")), "3 ticks");
  // Two events of one run never read alike, and none after the start reads as the start.
  const near = ["376471/10000", "376472/10000", "1/100000"].map(at => exact(at, "s")), clock = runClock({ approx: 60, unit: "s" }, near);
  assert.deepEqual(near.map(clock.text), ["37.6471 s", "37.6472 s", "0.00001 s"]);
});

test("a moment of a long run reads as on a clock, and those next to each other read differently", () => {
  const s = value => ({ exact: `${value}/1000`, approx: value / 1000, unit: "s" }), month = { approx: 30 * 86400, unit: "s" }, day = 86400000;
  const at = 24 * day + 81107522, clock = runClock(month, [at, at + 50, at + 3000].map(s), [at + 3000].map(s));
  assert.equal(clock.text(s(at)), "24 d 22:31:47");
  assert.equal(clock.text(s(11112000)), "3:05:12");
  assert.equal(clock.text(s(day + 1000)), "1 d 00:00:01");
  assert.deepEqual([at, at + 50].map((one, _, all) => clock.text(s(one), all.map(s))), ["24 d 22:31:47.522", "24 d 22:31:47.572"]);
  assert.equal(clock.text(s(at), [s(at)]), "24 d 22:31:47");
  // A little after the start is not the start.
  assert.deepEqual([0, 4].map(one => clock.text(s(one))), ["0:00:00", "0:00:00.004"]);
  assert.equal(clock.text({ exact: "1/30000", approx: 1 / 30000, unit: "s" }), "0:00:00.00003");
  // A whole second and a time soon after it.
  const near = [{ exact: "3600/1", approx: 3600, unit: "s" }, { exact: "36000001/10000", approx: 3600.0001, unit: "s" }];
  assert.deepEqual(near.map(one => runClock({ approx: 7200, unit: "s" }, near).text(one)), ["1:00:00", "1:00:00.0001"]);
  assert.deepEqual([s(30 * day), s(5400123)].map(clock.duration), ["30 d", "1 h 30 min 0.123 s"]);
  assert.equal(clock.text(null), "–");
});

test("the axis of a run has round marks in the unit of its times", () => {
  const marks = (length, start, end, most) => runClock({ approx: length, unit: "ms" }).ticks(start, end, most);
  assert.deepEqual(marks(120000, 0, 120000, 6).map(one => one.text), ["0", "20", "40", "60", "80", "100", "120"]);
  assert.deepEqual(marks(60000, 35641, 48000, 7), [36000, 38000, 40000, 42000, 44000, 46000, 48000].map(at => ({ at, text: String(at / 1000) })));
  assert.deepEqual(marks(7200000, 0, 7200000, 6).map(one => one.text), ["0 min", "30 min", "1 h", "1 h 30 min", "2 h"]);
  assert.deepEqual(marks(7200000, 5400000, 5440000, 4).map(one => one.text), ["1:30:00", "1:30:10", "1:30:20", "1:30:30", "1:30:40"]);
  assert.deepEqual(marks(7200000, 5400000, 5401000, 2).map(one => one.text), ["1:30:00", "1:30:00.500", "1:30:01"]);
  assert.deepEqual(marks(60000, 10000, 10000.002, 4).map(one => one.text), ["10", "10.0000005", "10.000001", "10.0000015", "10.000002"]);
});
