// What a run of the page asks from the server, and how the changes of a draft are said.
import assert from "node:assert/strict";
import test from "node:test";
import { sentence } from "../../../netlab_ui/static/pages/model/changes.js";
import { timeOnAxis } from "../../../netlab_ui/static/pages/run/chart.js";
import { chosen, missing, settings, standard } from "../../../netlab_ui/static/pages/model/run.js";

const questions = [{ name: "lost", type: "placement" }, { name: "time", type: "loss_over_time" }], plain = { valid: true, questions, study: false };

test("a run without options leaves the choice of readings to the job", () => {
  assert.deepEqual(settings(plain, standard), { questions: [], settings: {} });
  assert.deepEqual(settings({ ...plain, study: true }, standard), {});
});

test("the options of a run reach the server, and a study keeps what its file says", () => {
  const options = { questions: ["time"], solve: 30, build: 5, loads: true, delivery: false, timeLoads: true };
  assert.deepEqual(settings(plain, options), {
    timeout: 30, build_timeout: 5, questions: ["time"], settings: { outputs: { loads: true }, time_outputs: { delivery: false, tables_at: [], loads: true, fullest: true } },
  });
  assert.deepEqual(settings({ ...plain, study: true }, options), { timeout: 30, build_timeout: 5 });
});

test("a chosen question that the model has no longer is not asked", () => {
  assert.deepEqual(chosen(plain, { ...standard, questions: ["time", "gone"] }), ["time"]);
  assert.equal(chosen(plain, { ...standard, questions: ["gone"] }), null);
  assert.equal(missing({ valid: true, questions: [] }) === null, false);
});

test("a change names its object, its field and both values", () => {
  const label = (kind, field) => `${kind}.${field}`, change = { kind: "links", address: "ab", field: "capacity", before: 10, after: 20 };
  assert.equal(sentence({ ...change, status: "changed" }, label), "Link ab, links.capacity: 10 → 20");
  assert.equal(sentence({ ...change, status: "changed", before: null }, label), "Link ab, links.capacity: not set → 20");
  assert.equal(sentence({ kind: "nodes", address: "A/r[1]", status: "added", field: null }, label), "Node A/r[1] added");
  assert.equal(sentence({ kind: "domains", address: "net", status: "removed" }, label), "Routing net deleted");
});


test("the Run interval, selected time and round marks keep the clock of the whole run", () => {
  const ms = (approx, exact) => ({ approx, exact, unit: "ms" });
  const axis = timeOnAxis({ covered: [ms(0), ms(120000)], start: ms(35641), end: ms(48013),
    chart: { positions: [], axis_breaks: [], quiet: [] }, instant: { at: ms(37647) },
    events: { ended: [], rows: [{ start: ms(37647), end: ms(37647.02, "1882351/50"), events: [] }] },
    tracks: [], work: {},
  }, 7);
  assert.equal(axis.unit, "s");
  assert.deepEqual(axis.marks.map(mark => mark.text), ["36", "38", "40", "42", "44", "46", "48"]);
  assert.equal(axis.text(ms(35641)), "35.641 s");
  assert.equal(axis.text(ms(37647)), "37.647 s");
  assert.equal(axis.text(ms(37647.02, "1882351/50")), "37.64702 s");
});

test("the axis shows round reading marks through the active part of a compressed schedule", () => {
  const s = approx => ({ approx, unit: "s" });
  const axis = timeOnAxis({ covered: [s(0), s(172800)], start: s(0), end: s(172800),
    chart: { positions: [], axis_breaks: [{ at: s(3600), position: { approx: 0.8 } }],
      quiet: [[{ approx: 0.8 }, { approx: 1 }]] },
    events: { ended: [], rows: [] }, tracks: [], work: {},
  }, 6);
  assert.deepEqual(axis.marks.map(mark => mark.text), ["0 min", "15 min", "30 min", "45 min", "1 h", "2 d"]);
  assert.deepEqual(axis.marks.map(mark => Math.round(mark.position * 10)), [0, 2, 4, 6, 8, 10]);
});
