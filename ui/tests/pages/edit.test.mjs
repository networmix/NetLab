// A change keeps every other line of the file, and NetLab accepts the result.
import assert from "node:assert/strict";
import test from "node:test";
import { changes } from "../../../netlab_ui/static/editing/changes.js";
import { Draft, changedLines } from "../../../netlab_ui/static/editing/draft.js";
import { accepted } from "./netlab.mjs";

const kept = (before, after) => { const lines = after.split("\n"); for (const line of before.split("\n")) assert.ok(lines.includes(line), `lost: ${line}\n${after}`); };

const small = `# The west coast
units: {rate: kb/s}  # as in 1971
physical:
  # two rooms
  LA: {attrs.lat: 34, attrs.lon: -118}   # downtown
network:
  nodes:
    UCLA: {location: LA}
    RAND:
      location: LA   # moved
  links:
    ucla-rand:
      ends: [UCLA, RAND]
      capacity: 50   # leased
`;

test("an empty file becomes a network, a study and a time study", async () => {
  const draft = new Draft("");
  changes.place(draft, { name: "Boston", lat: 42.36, lon: -71.06, nodes: ["MIT", "BBN"] });
  await accepted(draft.text);
  changes.place(draft, { name: "New-York", lat: 40.71, lon: -74.01, nodes: ["NYU"] });
  changes.link(draft, { a: "MIT", b: "BBN", capacity: 50, unit: "kb/s" });
  changes.link(draft, { a: "MIT", b: "NYU", capacity: "50" });
  await accepted(draft.text);
  changes.traffic(draft, { total: 6 });
  changes.failures(draft, ["link", "node", "place"]);
  await accepted(draft.text);
  changes.times(draft, { notice: 1, compute: 10, install: 1, follow: 60, repair: false, failures: ["one-link"], domains: ["net"] });
  const seen = await accepted(draft.text);
  assert.equal(seen.questions.length, 4);
  assert.match(draft.text, /^units: \{rate: kb\/s, time: s, resolution: 0.0009765625\}\nphysical:\n  Boston:/);
});

test("comments and layout stay", async () => {
  const draft = new Draft(small);
  await accepted(small);
  changes.place(draft, { name: "SF", lat: 37.7, lon: -122.4, nodes: ["SRI"] });
  changes.link(draft, { a: "SRI", b: "UCLA", capacity: 56 });
  changes.traffic(draft, { total: 6 });
  changes.failures(draft, ["link"]);
  await accepted(draft.text);
  kept(small, draft.text);
  assert.ok(changedLines(small, draft.text).length);
});

test("a capacity in a block, and in braces", async () => {
  const draft = new Draft(small);
  changes.capacity(draft, { path: ["network", "links", "ucla-rand"], capacity: 100 });
  assert.match(draft.text, /capacity: 100   # leased/);
  changes.link(draft, { a: "UCLA", b: "RAND", capacity: 1 });
  changes.capacity(draft, { path: ["network", "links", "ucla-rand-2"], capacity: 7 });
  assert.match(draft.text, /ucla-rand-2: \{ends: \[UCLA, RAND\], capacity: 7\}/);
  await accepted(draft.text);
});

test("removing takes only the entry, and sections that it leaves empty", async () => {
  const draft = new Draft(small);
  draft.takeOut([["network", "links", "ucla-rand"], ["network", "nodes", "RAND"]]);
  assert.doesNotMatch(draft.text, /links:/);
  assert.match(draft.text, /UCLA: \{location: LA\}/);
  await accepted(draft.text);
  draft.takeOut([["network", "nodes", "UCLA"], ["physical", "LA"]]);
  assert.doesNotMatch(draft.text, /physical|network/);
  await accepted(draft.text);
});

test("an inline network, a rule list and names that need quotes", async () => {
  const text = "network: {nodes: {A: {}, B: {}}, links: {ab: {ends: [A, B], capacity: 1}}}\nrules:\n  - {nodes: A, set: {attrs.x: 1}}  # one\ndomains:\n  d: {nodes: '**', forwarding: {routing: shortest_paths}}\ndemands: {x: {source: A, destination: B, rate: 1}}\nfailures: {one: {links: '**', any: 1}}\n";
  const draft = new Draft(text);
  await accepted(text);
  changes.node(draft, { name: "C" });
  changes.link(draft, { a: "A", b: "C", capacity: 2 });
  changes.times(draft, { notice: 1, compute: 2, install: 1, follow: 9, repair: true, failures: ["one"], domains: ["d"], setAdmission: true });
  draft.takeOut([["network", "nodes", "C"], ["network", "links", "a-c"]]);
  await accepted(draft.text);
});

test("the times of a network with tunnels include the controller", async () => {
  const text = "network: {nodes: {A: {}, B: {}}, links: {ab: {ends: [A, B], capacity: 1}}}\ndomains:\n  d: {nodes: '**', forwarding: {routing: shortest_paths}, meshes: {gold: {demands: x, count: 2, routing: centralized_te}}}\n  e: {nodes: [], forwarding: {routing: shortest_paths}}\ndemands: {x: {source: A, destination: B, rate: 1}}\n";
  const draft = new Draft(text);
  changes.times(draft, { notice: 1, compute: 2, period: 30, apply: 3, install: 1, follow: 90, repair: true, failures: [], domains: ["d", "e"], controlled: ["d"], setAdmission: true });
  assert.deepEqual(draft.value(["domains", "d"]), { nodes: "**", forwarding: { routing: "shortest_paths", admission: "none" }, meshes: { gold: { demands: "x", count: 2, routing: "centralized_te", admission: "none" } }, spf_delay: 2, controller_period: 30, controller_delay: 3 });
  assert.equal(draft.value(["domains", "e", "controller_period"]), null);
  assert.match(draft.text, /switchover: false/);
});

test("a repeated node can get a link", async () => {
  const text = "network:\n  nodes:\n    leaf: {count: 4}\n    core: {}\n";
  const draft = new Draft(text);
  changes.link(draft, { a: "leaf[2]", b: "core", capacity: 10 });
  const seen = await accepted(draft.text);
  assert.equal(seen.links[0].id, "leaf-2-core");
});

test("a record added to an empty list gets its own line", () => {
  const draft = new Draft("network:\n  nodes: {}\n  links: {}\n");
  draft.add(["network", "nodes"], "Boston", "{blueprint: Site}");
  draft.add(["network", "nodes"], "Miami", "{blueprint: Site}");
  assert.equal(draft.text, "network:\n  nodes:\n    Boston: {blueprint: Site}\n    Miami: {blueprint: Site}\n  links: {}\n");
});

test("a very small or large number is written without an exponent", async () => {
  const draft = new Draft("network:\n  nodes: {A: {}, B: {}}\n");
  changes.link(draft, { a: "A", b: "B", capacity: 5e-7 });
  changes.link(draft, { a: "A", b: "B", capacity: 1e21, delay: -0 });
  assert.match(draft.text, /capacity: 0\.0000005\}/);
  assert.match(draft.text, /capacity: 1000000000000000000000, delay: 0\}/);
  assert.equal((await accepted(draft.text)).links[0].capacity, 5e-7);
});

test("the lines that differ between two texts, with the numbers of the text that has them", () => {
  const said = (before, after, most) => changedLines(before, after, most).map(({ number, text, added }) => `${added ? "+" : "-"}${number} ${text}`);
  assert.deepEqual(said("a\nb\nc", "a\nb\nc"), []);
  assert.deepEqual(said("a\nb\nc\nd", "a\nx\nc\nd\ne"), ["-2 b", "+2 x", "+5 e"]);
  assert.deepEqual(said("a\r\nb\r\n", "a\nb\nc\n"), ["+3 c"]);
  assert.deepEqual(said("", "a"), ["-1 ", "+1 a"]);
  // Any two texts: without the lines that go and with those that come, one becomes the other.
  let seed = 7;
  const next = n => { seed = seed * 48271 % 2147483647; return seed % n; }, some = () => Array.from({ length: next(12) + 1 }, () => "abc"[next(3)]);
  for (let round = 0; round < 300; round += 1) for (const most of [500, 2]) {
    const before = some(), after = some(), lines = changedLines(before.join("\n"), after.join("\n"), most);
    const gone = new Set(lines.filter(one => !one.added).map(one => one.number)), come = new Set(lines.filter(one => one.added).map(one => one.number));
    assert.deepEqual(before.filter((_, n) => !gone.has(n + 1)), after.filter((_, n) => !come.has(n + 1)));
    for (const one of lines) assert.equal(one.text, (one.added ? after : before)[one.number - 1]);
  }
});
