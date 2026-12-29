// Routing, AS numbers and times: NetLab reads what the forms write.
import assert from "node:assert/strict";
import test from "node:test";
import { changes } from "../../../netlab_ui/static/editing/changes.js";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { accepted, delivered, model } from "./netlab.mjs";

const numbers = view => Object.fromEntries(view.nodes.map(node => [node.id, node.asn]));
const change = async (text, name, options) => { const draft = new Draft(text); changes[name](draft, { view: await accepted(text), ...options }); return draft.text; };

const plain = `units: {rate: Gb/s}
network:
  nodes:
    A: {}
    B:
      attrs.note: old   # kept
    leaf: {count: 3}
  links:
    ab: {ends: [A, B], capacity: 10}
    bl: {ends: [B, leaf], capacity: 10}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: controlled}}
demands:
  all: {source: '**', destination: '**', rate: 1, mode: pairwise}
failures:
  one-link: {links: '**', any: 1}
questions:
  loss-one-link: {type: placement, demands: '**', failures: one-link}
`;

test("BGP gives every node a number, and goes back to shortest paths", async () => {
  const text = await change(plain, "routing", { name: "net", routing: "bgp" }), seen = await accepted(text);
  assert.deepEqual(numbers(seen), { A: 65000, B: 65000, "leaf[1]": 65000, "leaf[2]": 65000, "leaf[3]": 65000 });
  assert.equal(seen.domains[0].routing, "bgp");
  assert.equal(seen.domains[0].admission, "none");
  assert.deepEqual(seen.questions.map(one => one.type), ["placement"]);  // The questions stay: Run asks for the times that BGP needs.
  assert.ok(text.includes("attrs.note: old   # kept"));
  const back = await accepted(await change(text, "routing", { name: "net", routing: "shortest_paths" }));
  assert.equal(back.domains[0].igp, null);
});

test("nodes change their AS one by one, also inside a family", async () => {
  let text = await change(plain, "routing", { name: "net", routing: "bgp" });
  for (const [ids, asn] of [[["B"], 65010], [["leaf[2]"], 65010], [["leaf[3]"], 65020], [["leaf[2]"], 65020]]) text = await change(text, "asn", { ids: new Set(ids), asn });
  assert.deepEqual(numbers(await accepted(text)), { A: 65000, B: 65010, "leaf[1]": 65000, "leaf[2]": 65020, "leaf[3]": 65020 });
  text = await change(text, "asn", { ids: new Set(["leaf[1]", "leaf[2]", "leaf[3]"]), asn: 7 });
  assert.deepEqual(numbers(await accepted(text)), { A: 65000, B: 65010, "leaf[1]": 7, "leaf[2]": 7, "leaf[3]": 7 });
  assert.ok(!text.includes("rules:"), text);
});

test("a change of some nodes leaves what the file says of the others, also as a variable", async () => {
  const file = (nodes, rest = "", blueprints = "") => `vars: {as: 7, n: 3}\nblueprints: {${blueprints}}\nnetwork:\n  nodes:\n${nodes.map(one => `    ${one}\n`).join("")}${rest}`;
  const body = "P: {nodes: {r: {asn: $as}, s: {count: 2, asn: $as}}}", bare = "P: {nodes: {r: {}, s: {count: 2}}}";
  const cases = {
    "one member": [file(["leaf: {count: $n, asn: $as}   # all"]), ["leaf[2]"]],
    "several members": [file(["leaf: {count: $n, asn: $as}", "A: {asn: $as}"]), ["leaf[1]", "leaf[3]"]],
    "a member with a record": [file(["leaf: {count: $n, asn: $as}", "'leaf[2]': {attrs.x: 1}"]), ["leaf[2]"]],
    "a range with a value of its own": [file(["leaf: {count: $n}", "'leaf[1..2]': {asn: $as, attrs.x: 1}"]), ["leaf[2]"]],
    "a rule for a family": [file(["leaf: {count: $n}", "spine: {count: $n}"], "rules:\n  - {nodes: [leaf, spine], set: {asn: $as}}\n"), ["leaf[1]", "leaf[2]"]],
    "a rule for all nodes with another fact": [file(["leaf: {count: $n}", "A: {}", "B: {}"], "rules:\n  - {nodes: '**', set: {asn: $as, attrs.x: 1}}\n"), ["leaf[2]", "A"]],
    "a rule for a range": [file(["leaf: {count: $n}"], "rules:\n  - {nodes: 'leaf[1..3]', set: {asn: $as}}\n"), ["leaf[2]"]],
    "a rule for nodes of copies": [file(["pod: {count: $n, blueprint: P}"], "rules:\n  - {nodes: pod/s, set: {asn: $as}}\n", bare), ["pod[2]/s[1]"]],
    "a node of a copy": [file(["a: {blueprint: P}", "b: {blueprint: P}"], "", body), ["a/r"]],
    "a member in a copy": [file(["a: {blueprint: P}", "b: {blueprint: P}"], "", body), ["a/s[1]"]],
    "a family in a copy": [file(["a: {blueprint: P, nodes: {'s[1]': {asn: 5}}}", "b: {blueprint: P}"], "", body), ["a/s[1]", "a/s[2]"]],
    "a whole copy of a family": [file(["pod: {count: $n, blueprint: P}"], "", body), ["pod[2]/r", "pod[2]/s[1]", "pod[2]/s[2]"]],
    "a copy inside a copy": [file(["a: {blueprint: P}", "c: {blueprint: P}"], "", "Q: {nodes: {r: {asn: $as}}}, P: {nodes: {b: {blueprint: Q}}}"), ["a/b/r"]],
    "a node inside a node of a copy": [file(["a: {blueprint: P}", "b: {blueprint: P}"], "", "P: {nodes: {h: {nodes: {r: {asn: $as}}}}}"), ["a/h/r"]],
    "a parameter of copies": [file(["a: {blueprint: P, params: {r.asn: 5}}", "b: {blueprint: P}", "c: {blueprint: P}"], "", "P: {params: {r.asn: $as}, nodes: {r: {}}}"), ["b/r"]],
  };
  const rows = ["as: 7, n: 3", "as: 8, n: 5"], row = (text, vars) => text.replace(rows[0], vars);
  for (const [name, [text, ids]] of Object.entries(cases)) {
    for (const [now, every] of [[ids, false], [(await accepted(text)).nodes.map(node => node.id), true]]) {
      const first = await change(text, "asn", { ids: new Set(ids), asn: 9 }), after = every ? await change(first, "asn", { ids: new Set(now), asn: 10 }) : first;
      for (const vars of rows) {
        const expected = numbers(await accepted(row(text, vars))), seen = numbers(await accepted(row(after, vars)));
        for (const id of now) expected[id] = every ? 10 : 9;
        for (const [id, asn] of Object.entries(expected)) if (now.includes(id) || !every) assert.equal(seen[id], asn, `${name}, ${vars}: ${id}\n${after}`);
      }
    }
  }
});

test("a study answers for the other nodes as before the change of one", async () => {
  // C has the AS of the second row, and a router refuses a route that has its own AS in it.
  const text = stated => `vars: {as: 65003}
units: {rate: Gb/s}
network:
  nodes:
    A: {asn: 65001}
    B: {asn: 65002}
    M: {asn: 65009}
    C: {asn: 65005}
    edge: {count: 2${stated.record}}
    spare: {asn: $as}
  links:
    ab: {ends: [A, B], capacity: 10}
    ae: {ends: [A, 'edge[1]'], capacity: 10}
    be: {ends: [B, 'edge[2]'], capacity: 10}
    em: {ends: ['edge[2]', M], capacity: 10}
    mc: {ends: [M, C], capacity: 10}
${stated.rule}domains:
  wan: {nodes: '**', forwarding: {routing: bgp, igp: shortest_paths, admission: none}}
demands:
  bc: {source: B, destination: C, rate: 3}
questions:
  q: {type: placement, demands: bc}
study:
  vars: {as: [65003, 65005]}
  metrics: [delivered]
  placement: q
`;
  for (const stated of [{ record: ", asn: $as", rule: "" }, { record: "", rule: "rules:\n  - {nodes: edge, set: {asn: $as}}\n" }]) {
    const before = text(stated), draft = new Draft(before), view = await accepted(before.split("study:")[0]);
    changes.asn(draft, { view, ids: new Set(["edge[1]"]), asn: 65001 });
    const after = draft.text;
    assert.deepEqual(await delivered(before), [3, 0]);
    assert.deepEqual(await delivered(after), [3, 0], after);
  }
});

test("copies of a place can stand in different AS", async () => {
  const sites = model("sites"), view = await accepted(sites);
  const first = view.nodes.filter(node => node.place === view.nodes[0].place).map(node => node.id);
  let text = await change(sites, "asn", { ids: new Set(view.nodes.map(node => node.id)), asn: 65000 });
  text = await change(text, "asn", { ids: new Set(first), asn: 65001 });
  const now = numbers(await accepted(text));
  for (const [id, asn] of Object.entries(now)) assert.equal(asn, first.includes(id) ? 65001 : 65000, id);
});

test("times are written once and then changed in place", async () => {
  let text = await change(plain, "routing", { name: "net", routing: "bgp" });
  const undelayed = [["network", "links", "ab"], ["network", "links", "bl"]];
  const times = { unit: "ms", notice: 50, compute: 100, decide: 100, install: 200, delay: 10, undelayed, follow: 5000, repair: false, failures: ["one-link"], domains: ["net"] };
  text = await change(text, "times", times);
  assert.equal(await change(text, "times", times), text);
  const again = await change(text, "times", { ...times, notice: 60, undelayed: [["network", "links", "ab"]], delay: 5 });
  assert.equal(again.split("\n").length, text.split("\n").length);
  assert.match(again, /detection_time: 60/);
  const seen = await accepted(again);
  assert.equal(seen.questions.filter(one => one.type === "loss_over_time").length, 1);
  assert.equal(seen.units.time, "ms");
  assert.deepEqual(seen.links.map(link => link.delay), [5, 10, 10, 10]);
  assert.ok(!again.includes("links: '**', set"), again);
});

test("the delay of a link is its own, or that of its cable", async () => {
  const cabled = `units: {rate: Gb/s, time: ms, length: km}
physical:
  X: {}
  Y: {}
  long: {ends: [X, Y], length: 800, delay_per_length: 0.005}
network:
  nodes: {A: {location: X}, B: {location: Y}}
  links:
    over: {ends: [A, B], capacity: 10, via: long}
    own: {ends: [A, B], capacity: 10, via: long, delay: {A: 7.3, B: 7}}
    none: {ends: [A, B], capacity: 10}
`;
  const seen = await accepted(cabled), delays = Object.fromEntries(seen.links.map(link => [link.id, link.delay]));
  assert.deepEqual(delays, { over: 4, own: [7.3, 7], none: null });
  const next = await accepted(await change(cabled, "link", { a: "A", b: "B", capacity: 5, delay: 2.5 }));
  assert.equal(next.links.find(link => link.capacity === 5).delay, 2.5);
});

const all = { notice: 1, compute: 2, install: 3, follow: 60, repair: false, failures: ["one-link"], domains: ["net"] };
const detection = async text => { const { stated, without } = (await accepted(text)).times.detection_time; const sum = {}; for (const { value, count } of stated) sum[value] = (sum[value] ?? 0) + count; return [sum, without]; };

test("times written at single nodes stay, and the others get the value of the form", async () => {
  const own = plain.replace("    A: {}", "    A: {detection_time: 5}"), first = await accepted(own);
  const text = await change(own, "times", { ...all, times: first.times });
  assert.deepEqual(await detection(text), [{ 1: 4, 5: 1 }, []]);
  // The form opens again with the most common value, and changes only that.
  const again = await change(text, "times", { ...all, notice: 7, times: (await accepted(text)).times });
  assert.deepEqual(await detection(again), [{ 7: 4, 5: 1 }, []]);
  assert.equal(again.split("\n").length, text.split("\n").length);
});

test("nodes change what they announce, also those that a rule for a study gives it to", async () => {
  const policies = view => Object.fromEntries(view.nodes.map(node => [node.id, node.ebgp_export]));
  const bgp = await change(plain, "routing", { name: "net", routing: "bgp" }), fact = "ebgp_export";
  assert.deepEqual(Object.values(policies(await accepted(bgp))), Array(5).fill(null));
  let text = await change(bgp, "nodeFact", { ids: new Set(["A", "leaf[2]"]), fact, value: "own" });
  assert.deepEqual(policies(await accepted(text)), { A: "own", B: null, "leaf[1]": null, "leaf[2]": "own", "leaf[3]": null });
  text = await change(text, "nodeFact", { ids: new Set(["leaf[2]"]), fact, value: "all" });
  assert.deepEqual(policies(await accepted(text)), { A: "own", B: null, "leaf[1]": null, "leaf[2]": "all", "leaf[3]": null });
  const ruled = `vars: {policy: own}\n${bgp}rules:\n  - {nodes: [A, leaf], set: {ebgp_export: $policy}}\n`;
  text = await change(ruled, "nodeFact", { ids: new Set(["leaf[1]"]), fact, value: "all" });
  assert.deepEqual(policies(await accepted(text)), { A: "own", B: null, "leaf[1]": "all", "leaf[2]": "own", "leaf[3]": "own" });
  assert.match(text, /ebgp_export: \$policy/);
});

test("a study over a policy answers for the other exit as before the change of one", async () => {
  const text = `vars: {policy: own}
units: {rate: Gb/s}
network:
  nodes:
    A: {asn: 65001}
    B: {asn: 65002}
    C: {asn: 65005, ebgp_export: own}
    edge: {count: 2, asn: 65003, ebgp_export: $policy}
    leaf: {count: 2, asn: 65004}
  links:
    ab: {ends: [A, B], capacity: 10}
    e1: {ends: [A, 'edge[1]'], capacity: 10}
    e2: {ends: [B, 'edge[2]'], capacity: 10}
    ec: {ends: ['edge[2]', C], capacity: 10}
    l1: {ends: [A, 'leaf[1]'], capacity: 10}
rules:
  - {nodes: leaf, set: {ebgp_export: $policy}}
domains:
  wan: {nodes: [A, B, C, edge, leaf], forwarding: {routing: bgp, admission: none}}
demands:
  bc: {source: B, destination: C, rate: 3}
questions:
  q: {type: placement, demands: bc}
study:
  vars: {policy: [own, all]}
  metrics: [delivered]
  placement: q
`;
  const draft = new Draft(text), view = await accepted(text.split("study:")[0]);
  changes.nodeFact(draft, { view, ids: new Set(["edge[1]", "leaf[1]"]), fact: "ebgp_export", value: "all" });
  assert.deepEqual(await delivered(text), [0, 3]);
  assert.deepEqual(await delivered(draft.text), [0, 3], draft.text);
});

test("two statements about one node change together", async () => {
  const both = `${plain.replace("    A: {}", "    A: {detection_time: 1}")}rules:\n  - {nodes: '**', set: {detection_time: 1}}\n`;
  assert.deepEqual(await detection(await change(both, "times", { ...all, notice: 4, times: (await accepted(both)).times })), [{ 4: 5 }, []]);
});

test("a delay that a rule gives to all domains changes in the rule", async () => {
  const ruled = `${plain}rules:\n  - {domains: '**', set: {spf_delay: 9}}\n`;
  const text = await change(ruled, "times", { ...all, times: (await accepted(ruled)).times });
  assert.deepEqual((await accepted(text)).domains.map(one => one.spf_delay), [2]);
  assert.match(text, /set: \{spf_delay: 2\}/);
});

test("a node leaves an AS that a rule gives to a family, a range or every node", async () => {
  const rules = {
    "nodes: leaf, set: {asn: 7}": { "leaf[1]": 7, "leaf[2]": 9, "leaf[3]": 7 },
    "nodes: 'leaf[2..3]', set: {asn: 7}": { "leaf[1]": undefined, "leaf[2]": 9, "leaf[3]": 7 },
    "nodes: '**', set: {asn: 7, attrs.core: true}": { A: 7, B: 7, "leaf[1]": 7, "leaf[2]": 9, "leaf[3]": 7 },
  };
  for (const [rule, expected] of Object.entries(rules)) {
    const text = await change(`${plain}rules:\n  - {${rule}}   # kept\n`, "asn", { ids: new Set(["leaf[2]"]), asn: 9 });
    const now = numbers(await accepted(text));
    for (const [id, asn] of Object.entries(expected)) assert.equal(now[id] ?? undefined, asn, `${rule}: ${id}\n${text}`);
    assert.equal(text.includes("attrs.core: true"), rule.includes("attrs.core"));
  }
});
