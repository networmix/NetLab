// A fact of some nodes: every other statement of the file keeps its reach, also in the variants that are not on the page.
import assert from "node:assert/strict";
import test from "node:test";
import { changes } from "../../../netlab_ui/static/editing/changes.js";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { addressesOf, giveFact } from "../../../netlab_ui/static/editing/facts.js";
import { indexModel, level } from "../../../netlab_ui/static/editing/levels.js";
import { drawingPath } from "../../../netlab_ui/static/map/path.js";
import { text } from "../../../netlab_ui/static/pages/model/text.js";
import { accepted, check, delivered, joined } from "./netlab.mjs";

const variant = (as, n, m) => `vars: {as: ${as}, n: ${n}, m: ${m}}`, counts = [0, 1, 2, 5];
const file = (nodes, rules = [], blueprints = "") => `${variant(7, 2, 2)}
blueprints: {${blueprints}}
network:
  nodes:
${["x: {}", ...nodes].map(one => `    ${one}\n`).join("")}${rules.length ? `rules:\n${rules.map(one => `  - {${one}}\n`).join("")}` : ""}`;
const inVariant = (text, ...vars) => text.replace(/^vars: .*$/m, variant(...vars));
const seen = new Map();  // Many edits make the same variant.
const network = text => { if (!seen.has(text)) seen.set(text, check(text)); return seen.get(text); };
const family = address => address.replace(/\[[^\]]*\]/g, "");
/** Whether an address of these tests, in which a step without a number means all members, reaches a node. */
const reaches = (address, id) => { const [a, b] = [address.split("/"), id.split("/")]; return a.length === b.length && a.every((step, i) => step === b[i] || step === family(b[i])); };

const body = "P: {nodes: {r: {asn: $as}, s: {count: 2, asn: $as}}}", bare = "P: {nodes: {r: {}, s: {count: 2}}}", grows = "P: {nodes: {r: {asn: $as}, s: {count: $m, asn: $as}}}";
const edge = "edge: {count: $n, asn: $as}", open = "edge: {count: $n}", spare = "spare: {count: $m}";
const cases = {
  "a family": [file([edge, spare]), ["edge[1]"], ["edge[2]"], ["edge"], ["edge[1]", "x"]],
  "a family with a member": [file([edge, "'edge[1]': {asn: 5, attrs.x: 1}"]), ["edge[1]"], ["edge[2]"], ["edge"]],
  "a range": [file([open, "'edge[1..2]': {asn: $as, attrs.x: 1}"]), ["edge[1]"], ["edge[2]"], ["edge"]],
  "a rule for a family": [file([open, spare], ["nodes: edge, set: {asn: $as}"]), ["edge[1]"], ["edge[2]"], ["edge"], ["spare"]],
  "a rule for two families": [file([open, spare], ["nodes: [edge, spare], set: {asn: $as}"]), ["edge[1]"], ["edge"], ["spare"], ["edge", "spare[1]"]],
  "a rule for a family and a node": [file([open, spare], ["nodes: [edge, spare, x], set: {asn: $as, attrs.x: 1}"]), ["edge[1]"], ["edge"], ["x"]],
  "a rule for a range": [file([open], ["nodes: 'edge[1..2]', set: {asn: $as}"]), ["edge[1]"], ["edge[2]"], ["edge"]],
  "copies": [file(["a: {blueprint: P}", "b: {blueprint: P}"], [], grows), ["a/r"], ["a/s[1]"], ["a/s"], ["a/r", "a/s", "b/r", "b/s"]],
  "a family of copies": [file(["pod: {count: $n, blueprint: P}", "b: {blueprint: P}"], [], body), ["pod[1]/r"], ["pod[1]/s[2]"], ["pod/r"], ["pod/s[1]"], ["pod[1]/r", "pod[1]/s"], ["b/s"]],
  "a rule for nodes of copies": [file(["pod: {count: $n, blueprint: P}"], ["nodes: [pod/s, x], set: {asn: $as}"], bare), ["pod[1]/s[1]"], ["pod[2]/s"], ["pod/s"], ["pod/s[2]"], ["pod[1]/r"]],
  "copies that differ": [file(["pod: {count: $n, blueprint: P, nodes: {'s[1]': {asn: 5}}}", "a: {blueprint: P, params: {r.asn: 6}}"], [], "P: {params: {r.asn: $as}, nodes: {r: {}, s: {count: 2}}}"), ["pod[1]/s"], ["pod[1]/s[1]"], ["pod/s"], ["a/r"], ["pod[1]/r"]],
  "a copy in a copy": [file(["a: {blueprint: P}", "c: {blueprint: P}"], [], "Q: {nodes: {r: {asn: $as}}}, P: {nodes: {b: {blueprint: Q}}}"), ["a/b/r"]],
  "a node in a node of a copy": [file(["a: {blueprint: P}", "b: {blueprint: P}"], [], "P: {nodes: {h: {nodes: {r: {asn: $as}}}}}"), ["a/h/r"]],
};

test("a change of some nodes changes no other node in any variant", async () => {
  for (const [name, [text, ...edits]] of Object.entries(cases)) {
    for (const nodes of edits) {
      let made = 0;
      for (const [n, m] of [[1, 2], [2, 0], [2, 2]]) {
        const from = inVariant(text, 7, n, m), view = await network(from), draft = new Draft(from);
        if (view.refused || !nodes.every(one => view.nodes.some(({ id }) => reaches(one, id)))) continue;
        made += 1;
        assert.equal(changes.asn(draft, { view, nodes, asn: 9 }), null, `${name}: ${nodes}`);
        for (const n of counts) for (const m of text.includes("$m") ? counts : [2]) {
          const [before, after] = await Promise.all([text, draft.text].map(one => network(inVariant(one, 8, n, m)))), about = `${name}: ${nodes} with ${[n, m]}\n${draft.text}`;
          if (before.refused) continue;
          // A member that has a record of its own has to be there.
          const all = before.nodes.map(({ id }) => id), missing = nodes.some(one => one.includes("[") && !all.some(id => reaches(one, id)));
          if (missing) assert.match(String(after.refused ?? "does not resolve"), /does not resolve/, about);
          if (missing && after.refused) continue;
          assert.equal(after.refused, undefined, `${after.refused} ${about}`);
          assert.deepEqual(after.nodes.map(({ id, asn }) => [id, asn]), before.nodes.map(({ id, asn }) => [id, nodes.some(one => reaches(one, id)) ? 9 : asn]), about);
        }
      }
      assert.ok(made, `${name}: ${nodes}`);
    }
  }
});

test("a rule that also reaches other nodes stays, and the edit names it", async () => {
  const rules = {
    "nodes: '**', set: {asn: $as}": "edge[1]", "nodes: '*', set: {asn: $as}": "edge", "nodes: ['ed*', x], set: {asn: $as}": null,
    "nodes: '**', match: {attrs.core: true}, set: {asn: $as}": "edge[1]", "nodes: 'edge[position 1 in cycles of 2]', set: {asn: $as}": "edge[1]",
    "nodes: {nodes: edge}, set: {asn: $as}": "edge[1]",
  };
  for (const [rule, node] of Object.entries(rules)) {
    const text = file(["edge: {count: $n, attrs.core: true}", spare], ["nodes: x, set: {attrs.x: 1}", rule]), view = await check(text);
    if (node === null) { assert.ok(view.refused, "a name has no other wildcard"); continue; }
    assert.equal(view.refused, undefined, `${view.refused}`);
    const said = changes.asn(new Draft(text), { view, nodes: [node], asn: 9 });
    assert.deepEqual([said?.reason, said?.about.line, said?.about.nodes], ["rule", 10, node], rule);
  }
  // The view of a study has no lines.
  const plain = file([open], ["nodes: '**', set: {asn: $as}"]), view = await accepted(plain);
  for (const { fields } of view.nodes) for (const place of fields.asn.places) place.line = 0;
  assert.equal(changes.asn(new Draft(plain), { view, nodes: ["edge"], asn: 9 }).about.line, 8);
  // The line is that of the text before the edit has written a record above it.
  const mixed = file([open, "'edge[1..2]': {attrs.x: 1}", "pair: {expand: {vars: [{i: [1, 2]}, {j: [1, 2]}]}}", "'pair[1][*]': {asn: 5}"], ["nodes: edge, set: {asn: $as}"]);
  const about = changes.asn(new Draft(mixed), { view: await accepted(mixed), nodes: ["edge[1]", "pair[1][2]"], asn: 9 });
  assert.deepEqual([about.reason, about.about.line], ["record", 9]);
  const text = file([open, spare], ["nodes: '**', set: {asn: $as}"]), spares = await accepted(text), draft = new Draft(text);
  assert.equal(changes.asn(draft, { view: spares, nodes: ["spare[1]"], asn: 9 }).reason, "rule");
});

test("a statement of a file that a recipe adds is named with its file and line", async () => {
  const part = (node, rules = "") => `vars: {as: 7, n: 2}
network:
  nodes:
    A: {}
    ${node}
${rules}`;
  const step = "  - add: {file: part.yaml}\n", inline = "  - add:\n      network: {nodes: {B: {attrs.b: 1}}}\n      rules:\n";
  const told = async (text, file, nodes = ["edge[1]"]) => {
    const view = await joined(text, { "part.yaml": file }), draft = new Draft(text);
    assert.equal(view.refused, undefined);
    const refused = changes.asn(draft, { view, nodes, asn: 9 });
    return refused && [refused.reason, refused.about.line, refused.about.file?.split("/").at(-1)];
  };
  const wide = "rules:\n  - {nodes: A, set: {attrs.x: 1}}\n  - {nodes: edge, set: {asn: $as}}\n";
  assert.deepEqual(await told(`recipe:\n${step}`, part("edge: {count: $n}", wide)), ["rule", 8, "part.yaml"]);
  assert.deepEqual(await told(`recipe:\n${step}`, part("edge: {count: $n, asn: $as}")), ["record", 5, "part.yaml"]);
  // Rules of the text before and after those of the file keep their own lines.
  const both = `network: {nodes: {Z: {}}}\nrules:\n  - {nodes: Z, set: {asn: 5}}\nrecipe:\n${step}${inline}        - {nodes: '*', match: {attrs.b: 1}, set: {asn: 6}}\n`;
  assert.deepEqual(await told(both, part("edge: {count: $n}", wide)), ["rule", 8, "part.yaml"]);
  assert.deepEqual(await told(both, part("edge: {count: $n}", wide), ["B"]), ["rule", 9, undefined]);
  // A plain rule in a step is taken apart as at the start of the file.
  const plain = `network: {nodes: {}}\nrecipe:\n${step}${inline.replace("{B:", "{C: {}, B:")}        - {nodes: [C, B], set: {asn: 6}}\n`, view = await joined(plain, { "part.yaml": part("edge: {count: $n}") }), draft = new Draft(plain);
  assert.equal(changes.asn(draft, { view, nodes: ["B"], asn: 9 }), null);
  const after = await joined(draft.text, { "part.yaml": part("edge: {count: $n}") });
  assert.deepEqual(Object.fromEntries(after.nodes.map(node => [node.id, node.asn])), { A: null, B: 9, C: 6, "edge[1]": null, "edge[2]": null });
  const study = `vars: {k: 1}\nnetwork: {nodes: {Z: {attrs.k: $k}}}\nrecipe:\n${step}study: {vars: {k: [1, 2]}}\n`;
  assert.deepEqual(await told(study, part("edge: {count: $n}", wide)), ["rule", 8, "part.yaml"]);
});

test("the sentence of a refusal never has a line that is not known", () => {
  const about = { nodes: "edge[1]", fact: "asn" };
  for (const reason of ["rule", "record"]) {
    assert.match(text.fact[reason]({ ...about, line: 10, file: "part.yaml" }), /ine 10 of part\.yaml gives asn to edge\[1\]/);
    assert.match(text.fact[reason]({ ...about, line: 0, file: "part.yaml" }), /^[^0]*part\.yaml gives asn to edge\[1\][^0]*$/);
  }
  assert.match(text.fact.rule({ ...about, line: 0, file: null }), /^A rule of the recipe gives/);
});

test("a mark stands for a member or for its family, whatever the number of members is now", async () => {
  const text = `vars: {n: 1}
physical: {X: {attrs.lat: 1, attrs.lon: 1}, Y: {attrs.lat: 50, attrs.lon: 50}}
blueprints: {P: {nodes: {r: {}, s: {count: 2}}}}
network:
  nodes:
    edge: {count: $n}
    pod: {count: 2, blueprint: P}
    at: {count: $n, location: X}
    far: {count: 2}
    'far[1]': {location: X}
    'far[2]': {location: Y}
`;
  const view = await accepted(text), index = indexModel(view), draft = new Draft(text);
  const of = (at, name) => addressesOf(draft, level(index, at).items.find(one => one.path.at(-1).name === name)).sort();
  assert.deepEqual(of([], "edge"), ["edge"]);
  assert.deepEqual(of(drawingPath("node", "edge"), "edge[1]"), ["edge[1]"]);
  assert.deepEqual(of([], "pod"), ["pod/r", "pod/s"]);
  assert.deepEqual(of(drawingPath("node", "pod"), "pod[2]"), ["pod[2]/r", "pod[2]/s"]);
  assert.deepEqual(of([], "X"), ["at", "far[1]"]);
  assert.deepEqual(of(drawingPath("place", "X"), "far"), ["far[1]"]);
  assert.deepEqual(of(drawingPath("place", "X"), "at"), ["at"]);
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
    assert.equal(changes.asn(draft, { view, nodes: ["edge[1]"], asn: 65001 }), null);
    const after = draft.text;
    assert.deepEqual(await delivered(before), [3, 0]);
    assert.deepEqual(await delivered(after), [3, 0], after);
  }
});

test("nodes change what they accept by the same rules", async () => {
  const of = view => Object.fromEntries(view.nodes.map(({ id, allowas_in: value }) => [id, value])), fact = "allowas_in";
  const text = file(["leaf: {count: 3}", "A: {asn: 1}"], ["nodes: [A, leaf], set: {allowas_in: $limit}"]).replace("vars: {", "vars: {limit: 2, ")
    + "domains: {net: {nodes: A, forwarding: {routing: bgp, igp: shortest_paths, admission: none}}}\n";
  const draft = new Draft(text);
  assert.equal(giveFact(draft, { view: await accepted(text), nodes: ["leaf[1]"], fact, value: 0 }), null);
  assert.deepEqual(of(await accepted(draft.text)), { A: 2, x: null, "leaf[1]": 0, "leaf[2]": 2, "leaf[3]": 2 });
  assert.match(draft.text, /allowas_in: \$limit/);
});

test("nodes change what they announce by the same rules", async () => {
  const of = view => Object.fromEntries(view.nodes.map(({ id, ebgp_export: value }) => [id, value])), fact = "ebgp_export";
  const text = file(["leaf: {count: 3}", "A: {asn: 1}"], ["nodes: [A, leaf], set: {ebgp_export: $policy}"]).replace("vars: {", "vars: {policy: own, ")
    + "domains: {net: {nodes: A, forwarding: {routing: bgp, igp: shortest_paths, admission: none}}}\n";
  const seen = await accepted(text), draft = new Draft(text);
  assert.equal(giveFact(draft, { view: seen, nodes: ["leaf[1]"], fact, value: "all" }), null);
  assert.deepEqual(of(await accepted(draft.text)), { A: "own", x: null, "leaf[1]": "all", "leaf[2]": "own", "leaf[3]": "own" });
  assert.match(draft.text, /ebgp_export: \$policy/);
  const wide = file([open], ["nodes: '**', set: {ebgp_export: all}"]), view = await accepted(wide);
  assert.equal(giveFact(new Draft(wide), { view, nodes: ["edge[1]"], fact, value: "own" }).reason, "rule");
  const recipe = "recipe:\n  - add: {file: part.yaml}\n", part = "network: {nodes: {edge: {count: 2, asn: 1}}}\nrules:\n  - {nodes: edge, set: {ebgp_export: own}}\ndomains: {net: {nodes: '**', forwarding: {routing: bgp, igp: shortest_paths, admission: none}}}\n";
  const { about } = giveFact(new Draft(recipe), { view: await joined(recipe, { "part.yaml": part }), nodes: ["edge[1]"], fact, value: "all" });
  assert.deepEqual([about.line, about.file.split("/").at(-1)], [3, "part.yaml"]);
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
  assert.equal(giveFact(draft, { view, nodes: ["edge[1]", "leaf[1]"], fact: "ebgp_export", value: "all" }), null);
  assert.deepEqual(await delivered(text), [0, 3]);
  assert.deepEqual(await delivered(draft.text), [0, 3], draft.text);
});
