// The words for what can fail, and the numbers of elements that NetLab finds for a selection.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { failName, nameIn } from "../../../netlab_ui/static/pages/model/failures.js";
import { check } from "./netlab.mjs";

test("a failure is named by what it takes, in words", () => {
  const said = [
    [{ links: "**", any: 1 }, "1 × links"],
    [{ links: ["pdx-sac", "sea-den"], any: 1 }, "1 × links: pdx-sac, sea-den"],
    [{ links: "*", any: 2 }, "2 × whole links"],
    [{ nodes: ["a", "b"] }, "nodes: a, b"],
    [{ nodes: "**", match: { "attrs.role": ["leaf", "spine"] }, any: 1 }, "1 × nodes: leaf, spine"],
    [{ physical: "**", match: { "attrs.kind": "segment" }, any: 1, weight_by: "length" }, "1 × cable sections, by length"],
    [{ physical: "**", match: { "attrs.kind": "fibre" }, any: 1 }, "1 × cables and places: fibre"],
    [{ physical: "**", match: { length: { gt: 5 } }, any: 1 }, "1 × cables and places: condition on length"],
    [{ links: "**", any: "all" }, "all links together"],
    [{ links: "**", probability: 0.01 }, "links, each with chance 1%"],
    [{ links: "**", probability: "steady_state" }, "links, by uptime and repair time"],
    [{ modes: [{}, {}, {}, {}] }, "4 kinds"],
    [["one-link", { nodes: "**", any: 1 }], "one-link + 1 × nodes"],
    [[], "Nothing fails"],
  ];
  for (const [value, name] of said) assert.equal(failName(value), name);
  assert.equal(failName({ links: Array.from({ length: 30 }, (_, i) => `l${i}`), any: 1 }).endsWith("l11 and 18 more"), true);
});

test("a value that a variable stands for is read from the file", () => {
  const draft = new Draft("vars: {few: 2}\nstudy: {vars: {design: {One: {cut: []}, Two: {cut: [{links: '**', any: 4}]}}}}\nrecipe: [{wiring: {pop: single_router}}]\n");
  assert.equal(nameIn(draft, { links: "**", any: "$few" }), "2 × single wires");
  assert.equal(nameIn(draft, "$cut"), "2 variants");
});

test("NetLab counts what each selection of a file takes", async () => {
  const view = await check(`physical: {W: {attrs.kind: metro}, E: {attrs.kind: metro}, way: {ends: [W, E], length: 5, attrs.kind: fibre}}
network:
  nodes: {W: {nodes: {r: {count: 2, attrs.role: leaf}}}, e: {}}
  links: {a: {ends: ["W/r[1]", e], capacity: 1}, b: {ends: ["W/r[2]", e], capacity: 1}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {all: {source: $who, destination: '**', rate: 1, mode: pairwise}}
failures:
  leaf: {nodes: '**', match: {attrs.role: leaf}, any: 1}
  site: {nodes: W}
  mix: {modes: [{weight: 1, failures: [{links: '**', any: 1}]}, {weight: 1, failures: [leaf, {physical: '**', any: 1}]}, {weight: 1, failures: []}]}
questions: {q: {type: placement, demands: '**', failures: leaf}}
vars: {who: '**'}
`);
  assert.equal(view.refused, undefined);
  assert.deepEqual(view.selections, {
    domains: { net: { nodes: 3 } }, demands: { all: { source: 3, destination: 3 } }, questions: { q: { demands: 1 } }, health: {},
    failures: { leaf: { nodes: 2 }, site: { nodes: 1 }, mix: { modes: [[2], [2, 3], []] } },
  });
  assert.deepEqual(view.attributes, { nodes: { role: [["leaf", 2]] }, links: {}, physical: { kind: [["metro", 2], ["fibre", 1]] } });
});

test("the drawing gives the installed optics of each directed fabric role pair", async () => {
  const { refused, fabric } = await check(`components: {Box: {capex: 1}, Near: {capex: 1}, Far: {capex: 1}}
network:
  nodes:
    P:
      nodes:
        l: {attrs.role: leaf, hardware: {component: Box, default_optic: Near}}
        s: {attrs.role: spine, hardware: {component: Box, default_optic: Far}}
        c: {attrs.role: core, hardware: {component: Box, default_optic: Near}}
    Q: {nodes: {l: {attrs.role: leaf, hardware: {component: Box, default_optic: Far}}}}
  links:
    inside: {ends: [P/l, P/s], capacity: 1, attrs.kind: fabric}
    other: {ends: [P/c, P/s], capacity: 1}
    between: {ends: [P/l, Q/l], capacity: 1}
`);
  assert.equal(refused, undefined);
  assert.deepEqual(fabric.pairs, { "leaf->spine": ["Near"], "spine->leaf": ["Far"] });
  assert.deepEqual(Object.keys(fabric.components).sort(), ["Far", "Near"]);
});
