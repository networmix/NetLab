// What leaves a model together with a node, a place or a cable, and one step of undo that brings it back.
import assert from "node:assert/strict";
import test from "node:test";

import {
  EditorState, history, isolateHistory, undo,
} from "../../../netlab_ui/static/editor-deps.js";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { removal } from "../../../netlab_ui/static/editing/removal.js";
import { deleteLabel } from "../../../netlab_ui/static/editing/text.js";
import { readWireKey } from "../../../netlab_ui/static/map/network.js";
import { accepted, model } from "./netlab.mjs";

const small = `units: {rate: Gb/s}
physical:
  X: {attrs.lat: 1, attrs.lon: 1}
  Y: {attrs.lat: 2, attrs.lon: 2}
network:
  nodes:
    A: {location: X, asn: 1}   # the first
    B: {location: Y}
    C: {location: Y}
  links:
    # the only way out of A
    ab: {ends: [A, B], capacity: 1}
    bc: {ends: [B, C], capacity: 1}
rules:
  - {nodes: [A, B], set: {attrs.core: true}}
  - {nodes: A, set: {attrs.edge: true}}
  - {links: '**', match: {ends: [A, '**']}, set: {attrs.near: true}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  ab: {source: A, destination: B, rate: 1}  # to B
  bc: {source: B, destination: C, rate: 1}
  all: {source: [A, B], destination: C, rate: 1, mode: combine}
failures:
  cut: {links: ab}
  any: {links: '**', any: 1}
  mix:
    modes:
      - {weight: 1, failures: [{nodes: A}]}
      - {weight: 2, failures: [{links: bc}]}
questions:
  lost: {type: placement, demands: '**', failures: [cut, any]}
  one: {type: placement, demands: ab}
  after-cut: {type: placement, demands: bc, failures: cut}
  mixed: {type: placement, demands: bc, failures: mix, iterations: 10, seed: 1}
study:
  vars: {seed: [1, 2]}
  placement: one
`;
const plan = async (text, ...paths) => {
  const draft = new Draft(text), view = await accepted(text.replace(/study:[^]*/, ""));
  return [draft, removal(draft, view, paths)];
};

test("a node goes with its links, and what names only them goes too", async () => {
  const [draft, found] = await plan(small, ["network", "nodes", "A"]);
  assert.equal(draft.text, small, "asking changes nothing");
  assert.deepEqual([found.nodes, found.links.map(readWireKey)], [["A"], [["ab", "A", "B"]]]);
  assert.deepEqual([found.demands, found.failures], [["ab"], ["cut"]]);
  assert.deepEqual(found.namedLines.map(line => small.split("\n")[line - 1].trim()), [
    "ab: {source: A, destination: B, rate: 1}  # to B",
    "all: {source: [A, B], destination: C, rate: 1, mode: combine}",
    "cut: {links: ab}",
    "- {weight: 1, failures: [{nodes: A}]}",
  ]);
  assert.deepEqual([found.questions.sort(), found.rules], [["after-cut", "one"], 2]);
  assert.equal(deleteLabel("nodes", found), "Delete node, 1 link, 1 demand, 1 failure, 2 questions, 2 rules");
  const { affected } = found.remove();
  assert.deepEqual(affected.map(({ name, rule }) => name ?? `Rule ${rule}`),
    ["Rule 1", "all", "mix", "lost", "study: placement"]);
  for (const { path, line } of affected.filter(({ path }) => path[0] !== "study")) {
    const pair = draft.exact(path);
    assert.equal(draft.lineOf((pair.key ?? pair.value).range[0]), line);
  }
  const seen = await accepted(draft.text.replace(/study:[^]*/, ""));
  assert.deepEqual(seen.questions.map(one => one.name), ["lost", "mixed"]);
  // The lists go on without the name, and every other line is as it was.
  const changed = {
    "  - {nodes: [A, B], set: {attrs.core: true}}": "  - {nodes: [B], set: {attrs.core: true}}",
    "  all: {source: [A, B], destination: C, rate: 1, mode: combine}": "  all: {source: [B], destination: C, rate: 1, mode: combine}",
    "  lost: {type: placement, demands: '**', failures: [cut, any]}": "  lost: {type: placement, demands: '**', failures: [any]}",
  };
  const gone = [/^    A:/, /^    ab:/, /^  - \{nodes: A,/, /match: \{ends/, /^  ab:/, /^  cut:/, /\{nodes: A\}\]/, /^  one:/, /^  after-cut:/, /^  placement:/];
  const expected = small.split("\n").filter(line => !gone.some(one => one.test(line))).map(line => changed[line] ?? line);
  assert.equal(draft.text, expected.join("\n"));
});

test("one undo brings all of it back", async () => {
  const [draft, found] = await plan(small, ["network", "nodes", "A"]);
  found.remove();
  let state = EditorState.create({ doc: small, extensions: history() });
  const dispatch = change => { state = change.state; };
  dispatch(state.update({ changes: draft.changes, annotations: isolateHistory.of("full") }));
  assert.equal(state.doc.toString(), draft.text);
  assert.ok(undo({ state, dispatch }));
  assert.equal(state.doc.toString(), small);
  assert.equal(undo({ state, dispatch }), false);
});

test("a place takes its nodes along, and its failures", async () => {
  const text = small.replace("  cut: {links: ab}", "  cut: {links: ab}\n  site: {physical: [X, Y], any: 1}\n  far: {physical: Y}");
  const [draft, found] = await plan(text, ["physical", "Y"]);
  assert.deepEqual([found.nodes, found.places, found.links.length], [["B", "C"], ["Y"], 2]);
  assert.deepEqual(found.demands.sort(), ["ab", "all", "bc"]);
  assert.ok(found.failures.includes("far") && !found.failures.includes("site"));
  found.remove();
  assert.match(draft.text, /site: \{physical: \[X\], any: 1\}/);
  assert.match(draft.text, /any: \{links: '\*\*', any: 1\}/, "a statement about everything stays");
});

test("a cable leaves its links without a route", async () => {
  const [draft, found] = await plan(model("fibre"), ["physical", "newyork-chicago"]);
  assert.deepEqual(found.cables, ["newyork-chicago", "boston-chicago"]);
  assert.deepEqual([found.links, found.nodes, found.failures], [[], [], []]);
  found.remove();
  assert.match(draft.text, /b-c: \{ends: \[b, c\], capacity: 100\}/);
  await accepted(draft.text);
});

test("a copy goes without its blueprint, and a node of the blueprint from every copy", async () => {
  const [one, copy] = await plan(model("sites"), ["network", "nodes", "Seattle"]);
  assert.equal(copy.nodes.length, 10);
  copy.remove();
  assert.match(one.text, /blueprints:\n  Site:\n    params: \{leaf.count: 4, up.capacity: 100\}/);
  assert.doesNotMatch(one.text, /denver-seattle/);
  assert.equal((await accepted(one.text)).nodes.length, 16);
  const [all, leaves] = await plan(model("sites"), ["blueprints", "Site", "nodes", "leaf"]);
  assert.deepEqual([leaves.nodes.length, leaves.demands], [14, ["all"]]);
  leaves.remove();
  assert.doesNotMatch(all.text, /leaf|up/);
  assert.match(all.text, /Seattle: \{blueprint: Site, location: Sea1\}/);
});

test("deleting the last copy leaves its blueprint links for the next copy", async () => {
  const text = `units: {rate: Gb/s}
blueprints:
  Site:
    nodes: {a: {}, b: {}}
    links: {inside: {ends: [a, b], capacity: 1}}
network:
  nodes:
    site: {blueprint: Site}
    spare: {}
`;
  const [draft, found] = await plan(text, ["network", "nodes", "site"]);
  found.remove();
  assert.equal(draft.text, text.replace("    site: {blueprint: Site}\n", ""));
  const next = await accepted(draft.text.replace("    spare: {}", "    next: {blueprint: Site}"));
  assert.deepEqual(next.links.map(one => one.wire), [["next/inside", "next/a", "next/b"]]);
});

test("a name that only has the same letters stays", async () => {
  const text = `network:
  nodes: {A: {}, B: {}, C: {}}
  links: {A: {ends: [B, C], capacity: 1}}
domains: {A: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
demands: {A: {source: B, destination: C, rate: 1, exclude: {nodes: A}}}
failures: {f: {links: A}}
questions: {q: {type: placement, demands: A, failures: f}}
`;
  const [draft, found] = await plan(text, ["network", "nodes", "A"]);
  assert.deepEqual([found.links, found.demands, found.failures, found.domains], [[], [], [], []]);
  found.remove();
  assert.equal(draft.text, text.replace("A: {}, ", "").replace(", exclude: {nodes: A}", ""));
  await accepted(draft.text);
});

test("the last entry of a part of the recipe takes the step along", () => {
  const text = "recipe:\n  - geography: {file: map.json}\n  - add:\n      failures:\n        one: {nodes: A}  # one\nnetwork:\n  nodes: {A: {}, B: {}}\n";
  const draft = new Draft(text), view = { nodes: [], links: [], places: [], cables: [], holders: [] };
  removal(draft, view, [["network", "nodes", "A"]]).remove();
  assert.equal(draft.text, "recipe:\n  - geography: {file: map.json}\nnetwork:\n  nodes: {B: {}}\n");
});

test("the first field after the dash of a list goes without the dash", () => {
  const draft = new Draft("rules:\n  - nodes: A   # one\n    set: {attrs.a: 1}\n    match: {attrs.b: 1}\n");
  draft.takeOut([["rules", 0, "nodes"], ["rules", 0, "match"]]);
  assert.equal(draft.text, "rules:\n  - set: {attrs.a: 1}\n");
});

test("a direct deletion counts referring records once and leaves them in place", () => {
  const draft = new Draft(`vars: {hub: A}
blueprints:
  Site:
    nodes: {router: {}, peer: {}}
    links: {inside: {ends: [router, peer], capacity: 1}}
components: {Basic: {capex: 10}}
network:
  nodes:
    A: {blueprint: Site, hardware: {component: Basic, default_optic: Basic}}
    B: {blueprint: Site, hardware: {component: Basic}}
demands:
  one: {source: $hub, destination: $hub, rate: 1}
  two: {source: $hub, destination: B, rate: 1}
`);
  for (const path of [["blueprints", "Site"], ["components", "Basic"], ["vars", "hub"]]) {
    const plan = removal(draft, null, [path], { direct: true }), next = new Draft(draft.origin);
    assert.equal(plan.references, 2, path[0]);
    plan.remove(next);
    assert.equal(next.pair(path), null);
    assert.deepEqual(next.value(["network"]), draft.value(["network"]));
    assert.deepEqual(next.value(["demands"]), draft.value(["demands"]));
  }
});
