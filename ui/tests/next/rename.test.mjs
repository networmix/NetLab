// A new name reaches every part of a model that means the same record, and nothing that only has the same letters.
import assert from "node:assert/strict";
import test from "node:test";
import { Draft } from "../../../netlab_ui/static/next/editing/draft.js";
import { renameRecord } from "../../../netlab_ui/static/next/editing/rename.js";
import { accepted } from "./netlab.mjs";

/** The model before and after are one network when every old name becomes the new one. */
async function renamed(text, path, name, was, now) {
  const before = await accepted(text), draft = new Draft(text);
  assert.deepEqual(renameRecord(draft, path, name), []);
  const after = await accepted(draft.text), swap = id => { const i = was.indexOf(id); return i < 0 ? id : now[i]; };
  const shape = (view, to) => ({ nodes: view.nodes.map(one => [to(one.id), to(`>${one.place}`), one.asn]).sort(), links: view.links.map(one => [...[to(one.a), to(one.b)].sort(), one.capacity, ...one.over]).sort(), places: view.places.map(one => to(`>${one.id}`)).sort(), cables: view.cables.map(one => one.ends.map(end => to(`>${end}`))).sort() });
  assert.deepEqual(shape(after, one => one), shape(before, swap), draft.text);
  return draft.text;
}

const plain = `units: {rate: Gb/s, length: km, time: ms}
physical:
  NYC: {attrs.lat: 40.7, attrs.lon: -74}  # the hub
  BOS: {attrs.lat: 42.3, attrs.lon: -71}
  nyc-bos: {ends: [NYC, BOS], length: 300}
network:
  nodes:
    NYC: {location: NYC, asn: 1}
    BOS: {location: BOS, asn: 1}
    NYC-2: {location: NYC, asn: 1}
  links:
    a: {ends: [NYC, BOS], capacity: {NYC: 10, BOS: 20}, via: nyc-bos}
    b: {ends: [NYC, NYC-2], capacity: 5}
rules:
  - {nodes: [NYC, NYC-2], set: {attrs.core: 1}}
  - {links: '**', match: {ends: [NYC, '**']}, set: {attrs.near: 1}}
  - {nodes: '**', match: {location: NYC}, set: {attrs.here: 1}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  NYC: {source: NYC, destination: BOS, rate: 1}
  back: {source: BOS, destination: [NYC, NYC-2], mode: combine, rate: 1, exclude: {nodes: NYC-2}}
failures:
  node: {nodes: NYC}
  place: {physical: NYC}
  one-way: {links: a, from: NYC}
questions:
  lost: {type: placement, demands: NYC, failures: node}
`;

test("a node gets another name in links, rules, demands and failures", async () => {
  const text = await renamed(plain, ["network", "nodes", "NYC"], "East-Hub", ["NYC"], ["East-Hub"]);
  assert.match(text, /East-Hub: \{location: NYC, asn: 1\}/);
  assert.match(text, /capacity: \{East-Hub: 10, BOS: 20\}/);
  assert.match(text, /nodes: \[East-Hub, NYC-2\]/);
  assert.match(text, /match: \{ends: \[East-Hub, '\*\*'\]\}/);
  assert.match(text, /match: \{location: NYC\}/);
  assert.match(text, /NYC: \{source: East-Hub, destination: BOS/);
  assert.match(text, /destination: \[East-Hub, NYC-2\]/);
  assert.match(text, /node: \{nodes: East-Hub\}\n  place: \{physical: NYC\}\n  one-way: \{links: a, from: East-Hub\}/);
  assert.match(text, /demands: NYC, failures: node/);
});

test("a place gets another name in nodes, cables, rules and failures", async () => {
  const text = await renamed(plain, ["physical", "NYC"], "York", [">NYC"], [">York"]);
  assert.match(text, /York: \{attrs.lat: 40.7, attrs.lon: -74\}  # the hub/);
  assert.match(text, /nyc-bos: \{ends: \[York, BOS\]/);
  assert.match(text, /NYC: \{location: York, asn: 1\}/);
  assert.match(text, /match: \{location: York\}/);
  assert.match(text, /node: \{nodes: NYC\}\n  place: \{physical: York\}/);
  assert.match(text, /a: \{ends: \[NYC, BOS\]/);
});

const copies = `units: {rate: Gb/s}
physical: {E: {}, W: {physical: {room: {}}}}
blueprints:
  Site:
    params: {leaf.count: 2}
    nodes:
      leaf: {}
      core: {count: 2}
      'core[1]': {attrs.first: 1}
    links:
      up: {ends: [leaf, 'core[1..2]'], capacity: 10}
network:
  nodes:
    east: {blueprint: Site, location: E, params: {leaf.count: 3}}
    west: {blueprint: Site, location: W/room}
    leaf: {location: E}
  links:
    long: {ends: ['east/core[1]', 'west/core[1]'], capacity: 100}
    stub: {ends: [leaf, 'east/leaf[2]'], capacity: 10}
failures:
  up: {links: 'east/up', any: 1}
  leaves: {nodes: '*/leaf', any: 1}
`;

test("a node of a shared description changes in every copy, and a node outside with the same name stays", async () => {
  const names = [1, 2, 3].map(n => `east/leaf[${n}]`).concat([1, 2].map(n => `west/leaf[${n}]`));
  const text = await renamed(copies, ["blueprints", "Site", "nodes", "leaf"], "tor", names, names.map(name => name.replace("leaf", "tor")));
  assert.match(text, /params: \{tor.count: 2\}/);
  assert.match(text, /params: \{tor.count: 3\}/);
  assert.match(text, /stub: \{ends: \[leaf, 'east\/tor\[2\]'\]/);
  assert.match(text, /nodes: '\*\/tor'/);
  const other = await renamed(copies, ["network", "nodes", "leaf"], "probe", ["leaf"], ["probe"]);
  assert.match(other, /stub: \{ends: \[probe, 'east\/leaf\[2\]'\]/);
  assert.match(other, /nodes: '\*\/leaf'/);
});

test("a family with a record for one member, a holder of nodes, and a place inside another", async () => {
  const cores = ["east", "west"].flatMap(site => [1, 2].map(n => `${site}/core[${n}]`));
  assert.match(await renamed(copies, ["blueprints", "Site", "nodes", "core"], "spine", cores, cores.map(name => name.replace("core", "spine"))), /'spine\[1\]': \{attrs.first: 1\}/);
  const east = ["core[1]", "core[2]", "leaf[1]", "leaf[2]", "leaf[3]"];
  assert.match(await renamed(copies, ["network", "nodes", "east"], "dc1", east.map(one => `east/${one}`), east.map(one => `dc1/${one}`)), /up: \{links: dc1\/up, any: 1\}/);
  assert.match(await renamed(copies, ["physical", "W", "physical", "room"], "hall", [">W/room"], [">W/hall"]), /location: W\/hall/);
  assert.match(await renamed(copies, ["physical", "W"], "West", [">W", ">W/room"], [">West", ">West/room"]), /location: West\/room/);
});

test("a pattern that names several records at once is reported, and nothing changes", () => {
  const text = `blueprints:\n  A: {nodes: {leaf: {}}}\n  B: {nodes: {leaf: {}}}\nnetwork:\n  nodes: {a: {blueprint: A}, b: {blueprint: B}}\nfailures:\n  one: {nodes: '*/leaf', any: 1}\n`;
  const draft = new Draft(text);
  assert.deepEqual(renameRecord(draft, ["blueprints", "A", "nodes", "leaf"], "tor"), [7]);
  assert.equal(draft.text, text);
});

test("the parts that a step of the recipe adds", () => {
  const draft = new Draft("recipe:\n  - add:\n      network:\n        nodes: {A: {}, B: {}}\n        links: {ab: {ends: [A, B], capacity: 1}}\n  - add:\n      demands: {d: {source: A, destination: B, rate: 1}}\n");
  renameRecord(draft, ["network", "nodes", "A"], "C");
  assert.match(draft.text, /nodes: \{C: \{\}, B: \{\}\}\n.*ends: \[C, B\][^]*source: C/);
});

const work = `units: {rate: Gb/s, time: s}
components:
  placement: {capex: 1, attrs: {kind: placement}}
network:
  nodes: {A: {attrs.role: lost, hardware: {component: placement}}, B: {}}
  links: {ab: {ends: [A, B], capacity: 1}}
domains:
  net:
    nodes: '**'
    forwarding: {routing: shortest_paths, admission: none}
    meshes: {gold: {demands: gold, count: 1, routing: shortest_paths, admission: none}}
demands:
  gold: {source: A, destination: B, rate: 1}
failures:
  lost: {links: '**', any: 1}
maintenance:
  work: {select: {nodes: B}, duration: 60, phases: [{drain: soft}], gate: [placement]}
questions:
  placement: {type: placement, demands: gold, failures: $what}
  later: {type: loss_over_time, demands: gold, horizon: 60, maintenance: {work: {any: 1}}}
vars: {what: lost}
study: {placement: placement, failure_study: lost}
`;

test("an entry of a section gets another name where the file means it, and nowhere else", () => {
  const change = (path, name) => { const draft = new Draft(work); renameRecord(draft, path, name); return draft.text; };
  const lines = text => text.split("\n").filter(line => !work.split("\n").includes(line)).map(line => line.trim());
  assert.deepEqual(lines(change(["questions", "placement"], "loss")), [
    "work: {select: {nodes: B}, duration: 60, phases: [{drain: soft}], gate: [loss]}",
    "loss: {type: placement, demands: gold, failures: $what}", "study: {placement: loss, failure_study: lost}"]);
  assert.deepEqual(lines(change(["demands", "gold"], "first")), [
    "meshes: {gold: {demands: first, count: 1, routing: shortest_paths, admission: none}}",
    "first: {source: A, destination: B, rate: 1}", "placement: {type: placement, demands: first, failures: $what}",
    "later: {type: loss_over_time, demands: first, horizon: 60, maintenance: {work: {any: 1}}}"]);
  assert.deepEqual(lines(change(["failures", "lost"], "cut")), [
    "cut: {links: '**', any: 1}", "vars: {what: cut}", "study: {placement: placement, failure_study: cut}"]);
  assert.deepEqual(lines(change(["maintenance", "work"], "night")), [
    "night: {select: {nodes: B}, duration: 60, phases: [{drain: soft}], gate: [placement]}",
    "later: {type: loss_over_time, demands: gold, horizon: 60, maintenance: {night: {any: 1}}}"]);
  assert.deepEqual(lines(change(["components", "placement"], "Router")), [
    "Router: {capex: 1, attrs: {kind: placement}}",
    "nodes: {A: {attrs.role: lost, hardware: {component: Router}}, B: {}}"]);
});

test("a variable that means something else too keeps its value", async () => {
  const text = `vars: {target: A}
network:
  nodes: {A: {}, B: {attrs.label: $target}}
  links: {ab: {ends: [$target, B], capacity: 100}}
`;
  const draft = new Draft(text);
  assert.deepEqual(renameRecord(draft, ["network", "nodes", "A"], "New"), []);
  assert.equal(draft.text, text.replace("nodes: {A:", "nodes: {New:").replace("[$target, B]", "[New, B]"));
  await accepted(draft.text);
});

test("a variable with several values changes only if all that read it mean the record", () => {
  const text = "vars: {target: A}\nnetwork:\n  nodes: {A: {}, B: {}, C: {}}\n  links:\n    l: {ends: [$target, C], capacity: 1}\nstudy: {vars: {target: [A, B]}}\n";
  const draft = new Draft(text);
  assert.deepEqual(renameRecord(draft, ["network", "nodes", "A"], "New"), []);
  assert.equal(draft.text, text.replaceAll("A", "New"));
  const labelled = new Draft(text.replace("B: {}", "B: {attrs.label: $target}"));
  assert.deepEqual(renameRecord(labelled, ["network", "nodes", "A"], "New"), [5]);
  assert.equal(labelled.changes, null);
});
