// What the map reads: the view of a network, the state of a case on top of it, and the colors.
import assert from "node:assert/strict";
import test from "node:test";
import { indexModel, level } from "../../../netlab_ui/static/editing/levels.js";
import { chosenOverlays, coloring, colorsOf, emptySystem, keepLooks, loadStep, resultOverlays, systems } from "../../../netlab_ui/static/map/layers.js";
import { aside, length, pointAt, trimmed } from "../../../netlab_ui/static/map/lines.js";
import { drawnOf, objectOf } from "../../../netlab_ui/static/map/objects.js";
import { networkOf, recordNetworkOf, wireKey } from "../../../netlab_ui/static/map/network.js";
import { readState } from "../../../netlab_ui/static/map/state.js";
import { drawing } from "./netlab.mjs";

const text = `
units: {rate: Gb/s, length: km, time: ms}
physical:
  Rome: {attrs: {lat: 41.9, lon: 12.5}}
  Oslo: {attrs: {lat: 59.9, lon: 10.8}}
  duct: {ends: [Rome, Oslo], length: 2000}
network:
  nodes:
    r: {location: Rome, count: 2, asn: 65001}
    o: {location: Oslo, asn: 65002, attrs: {role: core}}
    far: {asn: 65001, attrs: {lat: 1, lon: 2}}
  links:
    up: {ends: [r, o], capacity: 100, delay: 5, via: duct}
    uneven: {ends: [o, far], capacity: {o: 7, far: 11}}
`;
const network = networkOf(await drawing(text));
const now = level(indexModel(network), []), called = name => now.items.find(item => item.name === name);

test("the network of a record does not say which links a cable carries in part", async () => {
  const view = structuredClone(await drawing(text));
  assert.deepEqual(networkOf(view).cables.map(one => one.partly), [[]]);
  for (const item of view.physical) delete item.partly;
  assert.deepEqual(networkOf(view).cables.map(one => [one.id, one.partly]), [["duct", null]]);
});

test("a view gives the network with the records of the file", () => {
  assert.deepEqual(network.places.map(one => [one.id, one.lat, one.path]), [["Oslo", 59.9, ["physical", "Oslo"]], ["Rome", 41.9, ["physical", "Rome"]]]);
  assert.deepEqual(network.cables.map(one => [one.id, one.ends, one.length]), [["duct", ["Rome", "Oslo"], 2000]]);
  assert.deepEqual(network.nodes.map(one => [one.id, one.place, one.lat, one.asn, one.role]), [["far", null, 1, 65001, null], ["o", "Oslo", null, 65002, "core"], ["r[1]", "Rome", null, 65001, null], ["r[2]", "Rome", null, 65001, null]]);
  assert.deepEqual(network.nodes.at(-1).path, ["network", "nodes", "r"]);
  const [uneven, up] = ["uneven", "up"].map(name => network.links.find(link => link.id === name));
  assert.deepEqual([up.wire, up.capacity, up.delay, up.over], [["up", "o", "r[1]"], 100, 5, ["duct"]]);
  assert.deepEqual([uneven.capacity, uneven.delay], [[11, 7], null]);
  assert.deepEqual(network.units, { rate: "Gb/s", time: "ms", length: "km" });
});

test("an object is found again in the drawing by its address", () => {
  for (const drawn of [...now.items, ...now.bundles, ...now.cables]) assert.equal(drawnOf(now, objectOf(drawn)), drawn);
  assert.equal(drawnOf(now, { kind: "node", address: "r[2]" }), called("Rome"));
  assert.equal(drawnOf(now, { kind: "node", address: "none" }), undefined);
  assert.equal(drawnOf(now, null), undefined);
});

test("a map of results hides the cables until a person shows them, and the address keeps that", () => {
  assert.deepEqual(resultOverlays(), { hidden: ["cables"], stacked: false });
  for (const address of [{ show: "cables", stacked: "1" }, { show: "cables", stacked: null }, { show: null, stacked: null }]) assert.deepEqual(chosenOverlays(resultOverlays(address)), address);
});

test("a drained element is marked like a failed one, and named for what it is", () => {
  const nodes = [{ id: "a" }, { id: "b" }], links = [{ key: "l", id: "l", a: "a", b: "b" }], ends = { a: { name: "a", nodes: [nodes[0]] }, b: { name: "b", nodes: [nodes[1]] } };
  const state = down => readState({ down: { nodes: [], wires: [], physical: [], ...down } }, { ...network, links });
  const item = (down, over = nodes) => { const { failed, some } = state(down).item({ name: "p", nodes: over }); return [failed, some]; };
  const drained = { drained: { nodes: ["a"], wires: [] } };
  assert.deepEqual([item(drained), item(drained, [nodes[0]]), item({ nodes: ["b"], ...drained }), item({ nodes: ["a"] })],
    [[false, "1 of 2 drained"], [true, null], [true, null], [false, "1 of 2 failed"]]);
  assert.deepEqual([state(drained).shows.downName, state({ nodes: ["b"], ...drained }).shows.downName, state({ nodes: ["b"] }).shows.downName], ["Drained", "Failed or drained", "Failed"]);
  // The link of a drained node is out of service with it.
  assert.deepEqual([state(drained).bundle({ ...ends, links }).failed, state({}).bundle({ ...ends, links }).failed], [true, false]);
});

test("a state tells which cables were cut", () => {
  const [duct] = now.cables, cut = down => readState({ down: { nodes: [], wires: [], physical: [], ...down } }, network).cut(duct);
  assert.deepEqual([cut({}), cut({ physical: ["duct"] }), cut({ either: [["duct"], ["r[1]"]] }), readState(null, network).cut(duct)], [false, true, true, false]);
});

test("a cable that failed stands apart from the others between the same places", () => {
  const [duct] = now.cables, group = { ...duct, cables: ["duct", "spare", "third"].map(id => ({ id })) };
  const parts = (down, groups = [group]) => {
    const look = readState({ down: { nodes: [], wires: [], physical: [], ...down } }, network);
    return look.parted(groups).map(one => [one.cables.map(({ id }) => id).join(" "), look.cable(one).failed, look.cable(one).either]);
  };
  assert.deepEqual(parts({}), [["duct spare third", false, false]]);
  assert.deepEqual(parts({ physical: ["duct"] }), [["spare third", false, false], ["duct", true, false]]);
  assert.deepEqual(parts({ physical: ["duct"], either: [["spare"], ["r[1]"]] }), [["third", false, false], ["spare", false, true], ["duct", true, false]]);
  assert.deepEqual(parts({ physical: ["duct", "spare", "third"] }), [["duct spare third", true, false]]);
  const keys = readState({ down: { physical: ["duct"] } }, network).parted([group]).map(one => one.key);
  assert.equal(new Set([group.key, ...keys]).size, 3);
});

test("a state tells what failed, and the fuller direction of a link decides", () => {
  const { item, bundle, cable, loads } = readState({
    down: { nodes: ["r[1]"], wires: [["up", "o", "r[1]"]], physical: ["duct"] },
    loads: [
      { wire: ["up", "o", "r[2]"], directions: [[20, 100], [90, 100]], utilization: [{ share: 0.2 }, { share: 0.9000000000000001 }] },
      { wire: ["uneven", "far", "o"], directions: [[0, 0], null], utilization: [{ share: null }, { share: null }] },
    ],
    nodes: [
      { node: "r[1]", offered: 0, delivered: 0, loss_share: null },
      { node: "r[2]", offered: 30, delivered: 10, loss_share: 2 / 3 },
      { node: "o", offered: 2 ** 53, delivered: 2 ** 53, loss_share: 2 ** -54 },
    ],
  }, network);
  const rome = item(called("Rome")), links = now.bundles.find(one => one.links.length === 2);
  assert.deepEqual([rome.failed, rome.some], [false, "1 of 2 failed"]);
  assert.ok(Math.abs(rome.missing - 2 / 3) < 1e-9);
  assert.equal(item(called("Oslo")).missing, 2 ** -54);
  assert.deepEqual([bundle(links).failed, bundle(links).some], [false, "1 of 2 failed"]);
  assert.match(bundle(links).said, /r\[2\] → o: 90 of 100 Gb\/s/);
  assert.equal(cable(now.cables[0]).failed, true);
  const one = readState({ down: { physical: [], either: [["duct"], ["other"]] } }, network), either = one.cable(now.cables[0]);
  assert.deepEqual([either.failed, either.either, one.shows.down, one.shows.either], [false, true, false, true]);
  assert.match(either.said, /duct: One of these failed/);
  assert.equal(loads.get(wireKey(["up", "o", "r[2]"])).share, 0.9000000000000001);
  assert.equal(loads.get(wireKey(["uneven", "far", "o"])).share, undefined);  // A direction without capacity has no share.
});

test("a load that is not known is not drawn as an empty link", () => {
  const state = { loads: [{ wire: ["up", "o", "r[1]"], directions: [[0, 100], [0, 100]], utilization: [{ share: 0 }, { share: 0 }] }] }, look = readState(state, network);
  const paint = coloring(network, state).paint(network, undefined, look.loads);
  assert.deepEqual(now.bundles.map(one => paint.bundle(one).look).sort(), ["load-1", "unknown"]);
  assert.deepEqual([0, 0.24, 0.25, 0.75, 0.99, 1, 1.3].map(loadStep), [1, 1, 2, 4, 4, 5, 5]);
});

test("colors are offered for what the model has, and the state comes first", () => {
  const path = { path: { steps: [], ends: [] } }, ids = state => colorsOf(network, state).map(one => one.id);
  assert.deepEqual(ids(null), ["as", "capacity"]);
  assert.deepEqual(ids(path), ["path", "as", "capacity"]);
  assert.deepEqual([coloring(network, null).id, coloring(network, path).id, coloring(network, path, "as").id, coloring(network, null, null)], ["as", "path", "as", null]);
  assert.equal(coloring(network, null, "path").id, "as");  // The path is gone with its state.
  const { nodes, ...rest } = network, single = { ...rest, nodes: nodes.map(node => ({ ...node, asn: 1 })) };
  assert.equal(coloring(single, null), null);
  // One AS says nothing about a network, until BGP routes it.
  const routed = routing => ({ ...single, domains: [{ name: "net", routing }] });
  assert.deepEqual([coloring(routed("open_r"), null), coloring(routed("bgp"), null)?.id, coloring(routed("bgp"), null, null), coloring(routed("bgp"), path).id], [null, "as", null, "path"]);
  assert.equal(coloring({ ...routed("bgp"), nodes: nodes.map(node => ({ ...node, asn: null })) }, null), null, "without a number there is nothing to color");
  const many = { ...rest, nodes: Array.from({ length: 21 }, (_, i) => ({ id: `n${i}`, asn: [...Array(6)].map((_, k) => k * (k + 1) / 2).findLastIndex(from => i >= from) })) };
  assert.deepEqual(systems(many).map(one => one.look), ["as-rest", "as-5", "as-4", "as-3", "as-2", "as-1"]);
});

test("an AS keeps its color while a person moves nodes between systems", () => {
  const of = (...sizes) => ({ ...network, nodes: sizes.flatMap(([asn, n]) => Array.from({ length: n }, (_, i) => ({ id: `${asn}-${i}`, asn }))) }), looks = one => systems(one).map(({ asn, look }) => [asn, look]);
  const before = of([1, 3], [2, 2], [3, 2]), after = of([1, 2], [2, 2], [3, 3]);
  keepLooks(before);
  assert.deepEqual(looks(before), [[1, "as-1"], [2, "as-2"], [3, "as-3"]]);
  keepLooks(after, before);
  assert.deepEqual(looks(after), looks(before));
  assert.deepEqual(emptySystem(after, 9), { id: 9, label: "AS 9", look: "as-4", count: 0, shape: "dot" }, "a new AS shows the color that it will have");
  const more = of([1, 2], [3, 3], [9, 1]);
  keepLooks(more, after);
  assert.deepEqual(looks(more), [[1, "as-1"], [3, "as-3"], [9, "as-2"]], "the color of an AS without nodes is free again");
});

test("a line is moved aside, cut at its ends and measured over its parts", () => {
  const line = [[[0, 0], [10, 0]], [[100, 0], [120, 0]]];
  assert.equal(length(line), 30);
  assert.deepEqual(aside(line, 3)[0], [[0, 3], [10, 3]]);
  assert.deepEqual(trimmed(line, 5, 5), [[[5, 0], [10, 0]], [[100, 0], [115, 0]]]);
  assert.deepEqual(trimmed(line, 12, 5), [[[102, 0], [115, 0]]]);
  assert.equal(trimmed(line, 20, 15), null);
  assert.deepEqual([pointAt(line, 15).x, pointAt(line, 30).x], [105, 120]);
});

test("a cable bridges each unplaced stretch between its known places", async () => {
  const view = networkOf(await drawing(`
physical:
  A: {attrs: {lat: 42, lon: -90}}
  B: {}
  C: {}
  D: {attrs: {lat: 43, lon: -100}}
  E: {}
  F: {attrs: {lat: 44, lon: -110}}
  G: {attrs: {lat: 45, lon: -120}}
  ab: {ends: [A, B]}
  bc: {ends: [C, B]}
  cd: {ends: [D, C]}
  de: {ends: [D, E]}
  ef: {ends: [F, E]}
  fg: {ends: [F, G]}
  ad: {segments: [ab, bc, cd]}
  ag: {segments: [ad, de, ef, fg]}
network:
  nodes: {r: {location: A}, s: {location: G}}
  links: {rs: {ends: [r, s], capacity: 100, via: ag}}
`));
  const placedCables = network => level(indexModel(network), []).cables.filter(group => group.a.spot && group.b.spot);
  const groups = placedCables(view);
  const { cable } = readState(null, view);
  assert.deepEqual(groups.map(group => [group.a.name, group.b.name, group.cables.map(cable => cable.id)]), [
    ["A", "D", ["ad", "ag"]], ["D", "F", ["ag"]], ["F", "G", ["fg"]],
  ]);
  assert.match(cable(groups[0]).said, /No place: B, C/);
  assert.match(cable(groups[1]).said, /No place: E/);
  assert.equal(cable(groups[2]).gap, false);
  const partial = { ...view, cables: view.cables.filter(cable => cable.id !== "cd") };
  assert.ok(!placedCables(partial).some(group => group.a.name === "A"));
});

test("the map of a record names the cities and leaves the points on a road without a name", () => {
  const { places } = recordNetworkOf({ names: ["metro", "junction"], nodes: [], wires: [], cables: [], units: {}, map_group_chord: 0, node_names: [], place_names: [], places: [[0, [40, -74], [40, -74], "Two--Rivers, NY"], [1, [41, -75], [41, -75], null]] });
  const { items } = level(indexModel({ places, nodes: [], links: [], cables: [], holders: [], mapGroupChord: 0 }), []);
  assert.deepEqual(items.map(item => [item.name, item.way]).sort(), [["Two–Rivers, NY", false], ["junction", true]]);
});
