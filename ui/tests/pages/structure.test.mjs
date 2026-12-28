// Cables, routes and copies.
import assert from "node:assert/strict";
import test from "node:test";
import { changes } from "../../../netlab_ui/static/editing/changes.js";
import {
  addCopy, copyOf, described, keepers, obstacle, patterns, reached, separate, setInCopy, share,
} from "../../../netlab_ui/static/editing/copies.js";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { removal } from "../../../netlab_ui/static/editing/removal.js";
import { changeLabel } from "../../../netlab_ui/static/editing/text.js";
import { addCable, parts, setRoute } from "../../../netlab_ui/static/editing/routes.js";
import { accepted, cableRoutes, model } from "./netlab.mjs";

async function three() {
  const draft = new Draft("");
  for (const [name, lat, lon, nodes] of [["Boston", 42, -71, ["MIT", "BBN"]], ["New-York", 40, -74, ["NYU"]], ["Chicago", 41, -87, ["UIC"]]]) changes.place(draft, { name, lat, lon, nodes });
  changes.link(draft, { a: "MIT", b: "BBN", capacity: 50, unit: "Gb/s" });
  changes.link(draft, { a: "MIT", b: "UIC", capacity: 100 });
  changes.traffic(draft, { total: 12 });
  changes.failures(draft, ["place"]);
  return draft;
}

test("cables, a route over two of them, and back", async () => {
  const draft = await three(), before = draft.text;
  draft.text.includes("exists") || assert.fail("one place must not mean cables");
  addCable(draft, { a: "Boston", b: "New-York", length: 306 });
  addCable(draft, { a: "New-York", b: "Chicago", length: 1145, unit: "km" });
  let view = await accepted(draft.text);
  const [route] = await cableRoutes(draft.text, "Boston", "Chicago");
  assert.deepEqual(route, ["boston-new-york", "new-york-chicago"]);
  const link = view.links.find(one => one.id === "mit-uic");
  setRoute(draft, { path: link.path, cables: route });
  view = await accepted(draft.text);
  assert.deepEqual(parts(view, view.links.find(one => one.id === "mit-uic").over[0]), route);
  addCable(draft, { a: "Boston", b: "Chicago", length: 1300, unit: "km" });
  await accepted(draft.text);
  setRoute(draft, { path: link.path, cables: ["boston-chicago"] });
  assert.match(draft.text, /segments/, "the record of the route stays until a person deletes it");
  view = await accepted(draft.text);
  removal(draft, view, view.cables.map(cable => cable.path)).remove();
  await accepted(draft.text);
  assert.equal(draft.text.replace(", length: km", ""), before);
});

test("a selection that the file states stays as it is when a cable comes", async () => {
  const text = "physical:\n  X: {}\n  Y: {}\nfailures:\n  any: {physical: '*', any: 1}\n", draft = new Draft(text);
  const made = addCable(draft, { a: "X", b: "Y", length: 4, unit: "km" });
  assert.equal(draft.text.split("\n").filter(line => !line.includes(made)).join("\n"), text);
  await accepted(draft.text.replace("physical:", "units: {length: km}\nphysical:"));
});

test("the button of a shared record says what it changes", async () => {
  const view = await accepted(model("sites"));
  assert.equal(changeLabel(described(view, ["blueprints", "Site", "links", "out"])), "Change 12 links");
  assert.equal(changeLabel(described(view, ["blueprints", "Site", "nodes", "spine"])), "Change 6 nodes");
});

test("removing one cable of a route removes the route and keeps the link", async () => {
  const draft = new Draft(model("fibre")), view = await accepted(draft.text);
  removal(draft, view, [["physical", "newyork-chicago"]]).remove();
  const seen = await accepted(draft.text);
  assert.deepEqual(seen.cables.map(cable => cable.id), ["boston-newyork", "chicago-denver"]);
  assert.equal(seen.links.length, 4);
});

test("a place becomes a shared description and gets a copy", async () => {
  const draft = await three();
  changes.traffic(draft, { source: "MIT", destination: "UIC", total: 3 });
  draft.add(["failures"], "local", "{links: mit-bbn}");
  let view = await accepted(draft.text);
  const nodes = view.nodes.filter(node => node.place === "Boston");
  assert.equal(obstacle(view, "Boston", nodes), null);
  assert.deepEqual(patterns(draft), []);
  const made = share(draft, view, { place: "Boston", nodes, template: "Site" });
  view = await accepted(draft.text);
  assert.deepEqual(view.nodes.map(node => node.id), ["Boston/BBN", "Boston/MIT", "NYU", "UIC"]);
  assert.match(draft.text, /source: Boston\/MIT/);
  assert.match(draft.text, /links: Boston\/mit-bbn/);
  changes.place(draft, { name: "Miami", lat: 25, lon: -80, nodes: [] });
  addCopy(draft, { path: made.path, place: "Miami", taken: new Set(["Boston", "NYU", "UIC"]) });
  view = await accepted(draft.text);
  assert.equal(view.nodes.length, 6);
  assert.deepEqual(copyOf(view, draft, "Miami/MIT").all, ["Boston", "Miami"]);
});

test("copy moves source-ordered entries and leaves all other source bytes in place", async () => {
  const header = "units: {rate: Gb/s}\r\n" +
    "physical:\n  Boston: {attrs.lat: 42, attrs.lon: -71}\r\n  Chicago: {attrs.lat: 41, attrs.lon: -87}";
  const network = "\nnetwork:\r\n  nodes:\n";
  const edge = "    # edge first\r\n    edge: {attrs.x: 1.0, location: Boston}  # edge trailing\n";
  const core = "    core: # core trailing\r\n      location: Boston\n";
  const remote = "\n    # remote stays\r\n    remote: {location: Chicago}\n";
  const links = "  links:\r\n";
  const internal = "    # internal\n    inside: {ends: [edge, core], capacity: 100}  # its capacity\r\n";
  const outside = "    # outside stays\r\n    outside: {ends: [edge, remote], capacity: 100}\n";
  const tail = "# routing stays\r\ndomains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}";
  const draft = new Draft(header + network + edge + core + remote + links + internal + outside + tail);
  const view = await accepted(draft.file);
  share(draft, view, { place: "Boston", nodes: view.nodes.filter(node => node.place === "Boston"), template: "Site" });
  const blueprint = [
    "blueprints:", "  Site:", "    nodes:", "      # edge first", "      edge: {attrs.x: 1.0}  # edge trailing",
    "      core: {} # core trailing", "    links:", "      # internal", "      inside: {ends: [edge, core], capacity: 100}  # its capacity", "",
  ].join("\r\n");
  assert.equal(draft.file, header + "\n" + blueprint + network.slice(1) + remote + "    Boston: {blueprint: Site, location: Boston}\r\n" +
    links + outside.replace("[edge,", "[Boston/edge,") + tail);
  await accepted(draft.file);
});

test("a number changes in one copy, then in all the others", async () => {
  const draft = new Draft(model("sites"));
  let view = await accepted(draft.text);
  const capacity = () => Object.fromEntries(view.links.filter(link => link.id.endsWith("/out")).map(link => [link.id, link.capacity]));
  const path = ["blueprints", "Site", "links", "out"];
  setInCopy(draft, { copy: copyOf(view, draft, "Boston/edge[1]"), path, field: "capacity", value: 800, only: true });
  view = await accepted(draft.text);
  assert.deepEqual(capacity(), { "Boston/out": 800, "Denver/out": 400, "Seattle/out": 400 });
  setInCopy(draft, { copy: copyOf(view, draft, "Denver/edge[1]"), path, field: "capacity", value: 500, only: false });
  view = await accepted(draft.text);
  assert.deepEqual(capacity(), { "Boston/out": 800, "Denver/out": 500, "Seattle/out": 500 });
  assert.deepEqual(keepers(view, draft, copyOf(view, draft, "Denver"), path, "capacity"), ["Boston"]);
  setInCopy(draft, { copy: copyOf(view, draft, "Denver"), path: ["blueprints", "Site", "nodes", "spine"], field: "count", value: 3, only: true });
  view = await accepted(draft.text);
  assert.equal(view.nodes.filter(node => node.id.startsWith("Denver/spine")).length, 3);
  assert.equal(view.nodes.filter(node => node.id.startsWith("Boston/spine")).length, 2);
});

test("a separate copy can lose a node without touching the others", async () => {
  const draft = new Draft(model("sites")), view = await accepted(draft.text);
  const copy = separate(draft, copyOf(view, draft, "Seattle"));
  assert.equal(copy.template, "Site-Seattle");
  draft.add([...copy.inside, "nodes"], "monitor", "{}");
  changes.link(draft, { a: "monitor", b: "spine", capacity: 10, inside: copy.inside });
  const seen = await accepted(draft.text);
  assert.deepEqual(seen.nodes.filter(node => node.id.endsWith("monitor")).map(node => node.id), ["Seattle/monitor"]);
  assert.equal(seen.links.filter(link => link.id === "Seattle/monitor-spine").length, 2);
});

test("repeated nodes link each with each, or by number", async () => {
  const draft = new Draft("network:\n  nodes:\n    leaf: {count: 3}\n    spine: {count: 3}\n");
  changes.link(draft, { a: "leaf", b: "spine", capacity: 1, unit: "Gb/s" });
  changes.link(draft, { a: "leaf", b: "spine", capacity: 1, same: true });
  assert.equal((await accepted(draft.text)).links.length, 12);
});

test("removing a part of a copy takes the numbers stated for it", async () => {
  const draft = new Draft(model("sites"));
  let view = await accepted(draft.text);
  const copy = copyOf(view, draft, "Boston");
  setInCopy(draft, { copy, path: ["blueprints", "Site", "links", "out"], field: "capacity", value: 800, only: true });
  view = await accepted(draft.text);
  removal(draft, view, [["blueprints", "Site", "links", "out"]]).remove();
  assert.ok(!draft.text.includes("out.capacity"), draft.text);
  await accepted(draft.text);
});

test("a change in copies reaches the links and nodes that the model has there", async () => {
  const draft = new Draft(`units: {rate: Gb/s}
blueprints:
  Site:
    params: {up.capacity: 100}
    nodes: {core: {count: 3}, edge: {}}
    links: {up: {ends: [edge, core]}}
network:
  nodes:
    north: {blueprint: Site}
    south: {blueprint: Site}
    west: {blueprint: Site, params: {up.capacity: 400}}
    edge: {}
`), view = await accepted(draft.text);
  const copy = copyOf(view, draft, "south/edge"), links = ["blueprints", "Site", "links", "up"], counts = found => [found.all.length, found.only.length];
  const keeps = keepers(view, draft, copy, links, "capacity");
  assert.deepEqual(keeps, ["west"]);
  assert.deepEqual(counts(reached(view, { copy, path: links, keeps })), [6, 3]);
  assert.deepEqual(counts(reached(view, { copy, path: ["blueprints", "Site", "nodes", "core"], keeps: [] })), [9, 3]);
});
