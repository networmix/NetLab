// The steps of a recipe as the page adds and shows them. NetLab-TopoGen runs them, so that the list keeps to its parameters.
import assert from "node:assert/strict";
import test from "node:test";
import { addStep } from "../../../netlab_ui/static/editing/additions.js";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { designs, fieldsFor, sitesOf, stepOf, steps, stepsOf } from "../../../netlab_ui/static/editing/steps.js";
import { emptyAnswer, modelView } from "../../../netlab_ui/static/editing/view.js";
import { censusStep, generated } from "./netlab.mjs";
import "./document.mjs";
const { control } = await import("../../../netlab_ui/static/pages/model/values.js"), { text } = await import("../../../netlab_ui/static/pages/model/text.js");

test("All changes every authored and detected pair between sites", () => {
  const optic = { types: ["pairs"], label: "Optics between sites" };
  const names = { rows: ["core->core", "dc->core"], choices: ["A", "B"] };
  let saved;
  const pick = (table, option) => {
    assert.equal(table.children[1].attributes.class, "all");
    const box = table.children[1].children[1].children[0];
    box.value = option;
    box.listeners.change();
  };
  const set = next => { saved = next; };
  pick(control(optic, { "core->core": "A", "core->leaf": "A" }, set, names), "1");
  assert.deepEqual(saved, { "core->core": "B", "dc->core": "B", "core->leaf": "B" });
  pick(control(optic, saved, set, names), "");
  assert.equal(saved, undefined);
});

test("the optics inside a PoP name the variant on the page only where it differs from the others", () => {
  const optic = { types: ["inside"], label: "Optics inside a PoP" }, installed = { "leaf->leaf": ["C"], "leaf->spine": ["A", "B"], "spine->leaf": ["A"] };
  const said = names => { const table = control(optic, undefined, () => {}, { rows: Object.keys(installed), choices: [], installed, variant: "11, clos", ...names }); return table.children.slice(1).map(row => row.children[0].textContent); };
  assert.deepEqual(said({ current: { "leaf->spine": ["A"], "spine->leaf": ["A"] } }), ["leaf → leafOther variants", "leaf → spineIn 11, clos: A", "spine → leaf"]);
  assert.deepEqual(said({ current: {} }), ["leaf → leaf", "leaf → spine", "spine → leaf"], "a variant without any is said once, below the table");
  const none = names => control(optic, undefined, () => {}, { rows: [], choices: [], installed: {}, current: null, ...names }).textContent;
  assert.deepEqual([none({ variant: null, waits: false }), none({ variant: null, waits: true }), none({ variant: "11, clos", waits: false })], ["None in this run", "", ""]);
});

const map = `units: {rate: Gb/s, length: km}
components: {Router: {capex: 1, power: 1, attrs: {capacity: 102400, ports: 128}}, Optic: {capex: 1, power: 1, attrs: {capacity: 800, ports: 1}}}
physical:
  A: {attrs: {kind: metro, lat: 40, lon: -100}}
  B: {attrs: {kind: metro, lat: 41, lon: -95}}
  C: {attrs: {kind: metro, lat: 38, lon: -97}}
  ab: {ends: [A, B], length: 430, attrs.kind: segment}
  corridor-ab: {segments: [ab], attrs.kind: corridor}
  bc: {ends: [B, C], length: 370, attrs.kind: segment}
  corridor-bc: {segments: [bc], attrs.kind: corridor}
  ca: {ends: [C, A], length: 340, attrs.kind: segment}
  corridor-ca: {segments: [ca], attrs.kind: corridor}
`;
const made = async text => { const view = await generated(text); assert.equal(view.refused, undefined, `${view.refused}\n${text}`); return view; };
const add = (draft, view, name) => addStep(draft, view, { spec: steps.find(one => one.name === name), steps, sites: sitesOf(view) });

/** A recipe as a person makes it: each step from the outline, with what it cannot know filled in. */
async function study() {
  const draft = new Draft(map);
  let view = modelView(emptyAnswer(), draft);
  add(draft, view, "sites");
  draft.put(["recipe", 0, "sites", "dc_at"], ["A", "B", "C"]);
  assert.equal(draft.section("domains").net.forwarding.admission, "none");
  for (const name of ["site_links", "traffic", "sizing", "wiring"]) { view = await made(draft.text); add(draft, view, name); }
  return { draft, view: await made(draft.text) };
}

test("the steps from the outline make a network one after another", async () => {
  const { draft, view } = await study();
  assert.deepEqual(stepsOf(draft.value(["recipe"])).map(([one]) => stepOf(one).label), ["Sites", "Site links", "Traffic matrix", "Capacity from traffic", "Design inside sites"]);
  assert.match(draft.text, /^recipe:\n  - sites:/m, "each step begins a line");
  assert.deepEqual(draft.value(["recipe", 2, "traffic", "dc_power"]), { "A/dc": 1e8, "B/dc": 1e8, "C/dc": 1e8 });
  assert.deepEqual(sitesOf(view), { metros: ["A", "B", "C"], dcs: ["A/dc/dc/dc", "B/dc/dc/dc", "C/dc/dc/dc"], roles: ["core"], pairs: sitesOf(view).pairs, inside: [] });
  assert.deepEqual(new Set(sitesOf(view).pairs), new Set(["core->core", "core->dc", "dc->core"]));
});

// A value for every parameter that a step has in the list.
const values = {
  traffic: { rounding: 10, rounding_policy: "ceil", matrix: "own", priority_ratios: { 0: 0.5, 1: 0.5 }, samples: 1, pair_sets: false, target_crs: "EPSG:5070", coordinate_precision: 1,
    random_hose: { tilt_exponent: 0, beta: 1, min_distance: 10, carve_top_k: 2, exclude_same_metro: false }, gravity: { alpha: 1, beta: 1, min_distance: 10, max_partners_per_dc: 2, jitter_stddev: 0, exclude_same_metro: false } },
  sizing: { matrix: "own", headroom: 1.2, quantum: 800, split_over_pops: "even", dc_to_pop_factor: 1, intra_metro_factor: 1, keep_base: false }, wiring: { at: ["A", "B"], wire_capacity: 800, pop: designs[1] },
  equipment: { platforms: { core: "Router", leaf: "Router", spine: "Router" }, unused_names: "allow" }, ports: { port_size: 800, ports_per_card: { Router: 32 }, unused_names: "allow" }, augment: { links: [{ match: { "attrs.kind": "inter_metro_corridor" }, factor: 2 }] },
};

for (const model of ["random_hose", "gravity"]) {
  test(`NetLab-TopoGen takes every field of the list with ${model} traffic`, async () => {
    const { draft } = await study();
    let view = await made(draft.text);
    for (const name of ["augment", "equipment", "ports"]) add(draft, view, name);
    const recipe = draft.value(["recipe"]);
    draft.put(["recipe", 2, "traffic", "model"], model);
    recipe.forEach((one, at) => {
      const spec = stepOf(one), has = { ...one[spec.name], ...spec.name === "traffic" ? { model } : {} };
      for (const { name, types, inner } of fieldsFor(spec, has)) {
        const next = values[spec.name]?.[name] ?? has[name];
        if (["file", "pairs", "inside"].includes(types[0])) continue;
        assert.notEqual(next, undefined, `${spec.name}.${name}`);
        if (inner) assert.deepEqual(inner.map(each => each.name).sort(), Object.keys(next).sort());
        draft.put(["recipe", at, spec.name, name], next);
      }
    });
    view = await made(draft.text);
    assert.deepEqual(new Set(sitesOf(view).roles), new Set(["core", "leaf", "spine"]));
    const ends = Object.fromEntries(sitesOf(view).pairs.map(one => [one, "Optic"])), inside = Object.fromEntries(sitesOf(view).inside.filter(one => !one.includes("dc")).map(one => [one, "Optic"])), at = recipe.findIndex(one => one.equipment !== undefined);
    draft.put(["recipe", at, "equipment", "optics"], ends);
    draft.put(["recipe", at, "equipment", "fabric_optics"], inside);
    await made(draft.text);
  });
}

test("the fields of a traffic matrix follow its model", () => {
  const spec = steps.find(one => one.name === "traffic"), names = value => fieldsFor(spec, value).map(one => one.name);
  assert.deepEqual(names({ file: "saved.yaml" }), ["file"]);
  assert.ok(!names({ model: "uniform" }).some(one => ["gravity", "random_hose", "rounding"].includes(one)));
  assert.ok(names({ model: "$which" }).includes("gravity"));
});

test("the Census step has the parameters that NetLab-TopoGen describes", async () => {
  const known = await censusStep(), spec = steps.find(one => one.name === "geography_from_census");
  assert.deepEqual(spec.fields.map(one => one.name).sort(), [...known.options].sort());
  assert.deepEqual(spec.fields.filter(one => one.types.includes("file")).map(one => one.name).sort(), [...known.files].sort());
  const types = { integer: "integer", number: "number", string: "text", array: "texts", object: "record" };
  const same = (fields, schema) => {
    assert.deepEqual(Object.fromEntries(fields.map(one => [one.name, one.types[0]])), Object.fromEntries(Object.entries(schema.properties).map(([name, one]) => [name, types[one.type]])));
    for (const one of fields) if (one.inner) same(one.inner, schema.properties[one.name]);
  };
  same(spec.fields.find(one => one.name === "settings").inner, known.settings);
});

test("a list of cities has one name on a line, and takes the list of a refusal as it is", () => {
  const cities = steps.find(one => one.name === "geography_from_census").fields.find(one => one.name === "settings").inner.find(one => one.name === "clustering").inner;
  for (const name of ["override_metro_clusters", "exclude_metro_clusters"]) {
    const spec = cities.find(one => one.name === name);
    const shown = value => control(spec, value, () => {}).textContent;
    const typed = said => { let saved; const node = control(spec, undefined, next => { saved = next; }); node.after = line => { saved = line.children[0].textContent; }; node.value = said; node.listeners.change(); return saved; };
    assert.deepEqual(typed("McAllen, TX\n Laredo \n"), ["McAllen, TX", "Laredo"]);
    assert.deepEqual(typed("[Mm]cAllen, TX"), ["[Mm]cAllen, TX"], "a pattern can begin with a bracket");
    // As NetLab-TopoGen writes the cities that no connected road reaches.
    const refused = "'^McAllen, TX$', '^St\\. Louis, MO--IL$'", patterns = ["^McAllen, TX$", "^St\\. Louis, MO--IL$"];
    for (const said of [refused, `[${refused}]`]) assert.deepEqual(typed(`${said}\nAkron`), [...patterns, "Akron"]);
    const [one, other] = refused.split(", '");
    for (const said of [`[\n  ${one},\n  '${other}\n]`, `[${one},\n'${other},]`]) assert.deepEqual(typed(`Akron\n${said}\nToledo`), ["Akron", ...patterns, "Toledo"], said);
    for (const said of ["'McAllen, TX", "[McAllen, TX]", "[Akron]", `[${refused}], or`, `clustering.${name}: [${refused}]`, "[", "Akron\n]", `[\n${one},`, "[\nAkron\n]", `[\n${one}\n], or`, "[McAllen,\nTX]", "- Akron", `${name}: [\n${one}\n]`])
      assert.equal(typed(said), text.record.needNames, said);
    assert.deepEqual(typed("[A-Z]\n^[^A-Za-z]\n'[AB]'"), ["[A-Z]", "^[^A-Za-z]", "[AB]"]);
    assert.deepEqual([typed("$skip"), typed("$skip\nAkron")], ["$skip", ["$skip", "Akron"]], "a variable alone is the whole list");
    for (const names of [patterns, ["'s Town", "[AB]"], ["$skip"], ["[", "]", "- a", "a\\"]]) assert.deepEqual(typed(shown(names)), names, "what the field shows is what the model has");
    assert.equal(shown(patterns), patterns.join("\n"));
  }
});

test("a road class has no comma", () => {
  const spec = steps.find(one => one.name === "geography_from_census").fields.find(one => one.name === "settings").inner.find(one => one.name === "highway_processing").inner.find(one => one.name === "highway_classes");
  for (const [said, expected] of [["S1100\nS1200, S1400", text.record.needCodes], ["S1100\nS1200", ["S1100", "S1200"]], ["['S1100', 'S1200']", ["S1100", "S1200"]]]) {
    let saved;
    const node = control(spec, ["S1100"], next => { saved = next; });
    node.after = line => { saved = line.children[0].textContent; };
    node.value = said;
    node.listeners.change();
    assert.deepEqual(saved, expected);
  }
});

test("the Census step takes the archives of the folder by their names", () => {
  const draft = new Draft(""), names = ["cb_2024_us_state_500k.zip", "map.yaml", "tl_2020_us_uac20.zip", "tl_2024_us_primaryroads.zip"];
  addStep(draft, modelView(emptyAnswer(), draft), { spec: steps.find(one => one.name === "geography_from_census"), steps, files: names.map(name => ({ name })) });
  assert.deepEqual(draft.value(["recipe", 0, "geography_from_census"]), { uac_polygons: names[2], tiger_roads: names[3], conus_boundary: names[0] });
});

test("equipment for several designs may name roles that one of them does not have", () => {
  const draft = new Draft("recipe:\n  - wiring: {pop: $design}\n");
  addStep(draft, modelView(emptyAnswer(), draft), { spec: steps.find(one => one.name === "equipment"), steps });
  const added = draft.value(["recipe", 1, "equipment"]), known = steps.find(one => one.name === "equipment").fields.map(one => one.name);
  assert.deepEqual(added, { unused_names: "allow" });
  assert.ok(Object.keys(added).every(name => known.includes(name)));
});

test("a wiring design reports each fabric optic and the exact part to copy", async () => {
  const draft = new Draft(`units: {rate: Gb/s}
components:
  Wide: {attrs: {capacity: 1600, ports: 1}, capex: 7, power: 3, power_max: 4}
network:
  nodes: {A: {attrs.role: pop}, B: {attrs.role: pop}}
  links: {ab: {ends: [A, B], capacity: 3200, attrs.kind: inter_metro_corridor}}
recipe:
  - wiring: {pop: clos_l16_s4}
  - equipment: {}
`);
  const { fabric } = await made(draft.text);
  assert.deepEqual(fabric.pairs, { "leaf->spine": ["800G-DR4"], "spine->leaf": ["1600G-2xDR4"] });
  draft.add(["components"], "1600G-2xDR4", fabric.components["1600G-2xDR4"].definition);
  assert.deepEqual(draft.value(["components", "1600G-2xDR4"]), { capex: 5500, power: 25, power_max: 28, attrs: { capacity: 1600 } });
  draft.put(["components", "1600G-2xDR4", "capex"], 5600);
  draft.put(["recipe", 1, "equipment", "fabric_optics"], { "leaf->spine": "Wide" });
  const changed = (await made(draft.text)).fabric;
  assert.deepEqual(changed.pairs, { "leaf->spine": ["Wide"], "spine->leaf": ["1600G-2xDR4"] });
  assert.equal(changed.components["1600G-2xDR4"].capex, "5600");
});
