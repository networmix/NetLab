// The parts of a file with a recipe change like the parts of a plain model, and every other line stays as it was.
import assert from "node:assert/strict";
import test from "node:test";
import { parseDocument } from "../../../netlab_ui/static/editor-deps.js";
import { changes } from "../../../netlab_ui/static/next/editing/changes.js";
import { Draft } from "../../../netlab_ui/static/next/editing/draft.js";
import { renameRecord } from "../../../netlab_ui/static/next/editing/rename.js";

const text = `units: {rate: Gb/s}  # all rates
components:
  Core: {capex: 5}   # list price
recipe:
  - geography: {file: map.json}
  # two sites in each metro
  - sites:
      pops: 2
      dc_at: [Boston, Denver]
  - equipment: {platforms: {core: Core}}
  - add:
      failures:
        mix:
          modes:
            - weight: 30   # roads
              failures:
                - {physical: '**', any: 1}
            - {weight: 70, failures: [{links: '**', any: 3}]}
      questions:
        most: {type: max_scale, demands: '**', resolution: 0.01}
        lost: {type: placement, demands: '**', failures: mix, scale: most}
study:
  vars:
    seed: [1, 2]
  placement: lost
`;
const data = draft => { const tree = parseDocument(draft.text); assert.deepEqual(tree.errors, [], draft.text); return tree.toJS(); };
const lost = draft => text.split("\n").filter(line => !draft.text.split("\n").includes(line));

test("a section of the model is found in the step that adds it", () => {
  const draft = new Draft(text);
  assert.equal(draft.value(["questions", "most", "resolution"]), 0.01);
  draft.put(["questions", "most", "resolution"], 0.1);
  draft.put(["questions", "flow"], { type: "max_flow", source: "A", destination: "B" });
  draft.put(["domains", "wan"], { nodes: "**", forwarding: { routing: "centralized_te", admission: "controlled", source_allocation: "optimized", allocation: "optimized" } });
  const [, , , { add }] = data(draft).recipe;
  assert.equal(add.questions.most.resolution, 0.1);
  assert.deepEqual(Object.keys(add.questions), ["most", "lost", "flow"]);
  assert.equal(add.domains.wan.forwarding.routing, "centralized_te");
  assert.equal(lost(draft).length, 1);
});

test("parameters of steps, and lists inside lists", () => {
  const draft = new Draft(text);
  draft.put(["recipe", 1, "sites", "pops"], 3);
  draft.put(["recipe", 1, "sites", "dc_at"], []);
  draft.put(["recipe", 2, "equipment", "optics"], { "core->core": "Core" });
  draft.put(["failures", "mix", "modes", 0, "weight"], 40);
  draft.put(["failures", "mix", "modes", 0, "failures", 0], { nodes: "**", match: { "attrs.role": ["core", "leaf"] }, any: 1 });
  draft.put(["failures", "mix", "modes", 1, "failures", 0, "weight_by"], "capacity");
  draft.insert(["failures", "mix", "modes"], 2, { weight: 5, failures: "$fabric" });
  const { recipe } = data(draft);
  assert.deepEqual(recipe[1].sites, { pops: 3, dc_at: [] });
  assert.deepEqual(recipe[2].equipment.optics, { "core->core": "Core" });
  assert.deepEqual(recipe[3].add.failures.mix.modes, [
    { weight: 40, failures: [{ nodes: "**", match: { "attrs.role": ["core", "leaf"] }, any: 1 }] },
    { weight: 70, failures: [{ links: "**", any: 3, weight_by: "capacity" }] }, { weight: 5, failures: "$fabric" }]);
  assert.match(draft.text, /weight: 40 {3}# roads/);
  assert.match(draft.text, /# two sites/);
});

test("steps are added, moved and deleted", () => {
  const draft = new Draft(text);
  draft.insert(["recipe"], 2, { site_links: { intra_metro: 1, dc_to_pop: 2, inter_metro_corridor: 3 } });
  assert.deepEqual(data(draft).recipe.map(one => Object.keys(one)[0]), ["geography", "sites", "site_links", "equipment", "add"]);
  assert.deepEqual(lost(draft), []);
  draft.shift(["recipe"], 3, 1);
  assert.deepEqual(data(draft).recipe.map(one => Object.keys(one)[0]), ["geography", "equipment", "sites", "site_links", "add"]);
  draft.shift(["recipe"], 1, 3);
  draft.remove(["recipe", 2]);
  assert.equal(draft.text, text.replace("  - equipment: {platforms: {core: Core}}\n", "").replace("  - add:", "  - equipment: {platforms: {core: Core}}\n  - add:"));
  for (let n = 0; n < 4; n += 1) draft.remove(["recipe", 0]);
  assert.equal(data(draft).recipe, undefined);
});

test("a new name reaches every place that uses the old one", () => {
  const draft = new Draft(text);
  renameRecord(draft, ["failures", "mix"], "all-kinds");
  renameRecord(draft, ["questions", "most"], "growth");
  renameRecord(draft, ["questions", "lost"], "loss");
  renameRecord(draft, ["components", "Core"], "Router");
  const found = data(draft);
  assert.deepEqual(found.recipe[3].add.questions.loss, { type: "placement", demands: "**", failures: "all-kinds", scale: "growth" });
  assert.equal(found.study.placement, "loss");
  assert.equal(found.recipe[2].equipment.platforms.core, "Router");
});

test("the first part of the model after the steps gets a step of its own", () => {
  const draft = new Draft("recipe:\n- geography: {file: map.json}\n");
  changes.traffic(draft, { total: 5 });
  changes.failures(draft, ["link"]);
  draft.addRule("{nodes: '**', set: {attrs.a: 1}}");
  draft.put(["components", "Core"], { capex: 1 });
  draft.put(["study", "vars", "seed"], [1, 2]);
  const found = data(draft);
  assert.deepEqual(Object.keys(found.recipe[1].add), ["domains", "demands", "failures", "questions", "rules"]);
  assert.deepEqual([found.components, found.study], [{ Core: { capex: 1 } }, { vars: { seed: [1, 2] } }]);
});

test("a long value takes several lines, and an empty file its first section", () => {
  const draft = new Draft("");
  const names = Array.from({ length: 30 }, (_, i) => `metro-number-${i}`);
  draft.put(["recipe"], [{ sites: { pops: 2, dc_at: names } }]);
  assert.deepEqual(data(draft).recipe[0].sites.dc_at, names);
  assert.ok(draft.text.split("\n").every(line => line.length < 130), draft.text);
  draft.put(["study", "vars", "design", "Clos"], { design: "clos" });
  draft.put(["study", "vars", "design", "Clos", "fabric"], [{ links: "**", any: 4 }]);
  draft.put(["study", "vars", "design", "Single router"], { design: "single", fabric: [] });
  assert.deepEqual(data(draft).study.vars.design, { Clos: { design: "clos", fabric: [{ links: "**", any: 4 }] }, "Single router": { design: "single", fabric: [] } });
});

test("line breaks stay as each line has them", () => {
  const file = "# сеть\r\nnetwork:\r\n  nodes:\n    A: {attrs.tag: 'ЦОД', attrs.code: 0.00001000} # имя\r\n    B: {}\r\nrules: []\r\n";
  const draft = new Draft(file);
  assert.equal(draft.file, file);
  changes.node(draft, { name: "C" });
  assert.equal(draft.file, file.replace("    B: {}\r\n", "    B: {}\r\n    C: {}\r\n"));
  draft.remove(["network", "nodes", "B"]);
  draft.put(["network", "nodes", "A", "attrs.tag"], "x");
  assert.equal(draft.file, file.replace("    B: {}\r\n", "    C: {}\r\n").replace("'ЦОД'", "x"));
});

test("a value that is put again keeps the parts that stay the same", () => {
  const draft = new Draft("failures:\n  mix:\n    modes:\n      - {weight: 30.0, failures: [a]}   # roads\n      - {weight: 7.0e+1, failures: [b]}\n    seed:   1\n");
  const value = draft.value(["failures", "mix"]);
  value.modes[1].failures = ["b", "c"];
  value.modes.push({ weight: 5, failures: ["d"] });
  value.seed = 2;
  draft.put(["failures", "mix"], value);
  assert.equal(draft.text, "failures:\n  mix:\n    modes:\n      - {weight: 30.0, failures: [a]}   # roads\n      - {weight: 7.0e+1, failures: [b, c]}\n      - {weight: 5, failures: [d]}\n    seed:   2\n");
});

test("a record that outgrows its line keeps its values as they are written", () => {
  const draft = new Draft("domains:\n  wan: {nodes: '**', spf_delay: 0.0100, forwarding: {routing: centralized_te, allocation: optimized}}\n  other: {spf_delay: 1.0}\n");
  draft.put(["domains", "wan", "controller_period"], 30);
  draft.put(["domains", "wan", "controller_delay"], 3);
  assert.equal(draft.text, "domains:\n  wan:\n    nodes: '**'\n    spf_delay: 0.0100\n    forwarding: {routing: centralized_te, allocation: optimized}\n    controller_period: 30\n    controller_delay: 3\n  other: {spf_delay: 1.0}\n");
});
