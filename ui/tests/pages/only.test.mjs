// Every edit of every example changes what it is meant to and nothing else.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import { addDemand, addDomain, addFailure, addQuestion } from "../../../netlab_ui/static/editing/additions.js";
import { changes } from "../../../netlab_ui/static/editing/changes.js";
import { addCopy, copyOf, described, separate, setInCopy } from "../../../netlab_ui/static/editing/copies.js";
import { Draft } from "../../../netlab_ui/static/editing/draft.js";
import { readNames } from "../../../netlab_ui/static/editing/names.js";
import { removal } from "../../../netlab_ui/static/editing/removal.js";
import { renameRecord } from "../../../netlab_ui/static/editing/rename.js";
import { addCable, setRoute } from "../../../netlab_ui/static/editing/routes.js";
import { tupleKey } from "../../../netlab_ui/static/identity.js";
import { readWireKey } from "../../../netlab_ui/static/map/network.js";
import { accepted, cableRoutes, compare } from "./netlab.mjs";
import { only } from "./only.mjs";

const folders = ["../../../netlab_ui/examples/", "models/"].map(one => new URL(one, import.meta.url));
const files = process.env.MODELS?.split(" ") ?? folders.flatMap(folder => readdirSync(folder)
  .filter(name => name.endsWith(".yaml") && !name.endsWith(".recipe.yaml")).map(name => new URL(name, folder)));
const most = Number(process.env.EACH ?? 4);
const some = list => list.filter((_, i) => i % Math.max(1, Math.ceil(list.length / most)) === 0);
const id = address => address.replace(/ \(.*$/, "");  // A link of a family is named with its ends.
const among = (...names) => { const all = new Set(names); return (kind, address) => all.has(id(address)); };
const paths = list => [...new Map(list.filter(one => one.path).map(one => [tupleKey(one.path), one.path])).values()];

for (const file of files) {
  const name = String(file).split("/").at(-1), text = readFileSync(file, "utf8");
  const seen = accepted(text);
  const each = (title, run) => test(`${name}: ${title}`, async () => run(await seen));

  each("a value that is written again changes no text", () => {
    const draft = new Draft(text);
    for (const [section, value] of Object.entries(draft.value([]))) draft.put([section], value);
    assert.equal(draft.text, text);
  });

  each("additions", async view => {
    const [a, b] = view.nodes.map(node => node.id), places = view.places.map(one => one.id);
    const edits = {};
    if (places.length > 1) {
      edits.cable = draft => { const made = addCable(draft, { a: places[0], b: places[1], length: 5 }); return (kind, address) => address === made || kind === "units"; };
    }
    Object.assign(edits, {
      node: draft => { changes.node(draft, { name: "New", place: places[0] }); return among("New"); },
      place: draft => { changes.place(draft, { name: "New", lat: 1, lon: 2, nodes: ["New-node"] }); return among("New", "New-node"); },
      link: draft => among(changes.link(draft, { a, b, capacity: 7 })),
      demand: draft => among(addDemand(draft, view, false), "net"),
      domain: draft => among(addDomain(draft)),
      failure: draft => among(...["link", "node", "place", "mix"].slice(places.length ? 0 : 3).map(kind => addFailure(draft, view, kind))),
      question: draft => among(...["placement", "max_flow"].map(type => addQuestion(draft, view, type)), "net"),
    });
    if (!a) for (const title of ["link", "demand", "question", "failure"]) delete edits[title];
    for (const [title, edit] of Object.entries(edits)) {
      const refused = title === "domain" && (view.domains.length || !a) ? /./ : null;  // A domain needs nodes, and a node has one.
      await only(text, draft => ({ meant: edit(draft), refused }), title);
    }
  });

  each("new names", async () => {
    const { records } = readNames(new Draft(text)), all = [...records.values()].filter(one => one.places.length);
    for (const same of Map.groupBy(all, one => one.kind).values()) {
      for (const { kind, name: old, places: [path], key } of some(same)) {
        const home = path[0] === "recipe" ? path.slice(3) : path;
        const renamed = await only(text, draft => {
          const shared = renameRecord(draft, home, "Q-new");
          assert.deepEqual(shared, [], key);
          return { back: said => said.replace(/(?<![\w-])Q-new(?![\w-])/g, old) };
        }, `${kind} ${key}`);
        // A row with a new name is a new row, so its own facts are compared under the old name.
        const again = new Draft(renamed);
        renameRecord(again, [...home.slice(0, -1), /^[^[]*/.exec(home.at(-1))[0] === old ? home.at(-1).replace(old, "Q-new") : "Q-new"], old);
        assert.deepEqual(await compare(text, again.text), [], `${kind} ${key} and back`);
      }
    }
  });

  each("deletions take what the button says", async view => {
    for (const kind of ["nodes", "places", "cables", "links"]) {
      for (const path of some(paths(view[kind]))) {
        await only(text, draft => {
          const { remove, rules, links, ...found } = removal(draft, view, [path]);
          remove();
          const lines = links.map(readWireKey), holders = view.holders.filter(holder =>
            view.nodes.every(one => !one.id.startsWith(`${holder.id}/`) || found.nodes.includes(one.id)));
          const gone = among(...Object.values(found).flat(), ...lines.map(([link]) => link), ...holders.map(one => one.id),
            ...found.meshes.map(mesh => mesh.split("/").at(-1)));
          // A family can keep some of its links.
          const left = new Set(view.links.filter(one => !links.includes(one.key)).map(one => one.id));
          return { removes: true, refused: /finds nothing|selects 1|names no/, meant: (target, address) => gone(target, address) && (target !== "links" || !left.has(address)) };
        }, `${kind} ${path.join("/")}`);
      }
    }
  });

  each("facts of nodes and links", async view => {
    for (const path of some(paths(view.links))) {
      const { links } = described(view, path), own = among(...links.map(key => readWireKey(key)[0]));
      const params = path[0] === "blueprints" && new Draft(text).value(["blueprints", path[1], "params", `${path.at(-1)}.capacity`]);
      if (params == null || params === false) {
        await only(text, draft => { changes.capacity(draft, { path, capacity: 1.5 }); return (kind, address) => kind === "links" && own(kind, address); }, `capacity ${path.join("/")}`);
      }
      const link = view.links.find(one => tupleKey(one.path) === tupleKey(path)), site = end => view.nodes.find(node => node.id === end)?.place;
      const source = site(link.a), destination = site(link.b);
      if (path[0] !== "network" || !source || !destination || !view.cables.length) continue;
      const [cables] = await cableRoutes(text, source, destination);
      if (!cables) continue;
      await only(text, draft => {
        const before = new Set(Object.keys(draft.section("physical")));
        setRoute(draft, { path, cables });
        const made = Object.keys(draft.section("physical")).filter(one => !before.has(one));
        return { refused: /delay|length/, meant: (kind, address) => kind === "links" ? own(kind, address) : made.includes(address) };
      }, `route ${path.join("/")}`);
    }
    for (const { id: node } of some(view.nodes)) {
      await only(text, draft => {
        assert.equal(changes.asn(draft, { view, nodes: [node], asn: 64999 }), null);
        return (kind, address, field) => kind === "nodes" && address === node && field === "asn";
      }, `AS of ${node}`);
    }
  });

  each("routing", async view => {
    for (const domain of some(view.domains)) {
      for (const routing of ["bgp", "shortest_paths"]) {
        await only(text, draft => {
          changes.routing(draft, { view, name: domain.name, routing });
          return {
            refused: /centralized|mesh|bgp|admission|allocation/i,
            meant: (kind, address, field) => kind === "domains" ? address === domain.name : kind === "nodes" && field === "asn" && domain.nodes.includes(address),
          };
        }, `${routing} in ${domain.name}`);
      }
    }
  });

  each("copies", async view => {
    for (const holder of some(view.holders)) {
      const copy = copyOf(view, new Draft(text), holder.id);
      if (!copy?.alone || copy.holder !== holder) continue;
      await only(text, draft => { separate(draft, copy); }, `separate ${holder.id}`);
      for (const link of some(paths(view.links).filter(path => path[1] === copy.template))) {
        await only(text, draft => {
          setInCopy(draft, { copy, path: link, field: "capacity", value: 3.5, only: true });
          return (kind, address, field) => kind === "links" && address.startsWith(`${holder.id}/${link.at(-1)}`) && field.startsWith("capacity");
        }, `${holder.id}: ${link.at(-1)}`);
      }
      await only(text, draft => {
        const made = addCopy(draft, { path: holder.path, place: view.places[0].id, taken: new Set([...view.holders, ...view.nodes].map(one => one.id)) });
        return (kind, address) => address === made || address.startsWith(`${made}/`);
      }, `a copy of ${holder.id}`);
    }
  });
}
