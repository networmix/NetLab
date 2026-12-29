// The panel of what is selected on the drawing: a place, a node, a family, links or cables.
import { tupleKey } from "../../identity.js";
import { drawingAddress } from "../../map/path.js";
import { button, choose, element, field, input, keepFocus, select } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { copyOf, separate } from "../../editing/copies.js";
import { changes } from "../../editing/changes.js";
import { Draft } from "../../editing/draft.js";
import { opened } from "../../editing/levels.js";
import { removal } from "../../editing/removal.js";
import { nodeRenames, renameRecord } from "../../editing/rename.js";
import { cableName, linksOver, parts, routeAround, setRoute } from "../../editing/routes.js";
import { changeLabel, deleteLabel } from "../../editing/text.js";
import { number } from "../../editing/yaml.js";
import { described } from "../../editing/copies.js";
import { entry } from "./entry.js";
import { routeOptions } from "./forms.js";
import { amount, clean, recordsOf, refusal } from "./parts.js";
import { text } from "./text.js";
import { readable } from "./values.js";

const some = (all, most = 8) => `${all.slice(0, most).join(", ")}${all.length > most ? ` ${text.more(all.length - most)}` : ""}`;
const shown = value => value == null ? "" : Array.isArray(value) ? value.join(" / ") : String(value);

/** The path in the drawing that a place or a node has once it has another name. */
export const renamed = ({ path }, name) => [...path.slice(0, -1), { ...path.at(-1), name }];

export function createCard(desk) {
  const { forms } = desk, read = () => desk.source.draft, inCopy = id => copyOf(desk.view, read(), id);
  const place = id => desk.map.index.byName.get(id).place;
  const lineButton = one => !(one?.line > 0) || one.source !== desk.view.source ? "" : button(text.status.line(one.line), () => desk.reveal(one.line));

  /** Makes a change of a control, or lets it wait while the records of its card have other addresses in the text already. */
  const current = change => { const from = desk.view; return (...more) => desk.outdated(from) ? text.wait : change(...more); };

  /** A field with a number. Nothing changes when `accepts` refuses what a person typed, and then `bad` says why. */
  function numberField(label, value, accepts, change, { unit, locked, bad = text.needNumber } = {}) {
    const node = input({ value: locked && typeof value === "number" ? value.toLocaleString("en-US") : shown(value), inputmode: "decimal", "aria-label": label, readonly: locked ? "" : null });
    const put = current(change);
    entry(node, () => { const typed = amount(node.value); return accepts(typed) ? put(typed, node) : refusal(node.value, bad); });
    return field(label, node, null, unit ? element("span", {}, unit) : undefined);
  }

  /** A number of a link that can differ between runs: with its value for each variant, or with a menu that starts it. */
  function variedField(label, path, name, node, unit) {
    const value = path ? read().value([...path, name]) : null;
    if (value === null || !desk.editable) return node;
    const each = desk.compare.varied(value, (now, set) => {
      const box = input({ value: shown(now), inputmode: "decimal", "aria-label": label }), put = current(set);
      return entry(box, () => { const typed = amount(box.value); return typed >= 0 ? put(typed) : refusal(box.value, text.needZero); });
    });
    const items = desk.compare.items([...path, name], value, label);
    if (!items.length) return node;
    const more = button("⋯", event => choose(event.currentTarget, label, items), { class: "more", "aria-label": text.record.more(label), "aria-haspopup": "menu" });
    return element("div", { class: "may-vary" }, each ? element("div", { class: "field" }, element("span", {}, `${label}, ${unit}`), each) : node, more);
  }

  /** The record that a mark stands for, or null: a member of a family has none of its own, nor has what a step made. */
  function recordOf(item) {
    if (item.kind === "place") { const one = desk.view.places.find(({ id }) => id === item.placeId); return one?.own && !one.label ? one.path : null; }
    if (/\]$/.test(item.path.at(-1).name)) return null;
    const id = drawingAddress(item.path, "node"), paths = new Set(item.nodes.map(node => tupleKey(node.path)));
    const path = desk.view.holders.find(one => one.id === id)?.path ?? (paths.size === 1 && !item.nodes.some(node => node.id.startsWith(`${id}/`)) ? item.nodes[0].path : null);
    return path && ["network", "blueprints"].includes(path[0]) && path.at(-2) === "nodes" ? path : null;
  }

  /** The name of a place or a node. A new one reaches every part of the file that has the old one. */
  function title(item) {
    const path = recordOf(item), old = path && String(path.at(-1)).replace(/\[.*$/, "");
    if (!path || /[$*]/.test(old)) return element("h3", {}, item.name);
    const node = input({ value: old, class: "title", "aria-label": text.place.name }), change = current(rename);
    let now = old;  // The name in the text, which this card can be behind of.
    function rename(name) {
      const copy = path[0] === "blueprints" ? inCopy(item.nodes[0].id) : null, to = renamed(item, name), all = draft => make(draft, path);
      const make = (draft, own, only = null) => {
        const lines = renameRecord(draft, own, name);
        return lines.length ? { problem: text.mixed(old, text.list(lines.map(String))) }
          : { nodes: nodeRenames(desk.view, path, name, only) };
      };
      return copy ? forms.scope(copy, { title: text.copy.rename(drawingAddress(item.path, "node"), name), submit: text.place.rename, entry: node,
        all, only: draft => make(draft, [...separate(draft, copy).inside, ...path.slice(2)], copy.holder.id), apart: true, renamed: to }) : desk.change(all, { renamed: to });
    }
    return entry(node, () => {
      const name = clean(node.value), others = Object.keys(read().value(path.slice(0, -1)) ?? {}).map(one => one.replace(/\[.*$/, ""));
      if (name === now) { node.value = now; return null; }
      if (!name || others.includes(name)) return name ? text.taken(name) : text.needName;
      const said = change(name);
      return said.then ? said.then(answer => { if (answer === null) now = name; return answer; }) : said;
    });
  }

  /** The button that deletes records with everything that cannot be without them. */
  function remove(kind, name, paths, count, carried = []) {
    const before = read(), view = desk.view, found = removal(before, view, paths);
    const keep = carried.filter(link => !found.links.includes(link.key)).length;
    const label = count === null ? text.record.remove : deleteLabel(kind, found, count, keep);
    const after = kind === "cables" ? () => desk.fitAfterCableDeletion(found.cables) : undefined;
    return button(label, () => forms.remove(name, before, view, found, after), { class: "danger" });
  }
  const unique = paths => [...new Map(paths.map(path => [tupleKey(path), path])).values()];

  function removeItem(item) {
    const own = item.kind === "place" ? desk.view.places.find(({ id }) => id === item.placeId) : null;
    const holder = item.kind === "place" ? null : desk.view.holders.find(({ id }) => id === drawingAddress(item.path, "node"));
    if (item.kind === "place") {
      if (!own?.own) return lineButton(own);
      // The nodes of a place go with it only when their records describe no node of another place.
      const ids = new Set(item.nodes.map(node => node.id)), copies = new Map(item.nodes.map(node => { const copy = inCopy(node.id); return [copy?.holder.id ?? node.id, copy?.alone ? copy.holder.path : node.path]; }));
      const paths = unique([...copies.values()].filter(Boolean));
      const whole = [...copies.values()].every(path => path?.[0] === "network" && described(desk.view, path).nodes.every(id => ids.has(id)));
      return whole ? remove("places", item.name, [own.path, ...paths], 1) : lineButton(own);
    }
    if (holder?.own) return remove("nodes", item.name, [holder.path], item.nodes.length);
    const paths = unique(item.nodes.map(node => node.path).filter(Boolean));
    if (!paths.length) return "";
    const names = new Set(item.nodes.map(node => node.id)), whole = paths.every(path => described(desk.view, path).nodes.every(id => names.has(id)));
    if (paths[0][0] === "network" && whole) return remove("nodes", item.name, paths, item.nodes.length);
    const copy = paths[0][0] === "blueprints" && inCopy(item.nodes[0].id);
    if (!copy || !paths.every(path => path[1] === copy.template)) return lineButton(item.nodes[0]);
    if (copy.all.length < 2) return remove("nodes", item.name, paths, item.nodes.length);
    const before = read(), view = desk.view, found = removal(before, view, paths);
    const label = deleteLabel("nodes", found, found.nodes.length);
    return button(label, current(() => {
      if (!desk.checked || before !== read() || view !== desk.view) { desk.app.say(text.wait); return; }
      const next = new Draft(before.origin);
      const only = draft => {
        const apart = separate(draft, copy), inside = id => id.startsWith(`${copy.holder.id}/`);
        const move = one => one.path?.[0] === "blueprints" && one.path[1] === copy.template
          ? { ...one, path: [...apart.inside, ...one.path.slice(2)] } : one;
        const placed = all => all.map(one => inside(one.id) ? move(one) : one);
        return removal(draft, {
          ...view, nodes: placed(view.nodes), holders: placed(view.holders),
          links: view.links.map(one => inside(one.a) && inside(one.b) ? move(one) : one),
        }, paths.map(path => [...apart.inside, ...path.slice(2)]));
      };
      const separated = copy.alone ? only(next) : null, offsets = [0];
      next.text.split("\n").forEach(line => offsets.push(offsets.at(-1) + line.length + 1));
      const rows = [...new Set((separated?.namedLines ?? []).map(line => before.lineOf(next.changes.invertedDesc.mapPos(offsets[line - 1], 1))))];
      forms.ask(copy, {
        title: text.copy.delete(drawingAddress(item.path, "node")), submit: label,
        all: found.remove,
        only: draft => { separate(draft, copy); return separated.remove(draft); },
        apart: true, deleting: { name: item.name, all: { label, lines: found.namedLines },
          only: separated && { label: deleteLabel("nodes", separated, separated.nodes.length), lines: rows } },
      });
    }), { class: "danger" });
  }

  /** What the nodes announce to other AS and accept from them. Nothing where BGP does not run, unless a node has a policy all the same. */
  function policyFields(item) {
    const speakers = new Set(desk.view.domains.filter(one => one.routing === "bgp").flatMap(one => one.nodes));
    if (!item.nodes.some(({ id, ebgp_export: announced, allowas_in: accepted }) => speakers.has(id) || announced === "own" || accepted > 0)) return [];
    const accepted = new Set(item.nodes.map(one => one.allowas_in ?? 0));
    return [exportField(item), tip(numberField(text.as.accepted, accepted.size === 1 ? [...accepted][0] : null, value => Number.isInteger(value) && value >= 0,
      value => forms.setFact(item, "allowas_in", value), { bad: text.as.needAccepted }), text.as.acceptedTip)];
  }

  function exportField(item) {
    const { nodes } = item, held = [...new Set(nodes.map(one => one.ebgp_export ?? "all"))], key = tupleKey(["ebgp_export", ...nodes.map(({ id }) => id)]);
    const choice = select([...held.length > 1 ? [["", text.as.several]] : [], ...["all", "own"].map(one => [one, readable(one)])], held.length > 1 ? "" : held[0]);
    entry(choice, current(() => desk.choose(key, () => forms.setFact(item, "ebgp_export", choice.value))));
    desk.waitWith(key, choice);
    return tip(field(text.as.export, choice), text.as.exportTip);
  }

  function itemCard(item) {
    const { view } = desk, [node] = item.nodes, made = [title(item)], links = view.links.filter(link => item.nodes.some(({ id }) => id === link.a || id === link.b));
    if (item.kind !== "node") made.push(element("p", {}, `${text.status.nodes(item.nodes.length)}${item.nodes.length && item.kind === "place" ? `: ${some(item.nodes.map(one => one.id))}` : ""}`));
    else if (links.length) made.push(element("p", {}, `${text.status.links(links.length)}: ${some(links.map(link => link.a === node.id ? link.b : link.a))}`));
    if (item.kind === "node" && node.own && view.places.length) {
      const choice = select([...node.place ? [] : [["", text.node.none]], ...view.places.map(one => [one.id, one.id])], node.place ?? "");
      entry(choice, current(() => forms.move(node, choice.value)));
      made.push(field(text.node.place, choice));
    }
    if (item.nodes.length) {
      const held = [...new Set(item.nodes.map(one => one.asn ?? null))], one = held.length === 1 ? held[0] : null, known = forms.systems();
      const choice = select([...one === null ? [["", held.length > 1 ? text.as.several : text.as.none]] : [], ...known.map(asn => [String(asn), text.as.name(asn)]), ["new", `${text.as.add}…`]], one === null ? "" : String(one));
      const key = tupleKey(["asn", ...item.nodes.map(({ id }) => id)]);
      entry(choice, current(() => choice.value === "new" ? forms.newSystem(item) : desk.choose(key, () => forms.setSystem(item, Number(choice.value)))));
      desk.waitWith(key, choice);
      made.push(field(text.as.title, choice));
      made.push(...policyFields(item));
    }
    const path = item.kind !== "place" && new Set(item.nodes.map(one => tupleKey(one.path))).size === 1 ? node.path : null;
    if (path?.length >= 3 && path.at(-2) === "nodes" && (item.copies > 1 || item.kind === "node" && !/\]$/.test(node.id)) && !String(path.at(-1)).includes("[")) {
      made.push(numberField(text.copies, item.nodes.length, value => Number.isInteger(value) && value > 0,
        (value, field) => forms.changeNumber(node.id, path, "count", value, text.copy.changeCount(item.name), field), { bad: text.needCount }));
    }
    const others = desk.map.level.items.filter(other => other !== item && other.nodes.length);
    if (item.nodes.length && others.length && others.length <= 300) {
      const choice = select([["", text.link.choose], ...others.map(other => [other.key, other.name])], "");
      choice.addEventListener("change", () => { const other = others.find(one => one.key === choice.value); choice.value = ""; if (other) forms.newLink(item, other); });
      made.push(field(text.link.to_, choice));
    }
    const copy = item.kind === "place" && node ? inCopy(node.id) : null, shared = copy?.alone && copy.all.length > 1 && item.nodes.every(one => one.id.startsWith(`${copy.holder.id}/`));
    if (shared) made.push(element("p", {}, `${text.copies}: ${some(copy.all)}`));
    return [...made, element("div", { class: "buttons" },
      item.inner ? button(text.place.open, () => desk.go(opened(desk.map.index, item.path))) : "",
      item.kind === "place" && node ? button(text.copy.go, () => forms.copyPlace(item)) : "",
      shared ? tip(button(text.copy.separate, () => desk.edit(draft => { separate(draft, copy); }, { apart: true })), text.copy.apart(copy.holder.id)) : "",
      removeItem(item))];
  }

  /** Whether the file states a number at the record itself, or no number at all, so that it can change here. */
  function canState(path, name, copy, effective) {
    if (!path) return false;
    const stated = read().value([...path, name]);
    if (stated === undefined || stated === null) return effective === null || Boolean(copy && read().value(["blueprints", copy.template, "params", `${path.at(-1)}.${name}`]) != null);
    return typeof stated !== "object" && !/\$/.test(String(stated));
  }

  /** What links run through, as a list to choose from. Nothing when no cable leads between their places. */
  function route(path, links) {
    const { view } = desk, [from, to] = [links[0].a, links[0].b].map(place), pairs = new Set(links.map(link => tupleKey([link.a, link.b].map(place).sort()))), over = links[0].over;
    if (path?.[0] !== "network" || pairs.size > 1 || !from || !to || from === to) return "";
    if (over.length > 1) return element("p", { class: "note" }, text.cable.several);
    const host = element("div"), now = over.length ? parts(view, over[0]) : [], held = desk.ways.known(from, to);
    const fill = (ways, said = null) => keepFocus(host, () => {
      const known = ways.findIndex(way => [...way.cables].sort().join() === [...now].sort().join());
      const choice = select([...routeOptions(ways), ...now.length && known < 0 ? [["now", over[0]]] : [], ["", text.cable.none]], now.length ? known < 0 ? "now" : String(known) : "");
      choice.addEventListener("change", () => { if (choice.value !== "now") desk.edit(draft => setRoute(draft, { path, cables: choice.value ? ways[Number(choice.value)].cables : [] })); });
      host.replaceChildren(ways.length || now.length ? field(text.cable.route, choice, said) : "");
    });
    fill(held ?? []);
    if (!held) desk.ways.find(from, to).then(ways => { if (ways) fill(ways); }, error => fill([], error.message));
    return host;
  }

  function linkCard({ a, b, links }) {
    const { view } = desk, records = recordsOf(links);
    const limited = view.omitted.wires > 0;
    return [element("h3", {}, text.link.between(a.name, b.name)), ...records.slice(0, 12).map(({ path, links: mine }) => {
      const [link] = mine, copy = path?.[0] === "blueprints" ? inCopy(link.a) : null, all = path ? described(view, path).links : [], whole = path?.[0] === "network" && all.length === mine.length;
      const change = (name, value, field) => forms.changeNumber(link.a, path, name, value, text.copy.changeField(text.link[name]), field);
      const single = (name, value) => { const values = new Set(mine.map(one => shown(one[name]))); return values.size === 1 ? value : null; };
      const count = (limited ? text.status.shown.links : text.status.links)(mine.length);
      return element("fieldset", { class: "one-link", "data-record": path?.slice(2).join("/") }, element("legend", {}, mine.length > 1 || limited ? `${link.id}, ${count}` : text.link.between(link.a, link.b)),
        all.length > mine.length && !copy ? element("p", { class: "note" }, limited ? text.status.shown.links(all.length) : changeLabel({ links: all })) : "",
        element("div", { class: "pair" },
          variedField(text.link.capacity, path, "capacity", numberField(text.link.capacity, single("capacity", link.capacity), value => value > 0, (value, field) => change("capacity", value, field), { unit: view.units.rate, locked: !canState(path, "capacity", copy, link.capacity) }), view.units.rate),
          variedField(text.link.delay, path, "delay", numberField(text.link.delay, single("delay", link.delay), value => value >= 0, (value, field) => change("delay", value, field), { unit: view.units.time, locked: !canState(path, "delay", copy, link.delay), bad: text.needZero }), view.units.time)),
        route(path, mine), whole ? remove("links", link.id, [path], limited ? null : mine.length) : lineButton(link));
    }), records.length > 12 ? element("p", {}, text.more(records.length - 12)) : ""];
  }

  function cableCard({ a, b, cables }) {
    const { view } = desk, unit = view.units.length;
    // The ports and waves of one route are shown as that route.
    const shown = [...Map.groupBy(cables, cable => cable.own ? cable : routeAround(view, cable.id) ?? cable).keys()];
    return [element("h3", {}, text.link.between(a.name, b.name)), ...shown.slice(0, 12).map(cable => {
      const over = linksOver(view, cable.id), carried = over.map(({ link }) => link);
      const total = cable.ratedCapacity;
      return element("fieldset", {}, element("legend", {}, cableName(cable.id)),
        numberField(text.cable.length, cable.length, value => value > 0, value => desk.edit(draft => { if (!view.stated.length) changes.measure(draft, "length", unit); draft.set([...cable.path, "length"], number(value)); }), { unit, locked: !cable.own }),
        element("p", {}, `${text.status.links(carried.length)}${carried.length ? `: ${some(carried.map(link => text.link.between(link.a, link.b)))}` : ""}`),
        total === null ? "" : element("p", {}, `${text.link.total}: ${total.approx.toLocaleString("en-US")} ${total.unit}`),
        cable.own ? remove("cables", cableName(cable.id), [cable.path], 1, carried) : lineButton(cable));
    }), shown.length > 12 ? element("p", {}, text.more(shown.length - 12)) : ""];
  }

  /** The panel for a mark, a line or a cable of the drawing. */
  return drawn => {
    if (drawn.links) return linkCard(drawn);
    return drawn.cables ? cableCard(drawn) : itemCard(drawn);
  };
}
