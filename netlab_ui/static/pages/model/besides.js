// What a form changes in the model besides the values that a person enters in it. The rows come from the two texts and
// not from what the form means to do, so that no change is saved without a row. Times and Simulate share them.
import { element } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { parseDocument } from "../../editor-deps.js";
import { flow } from "../../editing/yaml.js";
import { text } from "./text.js";

const words = text.times, isMap = value => value !== null && typeof value === "object" && !Array.isArray(value);
/** Sections whose entries are named one by one when they come or go, with all their fields in the tooltip. */
const listed = new Set(["nodes", "links", "physical", "components", "demands", "failures", "questions", "maintenance", "campaigns", "health"]);
/** Steps of a path that say what kind of thing follows and are no name of it. */
const kinds = new Set([...listed, "network", "domains", "meshes", "forwarding", "rules", "blueprints", "units", "study"]);
const key = path => JSON.stringify(path), longest = 40, most = 3;

/** Whether a path leads to an entry of a listed section: of the model, or of the nodes and links of a blueprint. */
const isRecord = path => listed.has(path.at(-2)) && (path.length === 2 || path.length === 3 && path[0] === "network" || path.length === 4 && path[0] === "blueprints");

/**
 * All that a text states, by path: { all, parts }. `all` has each { path, value, at, who }, and `parts` every path that
 * leads to one. A section in a step of the recipe has the path that it has at the start of a file. `at` is the place as a
 * view gives it, where a rule has its number, and `who` is what a rule is for.
 */
function statements(source) {
  const found = new Map(), seen = new Map();
  const nth = name => { const n = (seen.get(name) ?? 0) + 1; seen.set(name, n); return n === 1 ? [] : [String(n)]; };
  function walk(value, path, at, who = null) {
    if (path.at(-1) === "rules" && Array.isArray(value)) {
      for (const [n, rule] of value.entries()) {
        // A rule has no name. What it is for tells it from the others, also when one comes before it.
        const { set, ...who } = isMap(rule) ? rule : { rule }, name = Object.values(who).flat().map(one => typeof one === "string" ? one : flow(one)).join(", ");
        walk(set ?? {}, [...path, name, ...nth(key([...path, who]))], [...at, n, "set"], who);
      }
    } else if (path.length === 1 && path[0] === "recipe" && Array.isArray(value)) {
      for (const step of value) for (const [name, body] of Object.entries(isMap(step) ? step : { step })) {
        if (name === "add" && isMap(body) && !("file" in body)) walk(body, [], []); else walk(body, ["recipe", name, ...nth(name)], []);
      }
    } else if (isMap(value) && (Object.keys(value).length || !path.length)) {
      for (const [name, one] of Object.entries(value)) walk(one, [...path, ...isRecord([...path, name]) ? [name] : name.split(".")], [...at, name], who);
    } else found.set(key(path), { path, value: typeof value === "string" ? value : flow(value), at: key(at), who });
  }
  let model = null;
  // The file on disk can be broken while the draft is not. All of the draft is a change then.
  // Another check tells of names that stand twice, and looking for them takes seconds in a large file.
  try { model = parseDocument(source, { uniqueKeys: false }).toJS(); } catch { /* It states nothing that can be compared. */ }
  walk(isMap(model) ? model : {}, [], []);
  return { all: found, external: isMap(model) && "recipe" in model, parts: new Set([...found.values()].flatMap(({ path }) => path.map((_, i) => key(path.slice(0, i + 1))))) };
}
const read = new Map();
/** The same, kept for the few texts that a form compares again and again. */
function stated(source) {
  const found = read.get(source) ?? statements(source);
  read.delete(source);
  read.set(source, found);
  if (read.size > most) read.delete(read.keys().next().value);
  return found;
}

/** Whether a text states anything at a path or below it. */
const has = ({ parts }, path) => parts.has(key(path));

/** Every path with another value: { path, at, who, before, after }, where undefined means that the text does not state it. */
function differences(old, now) {
  const all = [...new Set([...old.all.keys(), ...now.all.keys()])].map(one => ({ ...now.all.get(one) ?? old.all.get(one), before: old.all.get(one)?.value, after: now.all.get(one)?.value })).filter(one => one.before !== one.after);
  // An empty section that gets its first entry has lost nothing.
  return all.filter(({ path, before, after }) => !(before === "{}" && after === undefined && has(now, path) || after === "{}" && before === undefined && has(old, path)));
}

/** What a row is about: a unit, what a study keeps over time, or a field by its name. */
const nameOf = path => path[0] === "units" ? key(path) : path.includes("time_outputs") ? "time_outputs" : path.slice(path.includes("attrs") ? path.indexOf("attrs") : -1).join(".");
const labelOf = (name, path) => words.named[name] ?? words[Object.keys(words.fields).find(one => words.fields[one] === name)] ?? text.words(path.at(-1));
const placeOf = path => path[0] === "units" ? "" : path.includes("time_outputs") ? path.at(-1) : path.slice(0, -1).filter(step => !kinds.has(step)).join(" / ");
/** The places that a row names. A rule for several nodes names each of them. */
const placesOf = ({ path, who }) => { const [names, ...more] = Object.values(who ?? {}); return path[0] === "rules" && names && !more.length ? [names].flat().map(one => typeof one === "string" ? one : flow(one)) : [placeOf(path)].filter(Boolean); };

/**
 * The differences between the text that is saved, `disk`, and the one that will be, `next`, as
 * [{ name, label, before, after, where, reason, fields }]. `fields` has those of each new entry by its name. `draft` is the text on the page before the form, when it
 * differs from the saved one. `asked(name, difference)` tells whether the form names this very place at a field: what it
 * writes there needs no row, but what the draft had changed there before does. `known(name, difference)` gives the values
 * that the very objects of a place have in the network while the text does not state them there, null for none, or
 * undefined. The network is that of the draft, so it says nothing about a file that has another text.
 */
export function besides({ disk, draft = disk, next, asked = () => false, known = () => undefined }) {
  const old = stated(disk), was = stated(draft), now = stated(next), rows = new Map(), same = new Set();
  const names = new Set([...old.all.values()].map(({ path }) => nameOf(path)));
  for (const one of differences(old, now)) {
    const { path, before, after } = one, mine = was.all.get(key(path))?.value !== before, end = path.findIndex((_, i) => isRecord(path.slice(0, i + 1))) + 1, record = path.slice(0, end);
    if (end && has(old, record) !== has(now, record)) {
      const kind = record.at(-2), said = after === undefined ? "removed" : "added", id = `${kind} ${said}`;
      const row = rows.get(id) ?? { name: kind, label: text.changes.kinds[kind] ?? text.outline[kind], reasons: [], before: [], after: [text.changes.said[said]], where: new Set(), fields: new Map() };
      row.where.add(record.at(-1));
      row.fields.set(record.at(-1), [...row.fields.get(record.at(-1)) ?? [], [path.slice(end).join("."), after ?? before]]);
      rows.set(id, row);
      continue;
    }
    const name = nameOf(path);
    if (!mine && asked(name, one)) continue;
    const effective = before !== undefined || disk !== draft ? undefined : known(name, one);
    if (effective?.every(value => value === after)) { same.add(key([...path.slice(0, -1), name])); continue; }
    // A rule, a blueprint or another file can state for the same object what this place does not.
    const unknown = before === undefined && !effective && (old.external || names.has(name)), first = path[0] === "domains" && !has(old, path.slice(0, 2));
    const earlier = before !== undefined ? [before] : effective ? effective.filter(value => value !== after).map(value => value ?? text.changes.unset) : unknown ? [] : [text.changes.unset];
    // One row has the places with one value before and one after, so that no place seems to have that of another.
    const id = key([name, earlier, after ?? null]), row = rows.get(id) ?? { name, label: labelOf(name, path), before: earlier, after: [after ?? text.changes.unset], where: new Set(), fields: new Map(), paths: [], reasons: [words.reasons[name] ?? (mine ? words.unsaved : first ? words.newDomain : ""), unknown ? words.unknown : ""] };
    for (const place of placesOf(one)) row.where.add(place);
    row.paths.push(path);
    rows.set(id, row);
  }
  // What can change the answers without time stands first.
  const rank = ({ name }) => ["switchover", "admission"].includes(name) ? 0 : 1;
  return [...rows.values()].sort((a, b) => rank(a) - rank(b)).map(({ paths = [], reasons, ...one }) => {
    const beside = one.name === "admission" && paths.some(path => same.has(key([...path.slice(0, -1), "routing"])));
    return { ...one, where: [...one.where], reason: [...reasons, beside ? words.withRouting : ""].filter(Boolean).join(" ") };
  });
}

const said = value => value === "true" ? words.on : value === "false" ? words.off : value;
const written = ({ before, after, fields }) => fields.size ? after.join(", ") : words.from(before.map(said).join(", "), after.map(said).join(", "));
/** The first names of a list. When there are more, its tooltip has all. */
export const firstOf = (names, lead = "") => tip(element("span", {}, [...names.slice(0, most), ...names.length > most ? [words.more(names.length - most)] : []].join(", ")), lead || names.length > most ? `${lead}${names.join(", ")}` : "", { scroll: true });

/** One change of a setting: its places with the value before and after. */
function changeRow(one) {
  const { name, label, before, after, where, reason, fields } = one;
  return element("div", { class: "change-row", "data-change": name },
    element("span", {}, tip(element("span", {}, label), reason, { lines: where.length === 1 ? linesOf(fields.get(where[0])) : [] }), where.length ? element("small", {}, where.join(", ")) : ""),
    element("span", {}, !fields.size && [...before, ...after].some(value => value.length > longest) ? words.other : written(one)));
}
const linesOf = (fields = []) => fields.map(([field, value]) => [text.words(field), value]);

/** More changes of a setting than a list can show. The row opens, and each place stands there with its own values. */
function openingRow(all, places, open) {
  const [{ name, label, after, reason, fields }] = all, id = key([name, fields.size ? after : null]), inside = element("div", {});
  const fill = () => inside.replaceChildren(...all.flatMap(one => one.where.map(place => element("div", { class: "change-row" },
    tip(element("span", {}, place), one.reason, { lines: linesOf(one.fields.get(place)) }), element("span", {}, written(one))))));
  const row = element("details", { class: "change-row", "data-change": name, open: open.has(id) ? "" : null },
    tip(element("summary", {}, label, element("small", {}, words.count(places, fields.size ? after[0] : null))), all.every(one => one.reason === reason) ? reason : ""), inside);
  // A list can be long, so it is made when a person opens it, and it stays open when the form draws its rows again.
  if (open.has(id)) fill();
  row.addEventListener("toggle", () => { if (row.open) { open.add(id); if (!inside.children.length) fill(); } else open.delete(id); });
  return row;
}

/** The same as rows for the list of changes. `open` keeps for a form which rows a person has opened. */
export const changeRows = ({ open = new Set(), ...texts }) => [...Map.groupBy(besides(texts), one => key([one.name, one.fields.size ? one.after : null])).values()].flatMap(all => {
  const places = all.reduce((sum, one) => sum + Math.max(1, one.where.length), 0);
  return places > most ? [openingRow(all, places, open)] : all.map(changeRow);
});
