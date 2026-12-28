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

/** All that a text states, by path: { all, parts }. `all` has each { path, value }, and `parts` every path that leads to one. A section in a step of the recipe has the path that it has at the start of a file. */
function statements(source) {
  const found = new Map(), seen = new Map();
  const nth = name => { const n = (seen.get(name) ?? 0) + 1; seen.set(name, n); return n === 1 ? [] : [String(n)]; };
  function walk(value, path) {
    if (path.at(-1) === "rules" && Array.isArray(value)) {
      for (const rule of value) {
        // A rule has no name. What it is for tells it from the others, also when one comes before it.
        const { set, ...who } = isMap(rule) ? rule : { rule }, name = Object.values(who).flat().map(one => typeof one === "string" ? one : flow(one)).join(", ");
        walk(set ?? {}, [...path, name, ...nth(key([...path, who]))]);
      }
    } else if (path.length === 1 && path[0] === "recipe" && Array.isArray(value)) {
      for (const step of value) for (const [name, body] of Object.entries(isMap(step) ? step : { step })) {
        if (name === "add" && isMap(body) && !("file" in body)) walk(body, []); else walk(body, ["recipe", name, ...nth(name)]);
      }
    } else if (isMap(value) && (Object.keys(value).length || !path.length)) {
      for (const [name, one] of Object.entries(value)) walk(one, [...path, ...isRecord([...path, name]) ? [name] : name.split(".")]);
    } else found.set(key(path), { path, value: typeof value === "string" ? value : flow(value) });
  }
  let model = null;
  // The file on disk can be broken while the draft is not. All of the draft is a change then.
  // Another check tells of names that stand twice, and looking for them takes seconds in a large file.
  try { model = parseDocument(source, { uniqueKeys: false }).toJS(); } catch { /* It states nothing that can be compared. */ }
  walk(isMap(model) ? model : {}, []);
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

/** Every path with another value: { path, before, after }, where undefined means that the text does not state it. */
function differences(old, now) {
  const all = [...new Set([...old.all.keys(), ...now.all.keys()])].map(at => ({ path: (old.all.get(at) ?? now.all.get(at)).path, before: old.all.get(at)?.value, after: now.all.get(at)?.value })).filter(one => one.before !== one.after);
  // An empty section that gets its first entry has lost nothing.
  return all.filter(({ path, before, after }) => !(before === "{}" && after === undefined && has(now, path) || after === "{}" && before === undefined && has(old, path)));
}

/** What a row is about: a unit, what a study keeps over time, or a field by its name. */
const nameOf = path => path[0] === "units" ? key(path) : path.includes("time_outputs") ? "time_outputs" : path.slice(path.includes("attrs") ? path.indexOf("attrs") : -1).join(".");
const labelOf = (name, path) => words.named[name] ?? words[Object.keys(words.fields).find(one => words.fields[one] === name)] ?? text.words(path.at(-1));
const placeOf = path => path[0] === "units" ? "" : path.includes("time_outputs") ? path.at(-1) : path.slice(0, -1).filter(step => !kinds.has(step)).join(" / ");

/**
 * The differences between the text that the file has, `disk`, and the text that will be saved, `next`, as
 * [{ name, label, before, after, where, reason, fields }]. `draft` is the text on the page before the form, when it
 * differs from the file. `asked` are the fields that the form shows by name: what it writes there needs no row, but what
 * the draft had changed there before does. `known(name, path)` gives the values that hold in the network for something
 * that the text does not state, or undefined.
 */
export function besides({ disk, draft = disk, next, asked = [], known = () => undefined }) {
  const old = stated(disk), was = stated(draft), now = stated(next), rows = new Map();
  const names = new Set([...old.all.values()].map(({ path }) => nameOf(path)));
  const add = (id, row, { before = [], after, where }) => {
    const one = rows.get(id) ?? { ...row, before: new Set(), after: new Set(), where: new Set() };
    for (const value of before) one.before.add(value);
    one.after.add(after);
    if (where) one.where.add(where);
    rows.set(id, one);
  };
  for (const { path, before, after } of differences(old, now)) {
    const mine = was.all.get(key(path))?.value !== before, end = path.findIndex((_, i) => isRecord(path.slice(0, i + 1))) + 1, record = path.slice(0, end);
    if (end && has(old, record) !== has(now, record)) {
      const kind = record.at(-2), said = after === undefined ? "removed" : "added", id = `${kind} ${said}`;
      add(id, { name: kind, label: text.changes.kinds[kind] ?? text.outline[kind], reason: "", fields: [] }, { after: text.changes.said[said], where: record.at(-1) });
      rows.get(id).fields.push([path.slice(end).join("."), after ?? before]);
      continue;
    }
    const name = nameOf(path);
    if (asked.includes(name) && !mine) continue;
    const effective = mine || before !== undefined ? undefined : known(name, path);
    if (effective?.every(value => value === after)) continue;
    // A rule, a blueprint or another file can state for the same object what this place does not.
    const unknown = old.external || names.has(name), first = path[0] === "domains" && !has(old, path.slice(0, 2));
    const earlier = before !== undefined ? [before] : effective?.filter(value => value !== after).map(value => value ?? text.changes.unset) ?? (unknown ? [] : [text.changes.unset]);
    // A place whose value before is not known stands apart, so that it does not seem to have that of another.
    add(earlier.length ? name : `${name} unknown`, { name, label: labelOf(name, path), reason: words.reasons[name] ?? (mine ? words.unsaved : first ? words.newDomain : ""), fields: [] }, {
      before: earlier, after: after ?? text.changes.unset, where: placeOf(path),
    });
  }
  // What can change the answers without time stands first.
  const rank = ({ name }) => ["switchover", "admission"].includes(name) ? 0 : 1;
  return [...rows.values()].sort((a, b) => rank(a) - rank(b)).map(one => ({ ...one, before: [...one.before], after: [...one.after], where: [...one.where] }));
}

const some = all => [...all.slice(0, most), ...all.length > most ? [text.more(all.length - most)] : []].join(", ");
const said = value => value === "true" ? words.on : value === "false" ? words.off : value;
/** The same as rows for the list of changes. The lines below them have what is too long for a row. */
export const changeRows = texts => besides(texts).map(({ name, label, before, after, where, reason, fields }) => element("div", { class: "change-row", "data-change": name },
  element("span", {}, tip(element("span", {}, label), reason, { lines: where.length === 1 ? fields.map(([field, value]) => [text.words(field), value]) : [] }), where.length ? element("small", {}, some(where)) : ""),
  element("span", {}, fields.length ? after.join(", ") : [...before, ...after].some(one => one.length > longest) ? words.other : words.from(some(before.map(said)), some(after.map(said))))));
