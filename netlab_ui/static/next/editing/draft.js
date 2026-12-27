// A model's text that changes the way a person would change it: a few characters in the right place, and
// comments, order and every other line stay. This module knows YAML and the sections of a model, and no screen.
//
// A path leads to a value: ["network", "nodes", "A", "asn"], with a number for an entry of a list. A section
// that a step of the recipe adds has the same path as one at the start of the file.
import { ChangeSet, isMap, isSeq, parseDocument } from "../../editor-deps.js";
import { block, flow, item, written } from "./yaml.js";

const order = [
  "units", "vars", "components", "physical", "blueprints", "network", "rules", "domains", "demands", "failures",
  "questions", "maintenance", "health", "campaigns", "recipe", "study",
];
// With a recipe, what a person adds comes after its steps, in a step of its own. These sections stay at the start.
const atStart = new Set(["units", "components", "vars", "study", "recipe", "blueprints", "imports"]);
const named = pair => String(pair.key?.value ?? pair.key);
const id = path => JSON.stringify(path.map(String));

export class Draft {
  constructor(text) {
    this.text = text;
    /** All changes so far as one, for an editor: applied together, they are one step of undo. */
    this.changes = null;
  }

  // The text and its tree ------------------------------------------------------------------------------------

  apply(from, to, insert) {
    const next = ChangeSet.of({ from, to, insert }, this.text.length);
    this.changes = this.changes ? this.changes.compose(next) : next;
    this.text = this.text.slice(0, from) + insert + this.text.slice(to);
  }

  get tree() {
    if (this.parsed?.text !== this.text) this.parsed = { text: this.text, tree: parseDocument(this.text) };
    return this.parsed.tree;
  }

  lineStart(at) { return this.text.lastIndexOf("\n", at - 1) + 1; }
  lineEnd(at) { const end = this.text.indexOf("\n", at); return end < 0 ? this.text.length : end; }
  lineOf(at) { return this.text.slice(0, at).split("\n").length; }
  trimmed(end) { while (/\s/.test(this.text[end - 1])) end -= 1; return end; }

  /** The end of the last line that a pair takes, with a comment after it. */
  pairEnd(pair) {
    const at = pair.value?.range ? pair.value.range[1] : pair.key.range[1];
    return this.lineEnd(at > 0 && this.text[at - 1] === "\n" ? at - 1 : at);
  }

  // Finding a value ------------------------------------------------------------------------------------------

  /** The steps of the recipe that hold sections of the model. A step that adds a file holds none. */
  get homes() {
    const steps = this.exact(["recipe"])?.value;
    if (!isSeq(steps)) return [];
    return steps.items.flatMap((step, i) => {
      const add = isMap(step) && named(step.items[0]) === "add" ? step.items[0].value : null;
      const file = isMap(add) && add.items.some(one => named(one) === "file");
      return isMap(step) && named(step.items[0]) === "add" && !file ? [["recipe", i, "add"]] : [];
    });
  }

  get stepped() { return isSeq(this.exact(["recipe"])?.value); }

  /** Where a path is in the file: at its start, or in the step of the recipe that adds this part. */
  home(path) {
    if (atStart.has(path[0]) || !this.stepped) return path;
    const all = [[], ...this.homes].map(home => [...home, ...path]);
    for (let n = path.length; n > 0; n -= 1) {
      const found = all.find(one => this.exact(one.slice(0, one.length - path.length + n)));
      if (found) return found;
    }
    return all.at(-1).length === path.length ? null : all.at(-1);
  }

  /** The key and the value at a place of the file, or null. */
  exact(path) {
    let map = this.tree.contents, found = null;
    for (const step of path) {
      if (isSeq(map) && map.items[step]) {
        map = map.items[step];
        found = { key: null, value: map };
        continue;
      }
      if (!isMap(map)) return null;
      found = map.items.find(one => named(one) === String(step)) ?? null;
      if (!found) return null;
      map = found.value;
    }
    return found;
  }

  pair(path) { return path.length ? this.exact(this.home(path) ?? path) : null; }

  /** The value at a path as plain data, or null. */
  value(path) {
    const node = path.length ? this.pair(path)?.value : this.tree.contents;
    return node?.toJSON?.() ?? null;
  }

  get rules() { return this.value(["rules"]) ?? []; }

  /** A section with what every step of the recipe adds to it. */
  section(name) {
    const homes = [[], ...this.homes].map(home => this.exact([...home, name])?.value?.toJSON?.());
    return Object.assign({}, ...homes.filter(one => one && typeof one === "object"));
  }

  // Writing a value ------------------------------------------------------------------------------------------

  /** Writes a value, given as plain data, at a path. */
  put(path, value) {
    path = this.settle(path);
    const old = this.exact(path), parent = path.slice(0, -1), last = path.at(-1), tight = this.tight(parent);
    if (old) this.replace(path, old, value, tight);
    else if (isSeq(this.exact(parent)?.value)) this.insert(parent, last, value);
    else this.add(parent, last, tight ? flow(value) : block(value, this.column(parent)).replace(/^ /, ""));
    this.unfold(path);
  }

  replace(path, { key, value: old }, value, tight) {
    const end = this.trimmed(old?.range?.[1] ?? key.range[1]);
    if (!key) {
      this.apply(old.range[0], end, tight ? flow(value) : item(value, this.column(path)));
      return;
    }
    const from = key.range[1], until = Math.max(from + 1, end);
    const next = `:${tight ? ` ${flow(value)}` : block(value, key.range[0] - this.lineStart(key.range[0]))}`;
    if (this.text.slice(from, until) !== next) this.apply(from, until, next);
  }

  /** Writes YAML text in place of the value at a path. A comment after the value stays. */
  set(path, text) {
    const pair = this.pair(path), old = pair?.value?.range;
    if (!pair) this.add(path.slice(0, -1), path.at(-1), text);
    else if (!old) this.apply(pair.key.range[1], pair.key.range[1] + 1, `: ${text}`);
    else if (this.text.slice(old[0], old[1]) !== text) this.apply(old[0], old[1], text);
  }

  /** Adds `key: text` as the last entry of the map at a path, and makes the maps on the way. */
  add(path, key, text) {
    if (!path.length) { this.addSection(key, text[0] === "\n" ? text : ` ${text}`); return; }
    path = this.settle([...path, key]).slice(0, -1);
    const entry = `${written(key)}:${text[0] === "\n" ? "" : " "}${text}`;
    const pair = this.exact(path), map = pair?.value;
    if (isMap(map) && map.items.length) {
      if (map.flow) {
        const at = this.trimmed(this.text.lastIndexOf("}", map.range[1] - 1));
        this.apply(at, at, `${this.text[at - 1] === "," ? "" : ","} ${entry}`);
        return;
      }
      const first = map.items[0].key.range[0], last = this.pairEnd(map.items.at(-1));
      this.apply(last, last, `\n${" ".repeat(first - this.lineStart(first))}${entry}`);
      return;
    }
    if (pair && isMap(map)) {  // {}
      const margin = pair.key ? this.text.slice(this.lineStart(pair.key.range[0]), pair.key.range[0]) : "?";
      if (/[{\n]/.test(text[0]) && !margin.replace(/- /g, "").trim()) {  // Each record gets a line of its own.
        this.apply(pair.key.range[1] + 1, map.range[1], `\n${margin.replace(/-/g, " ")}  ${entry}`);
      } else this.apply(map.range[0], map.range[1], `{${entry}}`);
      return;
    }
    const indent = " ".repeat(this.column(path));
    if (pair) {
      const end = pair.key.range[1] + 1, until = map?.range ? map.range[1] : end;
      this.apply(Math.min(end, until), Math.max(end, until), `\n${indent}${entry}`);
      return;
    }
    const parent = path.slice(0, -1), last = path.at(-1);
    if (this.tight(parent)) this.add(parent, last, `{${entry}}`);
    else if (path.length === 1) this.addSection(last, `\n${indent}${entry}`);
    else this.add(parent, last, `\n${indent}${entry}`);
  }

  /** Adds a section of the model in the usual order. `body` is the text after the colon. */
  addSection(name, body) {
    if (this.stepped && !atStart.has(name)) {
      this.put([name], parseDocument(`${name}:${body}`).toJS()[name]);
      return;
    }
    const top = this.tree.contents, sections = isMap(top) ? top.items : [];
    const before = sections.filter(one => order.indexOf(named(one)) < order.indexOf(name)).at(-1);
    if (before) {
      const at = this.pairEnd(before);
      this.apply(at, at, `\n${name}:${body}`);
      return;
    }
    const at = sections.length ? this.lineStart(sections[0].key.range[0]) : this.text.length;
    this.apply(at, at, `${at && this.text[at - 1] !== "\n" ? "\n" : ""}${name}:${body}\n`);
  }

  /** The place in the file for a new part of the model. A recipe gets a step for it after its other steps. */
  settle(path) {
    if (atStart.has(path[0]) || !this.stepped) return path;
    const steps = this.exact(["recipe"]).value.items.length, found = this.home(path);
    if (found && (found[0] !== "recipe" || this.exact(found.slice(0, 4)) || found[1] === steps - 1)) return found;
    this.insert(["recipe"], steps, { add: {} });
    return ["recipe", steps, "add", ...path];
  }

  /** The column where the keys of the map at a path stand, or would stand. */
  column(path) {
    const pair = path.length ? this.exact(path) : null, map = path.length ? pair?.value : this.tree.contents;
    const of = at => at - this.lineStart(at);
    if (isMap(map) && map.items.length && !map.flow) return of(map.items[0].key.range[0]);
    if (pair?.key) return of(pair.key.range[0]) + 2;
    if (pair) return of(pair.value.range[0]);
    return path.length ? this.column(path.slice(0, -1)) + 2 : 0;
  }

  /** Tells whether a new part of the model at this path has to fit on one line. */
  tight(path) {
    let near = path;
    while (near.length && !this.exact(near)) near = near.slice(0, -1);
    const map = near.length ? this.exact(near).value : null;
    return Boolean(map?.flow && map.items.length);
  }

  /** Gives a map that has outgrown its line a line for each key. */
  unfold(path) {
    for (let n = 1; n <= path.length; n += 1) {
      const pair = this.exact(path.slice(0, n)), node = pair?.value;
      if (!node) return;
      if (!node.flow || !node.items.length) continue;
      const [from, end] = node.range, start = this.lineStart(from), now = this.text.slice(from, end);
      if (this.lineEnd(end) - start <= 110 || now.includes("#") || now.includes("\n") && !isMap(node)) return;
      if (pair.key) {
        const column = pair.key.range[0] - this.lineStart(pair.key.range[0]);
        this.apply(pair.key.range[1] + 1, end, block(node.toJSON(), column));
      } else this.apply(from, end, item(node.toJSON(), from - start));
      return;
    }
  }

  // Lists ----------------------------------------------------------------------------------------------------

  /** Puts an entry in a list, before entry `at`. A list that is not there is made. */
  insert(path, at, value) {
    const list = this.pair(path)?.value;
    if (!isSeq(list) || !list.items.length) { this.put(path, [value]); return; }
    const next = list.items[at]?.range[0], end = this.trimmed(list.items.at(-1).range[1]);
    if (list.flow) {
      if (next !== undefined) this.apply(next, next, `${flow(value)}, `); else this.apply(end, end, `, ${flow(value)}`);
      return;
    }
    const start = list.items[0].range[0];
    const lead = this.text.slice(this.lineStart(start), start).replace(/[^\s-]/g, " ");
    const text = `${lead}${item(value, lead.length)}`;
    if (next !== undefined) this.apply(this.lineStart(next), this.lineStart(next), `${text}\n`);
    else this.apply(this.lineEnd(end), this.lineEnd(end), `\n${text}`);
  }

  addRule(rule) { this.insert(["rules"], this.rules.length, parseDocument(rule).toJS()); }

  /** Moves an entry of a list. Its text and comments stay as they are. */
  shift(path, from, to) {
    if (from === to) return;
    const list = this.pair(path).value;
    if (list.flow) {
      const all = this.value(path);
      all.splice(to, 0, ...all.splice(from, 1));
      this.put(path, all);
      return;
    }
    const span = ({ range }) =>
      [this.lineStart(range[0]), Math.min(this.text.length, this.lineEnd(this.trimmed(range[1])) + 1)];
    const [start, end] = span(list.items[from]), at = span(list.items[to])[to > from ? 1 : 0];
    let lines = this.text.slice(start, end);
    if (!lines.endsWith("\n")) lines += "\n";
    if (to > from) {
      this.apply(at, at, `${at && this.text[at - 1] !== "\n" ? "\n" : ""}${lines}`);
      this.apply(start, end, "");
    } else {
      this.apply(start, end, "");
      this.apply(at, at, lines);
    }
  }

  // Taking out -----------------------------------------------------------------------------------------------

  /** Removes an entry, and the maps and lists that it leaves empty. */
  remove(path) { this.takeOut([path]); }

  /** Removes a field, and keeps the record that had it even if that was its only field. */
  clear(path) { this.takeOut([path], [path.slice(0, -1)]); }

  /**
   * Removes many entries as one change. The maps and lists that they leave empty go too, except those at the
   * paths in `kept`, which become {}.
   */
  takeOut(paths, kept = []) {
    const at = path => this.home(path) ?? path, keeps = new Set(kept.map(path => id(at(path))));
    const inside = path => path.length ? this.exact(path)?.value : this.tree.contents;
    const names = node => isSeq(node) ? node.items.map((_, i) => String(i)) : node.items.map(named);
    const gone = new Map(), emptied = new Map(), left = paths.map(at).filter(path => this.exact(path));
    while (left.length) {
      const path = left.pop(), up = path.slice(0, -1);
      if (gone.has(id(path))) continue;
      gone.set(id(path), path);
      if (!up.length || !names(inside(up)).every(name => gone.has(id([...up, name])))) continue;
      if (keeps.has(id(up))) emptied.set(id(up), up); else left.push(up);
    }
    const covered = path => path.some((_, n) => {
      const above = id(path.slice(0, n));
      return n > 0 && (gone.has(above) || emptied.has(above));
    });
    const holders = new Map(), spots = [];
    for (const path of gone.values()) if (!covered(path)) holders.set(id(path.slice(0, -1)), path.slice(0, -1));
    for (const path of emptied.values()) if (!covered(path)) spots.push(this.emptied(this.exact(path)));
    for (const path of holders.values()) {
      const node = inside(path), out = names(node).map(name => gone.has(id([...path, name])));
      spots.push(...node.flow ? this.flowSpots(node, out) : this.lineSpots(node, out));
    }
    if (!spots.length) return;
    spots.sort((a, b) => a.from - b.from);
    const next = ChangeSet.of(spots, this.text.length);
    this.changes = this.changes ? this.changes.compose(next) : next;
    for (const { from, to, insert = "" } of spots.reverse()) {
      this.text = this.text.slice(0, from) + insert + this.text.slice(to);
    }
  }

  emptied({ key, value }) {
    const nothing = isSeq(value) ? "[]" : "{}";
    if (value.flow || !key) return { from: value.range[0], to: this.trimmed(value.range[1]), insert: nothing };
    const last = value.items.at(-1);
    return { from: key.range[1], to: this.pairEnd(last.key ? last : { value: last }), insert: `: ${nothing}` };
  }

  flowSpots({ items }, out) {
    const from = i => (items[i].key ?? items[i]).range[0];
    const end = i => this.trimmed((items[i].key ? items[i].value?.range ?? items[i].key.range : items[i].range)[1]);
    const spots = [];
    for (let i = 0; i < items.length; i += 1) {
      if (!out[i]) continue;
      let last = i;
      while (out[last + 1]) last += 1;
      if (last + 1 < items.length) spots.push({ from: from(i), to: from(last + 1) });
      else spots.push({ from: i ? end(i - 1) : from(0), to: end(last) });
      i = last;
    }
    return spots;
  }

  lineSpots(node, out) {
    const { items } = node, from = i => (items[i].key ?? items[i]).range[0], spots = [];
    const lead = this.text.slice(this.lineStart(from(0)), from(0));
    let i = 0;
    // The first entry can share its line with the dash of a list around it, which stays.
    if (out[0] && (isSeq(node) ? lead.trim() !== "-" : lead.trim())) {
      while (out[i]) i += 1;
      spots.push({ from: from(0), to: from(i) });
    }
    for (; i < items.length; i += 1) {
      if (!out[i]) continue;
      const end = items[i].key ? this.pairEnd(items[i]) : this.lineEnd(this.trimmed(items[i].range[1]));
      spots.push({ from: this.lineStart(from(i)), to: Math.min(this.text.length, end + 1) });
    }
    return spots;
  }
}

/** The name, or the name with the first number that is not taken. */
export function free(name, taken) {
  if (!taken.has(name)) return name;
  for (let count = 2; ; count += 1) if (!taken.has(`${name}-${count}`)) return `${name}-${count}`;
}

/** The lines that a change adds or alters, with the new parts marked. */
export function addedLines(draft) {
  if (!draft.changes) return [];
  const marks = [], lines = [];
  draft.changes.iterChanges((a, b, from, to) => { if (to > from) marks.push([from, to]); });
  let start = 0;
  draft.text.split("\n").forEach((text, index) => {
    const end = start + text.length;
    const parts = marks.map(([a, b]) => [Math.max(a, start) - start, Math.min(b, end) - start])
      .filter(([a, b]) => b > a);
    if (parts.length) lines.push({ number: index + 1, text, marks: parts });
    start = end + 1;
  });
  return lines;
}
