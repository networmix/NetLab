// A model's text that changes the way a person would change it: a few characters in the right place, and
// comments, order, line breaks and the way each value is written stay. This module knows YAML and the sections of a
// model, and no screen.
//
// A path leads to a value: ["network", "nodes", "A", "asn"], with a number for an entry of a list. A section
// that a step of the recipe adds has the same path as one at the start of the file.
import { ChangeSet, EditorState, isMap, isSeq, parseDocument } from "../editor-deps.js";
import { block, equal, flow, item, written } from "./yaml.js";

const order = [
  "units", "vars", "components", "physical", "blueprints", "network", "rules", "domains", "demands", "failures",
  "questions", "maintenance", "health", "campaigns", "recipe", "study",
];
// With a recipe, what a person adds comes after its steps, in a step of its own. These sections stay at the start.
const atStart = new Set(["units", "components", "vars", "study", "recipe", "blueprints", "imports"]);
const named = pair => String(pair.key?.value ?? pair.key);
const id = path => JSON.stringify(path.map(String));

export class Draft {
  /** The text of a file. In `text` and `changes` every line break is one character, as in an editor. */
  constructor(file) {
    this.origin = file;
    this.text = file.replace(/\r\n?/g, "\n");
    /** All changes so far as one, for an editor: applied together, they are one step of undo. */
    this.changes = null;
  }

  /** The text as the file has it. Each line keeps its line break, and a new line has that of the first one. */
  get file() {
    if (!this.origin.includes("\r")) return this.text;
    const breaks = [...this.origin.matchAll(/\r\n?|\n/g)], wide = [];
    for (const { 0: one, index } of breaks) if (one.length > 1) wide.push(index - wide.length);
    const at = place => place + wide.filter(one => one < place).length, parts = [];
    let done = 0;
    this.changes?.iterChanges((from, to, start, end, added) => {
      parts.push(this.origin.slice(at(done), at(from)), added.toString().replaceAll("\n", breaks[0][0]));
      done = to;
    }, true);
    return parts.join("") + this.origin.slice(at(done));
  }

  // The text and its tree ------------------------------------------------------------------------------------

  apply(from, to, insert) { this.applyAll([{ from, to, insert }]); }

  /** Makes several changes as one. Their places are those of the text before them. */
  applyAll(spots) {
    if (!spots.length) return;
    spots.sort((a, b) => a.from - b.from);
    const next = ChangeSet.of(spots, this.text.length);
    this.changes = this.changes ? this.changes.compose(next) : next;
    for (const { from, to, insert = "" } of spots.toReversed()) {
      this.text = this.text.slice(0, from) + insert + this.text.slice(to);
    }
    return next;
  }

  get tree() {
    if (this.parsed?.text !== this.text) this.parsed = { text: this.text, tree: parseDocument(this.text) };
    return this.parsed.tree;
  }

  lineStart(at) { return this.text.lastIndexOf("\n", at - 1) + 1; }
  lineEnd(at) { const end = this.text.indexOf("\n", at); return end < 0 ? this.text.length : end; }
  lineOf(at) { return this.text.slice(0, at).split("\n").length; }
  trimmed(end) { while (/\s/.test(this.text[end - 1])) end -= 1; return end; }
  /** A value as the file writes it. */
  source({ range }) { return this.text.slice(range[0], this.trimmed(range[1])); }
  /** A value as the file writes it, on one line. */
  inline(node) {
    if (isSeq(node)) return `[${node.items.map(one => this.inline(one)).join(", ")}]`;
    if (isMap(node)) return `{${node.items.map(one => `${this.source(one.key)}: ${this.inline(one.value)}`).join(", ")}}`;
    if (!node) return "null";
    const said = this.source(node);
    return said.includes("\n") || /^[|>]/.test(said) ? flow(node.toJSON()) : said || "null";
  }

  /** The end of the last line that a pair takes, with a comment after it. */
  pairEnd(pair) {
    const at = pair.value?.range ? pair.value.range[1] : pair.key.range[1];
    return this.lineEnd(at > 0 && this.text[at - 1] === "\n" ? at - 1 : at);
  }

  /** Adds lines after an entry and keeps the line break that already ends it. */
  afterLine(end, lines) {
    if (this.text[end] === "\n") this.apply(end + 1, end + 1, `${lines}\n`);
    else this.apply(end, end, `\n${lines}`);
  }

  /** The lines directly above a block entry that are indented like its key. */
  entryStart(key) {
    const at = key.range[0], start = this.lineStart(at), indent = this.text.slice(start, at);
    if (indent.trim()) return start;
    let first = start;
    while (first > 0) {
      const previous = this.lineStart(first - 1);
      if (!this.text.startsWith(indent + "#", previous)) break;
      first = previous;
    }
    return first;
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

  // Only what differs is written, so a part that stays keeps its comments and the way its numbers are written.
  replace(path, { key, value: old }, value, tight) {
    const was = old?.toJSON?.() ?? null, filled = one => one && typeof one === "object" && Object.keys(one).length;
    if (old && equal(was, value)) return;
    if (isMap(old) && filled(was) && filled(value) && !Array.isArray(value)) {
      for (const [name, one] of Object.entries(value)) this.put([...path, name], one);
      this.takeOut(Object.keys(was).filter(name => !(name in value)).map(name => [...path, name]));
      return;
    }
    if (isSeq(old) && filled(was) && Array.isArray(value) && value.length) { this.replaceList(path, was, value); return; }
    const said = old?.range && this.source(old);
    if (!key) {
      this.apply(old.range[0], this.trimmed(old.range[1]), tight ? flow(value) : item(value, this.column(path)));
      return;
    }
    const from = key.range[1], next = tight ? ` ${flow(value)}` : block(value, key.range[0] - this.lineStart(key.range[0]));
    const beside = said && !next.includes("\n") && !this.text.slice(from, old.range[0]).includes("\n");
    if (beside) this.apply(old.range[0], old.range[0] + said.length, next.slice(1));
    else this.apply(from, Math.max(from + 1, this.trimmed(old?.range?.[1] ?? from)), `:${next}`);
  }

  replaceList(path, was, value) {
    let same = 0, after = 0;
    const shared = Math.min(was.length, value.length);
    while (same < shared && equal(was[same], value[same])) same += 1;
    while (after < shared - same && equal(was.at(-1 - after), value.at(-1 - after))) after += 1;
    const old = was.length - after, next = value.length - after;
    for (let i = same; i < Math.min(old, next); i += 1) this.put([...path, i], value[i]);
    for (let i = old; i < next; i += 1) this.insert(path, i, value[i]);
    this.takeOut(Array.from({ length: Math.max(0, old - next) }, (_, i) => [...path, next + i]));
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
      this.afterLine(last, `${" ".repeat(first - this.lineStart(first))}${entry}`);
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
      this.afterLine(at, `${name}:${body}`);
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

  /** Gives a record that has outgrown its line a line for each key. A record beside it on the line keeps it as it is. */
  unfold(path) {
    const home = path[0] === "recipe" && path[2] === "add" ? 3 : 0, name = path[home];
    const depth = home + (name === "network" || name === "study" ? 3 : 2);
    if (path.length < depth || this.tight(path.slice(0, depth - 1))) return;
    for (let n = depth; n <= path.length; n += 1) {
      const pair = this.exact(path.slice(0, n)), node = pair?.value;
      if (!isMap(node) && !isSeq(node) || !node.items.length) return;
      if (!node.flow) continue;
      const [from, end] = node.range, start = this.lineStart(from), now = this.text.slice(from, end), spots = [];
      if (this.lineEnd(end) - start <= 110 || /[#\n]/.test(now)) return;
      if (pair.key) this.spread(node, pair.key.range[1] + 1, pair.key.range[0] - this.lineStart(pair.key.range[0]), spots);
      else if (isMap(node)) this.spread(node, from, from - start - 2, spots, "");
      this.applyAll(spots);
      return;
    }
  }

  // The line breaks that take the place of braces and commas. What stands between them stays as it is written.
  spread(node, from, column, spots, lead = `\n${" ".repeat(column + 2)}`) {
    const maps = isMap(node), next = `\n${" ".repeat(column + 2)}`;
    if (!maps && !node.items.every(isMap)) return;
    let end = from;
    node.items.forEach((one, i) => {
      const start = (one.key ?? one).range[0], value = maps ? one.value : one;
      spots.push({ from: end, to: start, insert: `${i ? next : lead}${maps ? "" : "- "}` });
      end = value?.range ? this.trimmed(value.range[1]) : one.key.range[1] + 1;
      const long = value?.flow && value.items.length && end - start + column + 2 >= 90;
      if (!long) return;
      const before = spots.length;
      if (maps) this.spread(value, one.key.range[1] + 1, column + 2, spots);
      else this.spread(value, start, column + 2, spots, "");
      if (spots.length > before) end = value.range[1];
    });
    spots.push({ from: end, to: node.range[1] });
  }

  // Lists ----------------------------------------------------------------------------------------------------

  /** Puts an entry in a list, before entry `at`. A list that is not there is made. */
  insert(path, at, value) {
    const list = this.pair(path)?.value;
    if (!isSeq(list) && path.length === 1 && !this.stepped) {  // Every step and every rule has lines of its own.
      this.addSection(path[0], `\n  - ${item(value, 4)}`);
      return;
    }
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

  /** Adds a rule that sees all parts of the model. In a recipe that is a rule of its last step. */
  addLastRule(rule) {
    if (!this.stepped) { this.addRule(rule); return; }
    const last = this.value(["recipe"]).length - 1, home = this.homes.find(([, step]) => step === last), said = parseDocument(rule).toJS();
    if (home) this.insert([...home, "rules"], this.value([...home, "rules"])?.length ?? 0, said);
    else this.insert(["recipe"], last + 1, { add: { rules: [said] } });
  }

  /** Moves an entry of a list. Its text and comments stay as they are. */
  shift(path, from, to) {
    if (from === to) return;
    const list = this.pair(path).value;
    if (list.flow) {
      const all = list.items.map(one => this.source(one)), spans = list.items.map(({ range }) => range);
      all.splice(to, 0, ...all.splice(from, 1));
      this.applyAll(spans.map(([start, end], i) => ({ from: start, to: this.trimmed(end), insert: all[i] })));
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
  takeOut(paths, kept = [], { withComments = false } = {}) {
    const at = path => this.home(path) ?? path, keeps = new Set(kept.map(path => id(at(path))));
    const inside = path => path.length ? this.exact(path)?.value : this.tree.contents;
    const names = node => isSeq(node) ? node.items.map((_, i) => String(i)) : node.items.map(named);
    const gone = new Map(), emptied = new Map(), left = paths.map(at).filter(path => this.exact(path));
    const moved = new Set(withComments ? left.map(id) : []);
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
    for (const path of emptied.values()) if (!covered(path)) {
      const pair = this.exact(path), node = pair.value, entries = names(node), comments = entries.map(name => moved.has(id([...path, name])));
      if (!node.flow && comments.every(Boolean)) {
        const afterColon = pair.key.range[1] + 1;
        spots.push({ from: afterColon, to: afterColon, insert: " {}" }, ...this.lineSpots(node, comments, comments));
      } else spots.push(this.emptied(pair));
    }
    for (const path of holders.values()) {
      const node = inside(path), entries = names(node), out = entries.map(name => gone.has(id([...path, name])));
      spots.push(...node.flow ? this.flowSpots(node, out) : this.lineSpots(node, out, entries.map(name => moved.has(id([...path, name])))));
    }
    return this.applyAll(spots);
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

  lineSpots(node, out, comments) {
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
      const start = comments[i] && items[i].key ? this.entryStart(items[i].key) : this.lineStart(from(i));
      spots.push({ from: start, to: Math.min(this.text.length, end + 1) });
    }
    return spots;
  }
}

/** The name, or the name with the first number that is not taken. */
export function free(name, taken) {
  if (!taken.has(name)) return name;
  for (let count = 2; ; count += 1) if (!taken.has(`${name}-${count}`)) return `${name}-${count}`;
}

/**
 * The lines that make one text of another, in the order of the new one: { number, text, added }. The number is that of
 * the line in the text that has it. Texts that differ in more than `most` lines give all lines between the first and
 * the last difference.
 */
export function changedLines(before, after, most = 500) {
  const old = before.replace(/\r\n?/g, "\n").split("\n"), now = after.replace(/\r\n?/g, "\n").split("\n");
  let start = 0, end = 0;
  while (start < Math.min(old.length, now.length) && old[start] === now[start]) start += 1;
  while (end < Math.min(old.length, now.length) - start && old.at(-1 - end) === now.at(-1 - end)) end += 1;
  const n = old.length - start - end, m = now.length - start - end;
  const gone = x => ({ number: start + x + 1, text: old[start + x], added: false }), come = y => ({ number: start + y + 1, text: now[start + y], added: true });
  // The shortest edit by Myers: `far` has the furthest old line on each diagonal, and `steps` what it was before each edit.
  const far = new Map([[1, 0]]), steps = [];
  for (let d = 0; d <= Math.min(n + m, most); d += 1) {
    steps.push(new Map(far));
    for (let k = -d; k <= d; k += 2) {
      let x = k === -d || k !== d && far.get(k - 1) < far.get(k + 1) ? far.get(k + 1) : far.get(k - 1) + 1;
      while (x < n && x - k < m && old[start + x] === now[start + x - k]) x += 1;
      far.set(k, x);
      if (x < n || x - k < m) continue;
      const lines = [];
      for (let [at, line] = [k, x], edit = d; edit > 0; edit -= 1) {
        const known = steps[edit], down = at === -edit || at !== edit && known.get(at - 1) < known.get(at + 1);
        at += down ? 1 : -1;
        line = known.get(at);
        lines.push(down ? come(line - at) : gone(line));
      }
      return lines.reverse();
    }
  }
  return [...Array.from({ length: n }, (_, x) => gone(x)), ...Array.from({ length: m }, (_, y) => come(y))];
}

/** The new text on each line that the draft writes, with the columns it adds or replaces. */
export function addedLines(draft) {
  if (!draft.changes) return [];
  const before = draft.origin.replace(/\r\n?/g, "\n"), after = EditorState.create({ doc: draft.text }).doc;
  const lines = new Map();
  draft.changes.iterChanges((from, to, start, end) => {
    const writtenFrom = start, writtenTo = end;
    while (from < to && start < end && before[from] === draft.text[start]) { from += 1; start += 1; }
    while (from < to && start < end && before[to - 1] === draft.text[end - 1]) { to -= 1; end -= 1; }
    // A replacement may only shorten the old text. In that case mark the whole new value.
    if (start === end && from < to) { start = writtenFrom; end = writtenTo; }
    while (start < end) {
      const line = after.lineAt(start), stop = Math.min(end, line.to);
      if (stop > start) {
        if (!lines.has(line.number)) lines.set(line.number, { number: line.number, text: line.text, added: true, ranges: [] });
        lines.get(line.number).ranges.push([start - line.from, stop - line.from]);
      }
      start = stop + 1;
    }
  }, true);
  return [...lines.values()];
}
