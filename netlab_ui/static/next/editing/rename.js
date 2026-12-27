// Gives a record another name everywhere in a model, where the file means this record and not only its letters.
import { base, readNames } from "./names.js";
import { written } from "./yaml.js";

/**
 * Renames the record at `path` of the model: ["network", "nodes", "A"], ["questions", "lost"], or one that a
 * holder or a blueprint has.
 * Returns the lines where one pattern names this record and others together: there nothing is changed.
 */
export function renameRecord(draft, path, name) {
  const read = readNames(draft), record = read.record(path), spots = [], mixed = new Set();
  if (!record) return [];
  const mark = (node, offset, length) => {
    const [from, to] = node.range, old = String(node.value);
    spots.push([from, to, written(old.slice(0, offset) + name + old.slice(offset + length))]);
  };
  for (const place of record.places) mark(draft.exact(place).key, 0, base(String(place.at(-1))).length);
  for (const { node, steps } of read.names) {
    const step = steps.find(one => !one.any && one.records.has(record));
    if (!step) continue;
    if (step.records.size > 1) mixed.add(draft.lineOf(node.range[0])); else mark(node, step.offset, step.length);
  }
  if (mixed.size) return [...mixed];
  // Two places can read one variable, whose value is written once.
  const once = new Map(spots.map(spot => [spot[0], spot]));
  for (const [from, to, next] of [...once.values()].sort((a, b) => b[0] - a[0])) draft.apply(from, to, next);
  return [];
}
