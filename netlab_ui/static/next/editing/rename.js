// Gives a record another name everywhere in a model, where the file means this record and not only its letters.
import { base, readNames, uses } from "./names.js";
import { written } from "./yaml.js";

/**
 * Renames the record at `path` of the model: ["network", "nodes", "A"], ["questions", "lost"], or one that a
 * holder or a blueprint has.
 * Returns the lines that would rename something else too: a pattern that names this record and others together, or a
 * variable with several values that also stands for another thing. Then nothing is changed.
 */
export function renameRecord(draft, path, name) {
  const read = readNames(draft), record = read.record(path), spots = new Map(), shared = new Set();
  if (!record) return [];
  const share = node => shared.add(draft.lineOf(node.range[0]));
  // Two places can read one variable, whose value is written once.
  const mark = (node, old, offset, length) => {
    const [from] = node.range, to = from + draft.source(node).length;
    spots.set(from, { from, to, insert: written(old.slice(0, offset) + name + old.slice(offset + length)) });
  };
  const meant = ({ steps }) => steps.find(one => !one.any && one.records.has(record));
  /** Tells whether everything that reads the variable means this record by the value. */
  const alone = ({ node, use }) => uses(draft, use.value).every(place =>
    read.names.some(one => one.use === place && one.node === node && meant(one)?.records.size === 1));

  for (const place of record.places) mark(draft.exact(place).key, String(place.at(-1)), 0, base(String(place.at(-1))).length);
  for (const one of read.names) {
    const step = meant(one);
    if (!step) continue;
    if (step.records.size > 1) share(one.node);
    else if (!one.use || alone(one)) mark(one.node, one.address, step.offset, step.length);
    else if (one.sure) mark(one.use, one.address, step.offset, step.length);
    else share(one.use);
  }
  if (!shared.size) draft.applyAll([...spots.values()]);
  return [...shared];
}
