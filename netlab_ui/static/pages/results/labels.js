import { text } from "./text.js";

export const outcome = one => one.kind === "plan" ? text.study : text.ended[one.status];

/** When each result was saved. Use seconds and then file names to distinguish equal labels. */
export function savedAt(files) {
  function unique(say) {
    const said = files.map(say), keys = files.map((one, i) => JSON.stringify([one.model, outcome(one), said[i]])), times = new Map();
    for (const key of keys) times.set(key, (times.get(key) ?? 0) + 1);
    return said.map((one, i) => times.get(keys[i]) === 1 ? one : null);
  }
  const minutes = unique(one => text.time(one.changed)), seconds = unique(one => text.time(one.changed, true));
  return files.map((one, i) => minutes[i] ?? seconds[i] ?? `${text.time(one.changed, true)} · ${one.name}`);
}

/** The labels of saved runs, including whether the selected run used the inputs on disk. */
export function runLabels(files, current = null) {
  const at = savedAt(files);
  return files.map((one, i) => [one.name, one.name === current
    ? text.asCurrent(text.time(one.changed, false, false))
    : outcome(one) ? `${at[i]} · ${outcome(one)}` : at[i]]);
}
