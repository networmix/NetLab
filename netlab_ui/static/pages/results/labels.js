import { text } from "./text.js";

export const outcome = one => one.kind === "plan" ? text.study : text.ended[one.status];

/** When each result was saved. Use seconds and then file names to distinguish equal labels. */
export function savedAt(files, { year = true, group = one => [one.model, outcome(one)] } = {}) {
  const time = (one, seconds = false) => text.time(one.changed, seconds, year);
  function unique(say) {
    const said = files.map(say), keys = files.map((one, i) => JSON.stringify([...group(one), said[i]])), times = new Map();
    for (const key of keys) times.set(key, (times.get(key) ?? 0) + 1);
    return said.map((one, i) => times.get(keys[i]) === 1 ? one : null);
  }
  const minutes = unique(one => time(one)), seconds = unique(one => time(one, true));
  return files.map((one, i) => minutes[i] ?? seconds[i] ?? `${time(one, true)} · ${one.name}`);
}

/** The labels of saved runs. Those of the model as it is now, by the digest `now` of its file, say so. */
export function runLabels(files, now = null) {
  const at = savedAt(files), near = savedAt(files, { year: false });
  return files.map((one, i) => [one.name, now !== null && one.model_sha256 === now
    ? text.asCurrent(near[i])
    : outcome(one) ? `${at[i]} · ${outcome(one)}` : at[i]]);
}

/** The model and local time shown for a dated record or its output folder. */
export function savedFileLabels(files, { stem = false } = {}) {
  const named = files.filter(one => one.model && Number.isFinite(one.changed));
  const model = one => {
    const name = one.model.split("/").at(-1);
    return stem ? name.replace(/\.(?:yaml|yml|json)$/i, "") : name;
  };
  const at = savedAt(named, { year: false, group: one => [model(one)] });
  return new Map(named.map((one, i) => [one.name, `${model(one)}, ${at[i]}`]));
}
