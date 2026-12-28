import { loadFields } from "../../editing/schema.js";
import { recordedDifference } from "../../editing/source-labels.js";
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
export function runLabels(files, now = null, differences = new Map()) {
  const at = savedAt(files), near = savedAt(files, { year: false });
  return files.map((one, i) => [one.name, now !== null && one.model_sha256 === now && !differences.has(one.id)
    ? text.asCurrent(near[i])
    : withDifference([at[i], outcome(one)].filter(Boolean).join(" · "), one, differences)]);
}

/** The model and local time shown for a dated record or its output folder. */
export function savedFileLabels(files, { stem = false, differences = new Map() } = {}) {
  const named = files.filter(one => one.model && Number.isFinite(one.changed));
  const model = one => {
    const name = one.model.split("/").at(-1);
    return stem ? name.replace(/\.(?:yaml|yml|json)$/i, "") : name;
  };
  const at = savedAt(named, { year: false, group: one => [model(one)] });
  return new Map(named.map((one, i) => [one.name, withDifference(`${model(one)}, ${at[i]}`, one, differences)]));
}

export function withDifference(label, file, differences) {
  const change = differences.get(file.id);
  return change ? `${change} · ${label}` : label;
}

export async function savedDifferences(visit, files) {
  const ids = files.filter(one => one.id && one.model && one.model_sha256).map(one => one.id);
  if (!ids.length) return new Map();
  try {
    const [{ differences }, schema] = await Promise.all([
      visit.request("/screens/model-differences", { ids }),
      loadFields().catch(() => null),
    ]);
    return new Map(Object.entries(differences).map(([id, { count, changes, compared_model, inputs = [], input_count = 0 }]) => {
      const shown = changes.map(change => recordedDifference(schema, change));
      const remaining = count + input_count - shown.length - Math.min(inputs.length, Math.max(0, 3 - shown.length));
      shown.push(...inputs.slice(0, Math.max(0, 3 - shown.length)).map(input =>
        `${input.name} ${input.available ? "changed" : "unavailable"}`));
      if (remaining > 0) shown.push(`and ${remaining} more`);
      return [id, shown.join(" · ") || (compared_model ? "Same model values" : "")];
    }));
  } catch (error) {
    if (error.name === "AbortError") throw error;
    return new Map();
  }
}

/** Read labels independently of the view that lists the saved files. */
export function nameSavedFiles(visit, files, draw) {
  savedDifferences(visit, files).then(differences => {
    if (differences.size && !visit.signal.aborted) draw(differences);
  }).catch(() => {});
}

/**
 * Update the names beside the existing view, also after the frame reads a new on-disk revision. `standing` are the names
 * of the same files that the view has already.
 */
export function watchRunLabels(visit, files, draw, standing = null) {
  let marked = null, checked = null, differences = new Map(), serial = 0, painted = standing && JSON.stringify(standing);
  function paint() {
    const labels = runLabels(files, marked, differences), said = JSON.stringify(labels);
    if (said === painted) return;
    painted = said;
    draw(labels);
  }
  async function read() {
    const reading = ++serial;
    try {
      const found = await savedDifferences(visit, files);
      if (reading === serial && !visit.signal.aborted) {
        differences = found;
        paint();
      }
    } catch (error) {
      if (error.name !== "AbortError") throw error;
    }
  }
  visit.modelRead = (now, changes) => {
    const model = now(files), inputs = JSON.stringify(changes);
    if (model === marked && inputs === checked) return;
    marked = model;
    checked = inputs;
    differences = new Map();
    paint();
    void read();
  };
  if (!standing) paint();
  void read();
}
