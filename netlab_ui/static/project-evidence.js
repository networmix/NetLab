import { element } from "./dom.js";

export function sameInputs(left, right) {
  return ["inputs", "libraries", "results"].every(role =>
    left[role].length === right[role].length && left[role].every((item, index) => {
      const other = right[role][index];
      return item.id === other.id && item.revision === other.revision;
    }));
}

export function recordKey(row) {
  return row?.id && row.record_revision && row.content_sha256
    ? JSON.stringify([row.id, row.record_revision, row.content_sha256]) : null;
}

function sourceHash(row, source) {
  if (!source?.sha256) return null;
  // A file with a study or a recipe is recorded as a study, a plain model as a model.
  const matches = (row.provenance?.input_files ?? [])
    .filter(file => (file.kind === "study" || file.kind === "model") && file.path === source.source);
  return matches.length === 1 ? matches[0].sha256 : null;
}

const unknownInputs = { inputs: "unknown", paths: "unknown" };

function compareOrdered(files, expected) {
  if ([...files, ...expected].some(file => !file.sha256)) return unknownInputs;
  if (files.length !== expected.length ||
    expected.some((file, index) => file.kind !== files[index].kind || file.input !== files[index].input)) {
    return { inputs: "different", paths: "unknown" };
  }
  return {
    inputs: expected.every((file, index) => file.sha256 === files[index].sha256) ? "match" : "different",
    paths: expected.every((file, index) => file.source === files[index].path) ? "match" : "different",
  };
}

function compareSteps(files, granted) {
  const grants = new Map(granted.map(file => [file.source, file.sha256]));
  if (files.some(file => file.sha256 && grants.get(file.path) && grants.get(file.path) !== file.sha256)) {
    return { inputs: "different", paths: "unknown" };
  }
  const used = new Set(files.map(file => file.path));
  return used.size === grants.size && files.every(file => file.sha256 && grants.get(file.path))
    ? { inputs: "match", paths: "match" } : unknownInputs;
}

function compareInputs(row, preview) {
  if (!preview || !row.provenance?.model?.sha256 || !row.provenance.input_files) return unknownInputs;
  const { build, input_files: files } = row.provenance;
  const auxiliary = [
    ...preview.libraries.map(file => ({ ...file, kind: "library" })),
    ...preview.results.map((file, input) => ({ ...file, kind: "results", input })),
  ];
  const study = files.some(file => file.kind === "study");
  if (!study && (build || preview.inputs.length || files.filter(file => file.kind === "model").length !== 1)) return unknownInputs;
  const recorded = compareOrdered(files, [{ ...preview.source, kind: study ? "study" : "model" }, ...auxiliary]);
  const steps = compareSteps(build?.input_files ?? [], preview.inputs);
  const combine = (a, b) => a === "different" || b === "different" ? "different"
    : a === "match" && b === "match" ? "match" : "unknown";
  return { inputs: combine(steps.inputs, recorded.inputs), paths: combine(steps.paths, recorded.paths) };
}

export function recordRelationship(row, evidence) {
  if (!recordKey(row) || !evidence) return null;
  const { saved, preview, dirty } = evidence;
  const source = preview?.source ?? (!dirty ? saved : null);
  const knownSource = sourceHash(row, source);
  const savedHash = sourceHash(row, saved);
  const documentHash = row.provenance?.model?.sha256;
  // Rows of one study build different models, so only the previewed row can be compared by its document.
  const otherRow = Boolean(preview?.row && row.row !== preview.row);
  const document = !otherRow && preview?.document_sha256 && documentHash
    ? preview.document_sha256 === documentHash ? "match" : "different" : "unknown";
  const { inputs, paths } = compareInputs(row, preview);
  const sourceChanged = knownSource && knownSource !== source.sha256;
  const state = sourceChanged || inputs === "different" || document === "different"
    ? "different" : inputs === "match" && (document === "match" || otherRow) ? "match" : "unknown";
  const messages = [];
  if (!preview && dirty && savedHash && savedHash !== saved.sha256) {
    messages.push("The run also used different bytes from the saved source.");
  }
  if (knownSource) messages.push(sourceChanged ? "Source bytes differ." : "Source bytes match.");
  messages.push(inputs === "match" ? "Recorded inputs match by role." : inputs === "different" ? "Recorded input bytes or roles differ."
    : "Input agreement by role is unknown.");
  if (paths === "different") messages.push("Recorded input paths differ.");
  messages.push(otherRow ? `The preview shows row ${preview.row} of the study.` : document === "match" ? "The built model document matches."
    : document === "different" ? "The built model document differs." : "Model document agreement is unknown.");
  const difference = document === "different" ? sourceChanged || inputs === "different"
    ? "Different model and inputs" : "Different model document" : "Different source or inputs";
  return { state, inputs, paths, document, difference, text: messages.join(" ") };
}

export function recordNotice() {
  return element("div", { class: "record-relationship", hidden: "" },
    element("p", { role: "status", "aria-label": "Run provenance" }),
    element("details", {}, element("summary", {}, "Details"), element("div", {})));
}

export function showRecordNotice(notice, row, evidence, fileName) {
  const relationship = recordRelationship(row, evidence);
  notice.hidden = !recordKey(row);
  const status = notice.querySelector("p");
  status.dataset.relationship = relationship?.state ?? "";
  status.dataset.inputs = relationship?.inputs ?? "";
  status.dataset.paths = relationship?.paths ?? "";
  status.dataset.document = relationship?.document ?? "";
  status.dataset.recordId = row?.id ?? "";
  status.dataset.recordRevision = row?.record_revision ?? "";
  status.dataset.contentSha256 = row?.content_sha256 ?? "";
  if (notice.hidden) return;
  const name = fileName ?? row.name ?? row.row;
  const label = relationship?.state === "different" ? relationship.difference
    : relationship?.state === "unknown" ? "Source relationship unknown"
    : relationship?.paths === "different" ? "Different input paths" : "";
  const text = label ? `Run ${name} · ${label}` : `Run: ${name}`;
  if (status.textContent !== text) status.textContent = text;
  const details = notice.querySelector("details");
  const conditions = Object.entries(row.coordinates ?? {}).map(([key, { value }]) => `${key} = ${String(value)}`);
  const { names, timeout, workers } = row.settings ?? {};
  const detail = [
    relationship?.text,
    Array.isArray(names) && names.length ? `Selected questions: ${names.join(", ")}.` : "",
    conditions.length ? `Run coordinates: ${conditions.join(", ")}.` : "",
    timeout != null ? `Solve deadline: ${timeout} s.` : "",
    workers != null ? `Workers: ${workers}.` : "",
    `Record digest: ${row.content_sha256}.`,
  ].filter(Boolean).join(" ");
  if (details.lastElementChild.textContent !== detail) details.lastElementChild.textContent = detail;
}
