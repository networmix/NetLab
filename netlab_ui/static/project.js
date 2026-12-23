import { element, issueDetails } from "./dom.js";
import { missingSimulation } from "./focus.js";
import { auxiliaryPayload, createEditor } from "./project-editor.js";
import { recordKey, recordNotice, sameInputs, showRecordNotice } from "./project-evidence.js";

const active = job => job?.status === "running" || job?.status === "cancelling";
const readable = value => String(value ?? "Unavailable").replaceAll("_", " ");
const tones = new Map([
  ...["violated", "refused", "failed", "timeout"].map(value => [value, "danger"]),
  ...["completed", "held"].map(value => [value, "good"]),
  ...["running", "started"].map(value => [value, "active"]),
  ...["cancelling", "cancelled", "not_answered", "partial"].map(value => [value, "caution"]),
]);
const tone = value => tones.get(value);

function button(label, action, style = "") {
  const node = element("button", { class: ["action", style].filter(Boolean).join(" "), type: "button" }, label);
  node.addEventListener("click", action);
  return node;
}

function heading(label, id) {
  return element("h2", { id, tabindex: "-1" }, label);
}

function field(label, control) {
  return element("label", { class: "project-field" }, element("span", { class: "field-label" }, label), control);
}

function pathControl(label, context) {
  const input = element("input", { type: "text", spellcheck: "false" });
  input.readOnly = true;
  input.addEventListener("focus", () => input.select());
  const copy = button("Copy", async () => {
    try {
      await navigator.clipboard.writeText(input.value);
      if (!context.signal.aborted) context.status("Path copied");
    } catch {
      if (context.signal.aborted) return;
      input.focus();
      input.select();
      context.status("Path selected. Press Ctrl+C or Command+C to copy.");
    }
  });
  copy.setAttribute("aria-label", `Copy ${label.toLowerCase()}`);
  const node = element("div", { class: "project-path" }, field(label, input), copy);
  return {
    node,
    set(value = "") {
      if (input.value !== value) {
        input.value = value;
        input.title = value;
      }
      node.hidden = !value;
    },
  };
}

function statusMark(value, label = readable(value)) {
  return element("span", { class: "project-status-mark", "data-tone": tone(value) }, label);
}

function checked(label, value, change) {
  const input = element("input", { type: "checkbox" });
  input.checked = value;
  input.addEventListener("change", () => change(input.checked));
  return element("label", { class: "project-check" }, input, element("span", {}, label));
}

function details(label, ...contents) {
  return element("details", {}, element("summary", {}, label), ...contents);
}

function errorMessage(error) {
  return [element("p", {}, error.message), issueDetails(error.issues)];
}

function coordinateValue({ type, value }) {
  if (type === "str") return JSON.stringify(value);
  return Object.is(value, -0) ? "-0" : String(value);
}

function coordinateKey(name, coordinate) {
  return JSON.stringify([name, coordinate.type, coordinateValue(coordinate)]);
}

function coordinateLabel(name, coordinate) {
  return `${name} = ${coordinateValue(coordinate)} (${coordinate.type})`;
}

function coordinatesEditor(row, changed) {
  const entries = element("div", {});

  function coordinate(entry) {
    const name = element("input", { type: "text" });
    name.value = entry.name;
    name.addEventListener("input", () => { entry.name = name.value; changed(); });
    const kind = element("select", {}, ...[
      ["str", "Text"], ["int", "Integer"], ["float", "Float"], ["bool", "Boolean"], ["null", "Null"],
    ].map(([value, label]) => element("option", { value }, label)));
    kind.value = entry.type;
    const valueField = element("div", {});
    const item = element("div", { class: "project-coordinate" },
      field("Coordinate", name), field("Type", kind), valueField,
      button("Remove", () => {
        row.coordinates.splice(row.coordinates.indexOf(entry), 1);
        item.remove();
        add.focus();
        changed();
      }));

    function drawValue() {
      if (entry.type === "null") {
        valueField.replaceChildren();
        return;
      }
      const value = entry.type === "bool" ? element("select", {},
        element("option", { value: "false" }, "False"), element("option", { value: "true" }, "True"))
        : element("input", { type: "text", inputmode: ["int", "float"].includes(entry.type) ? "decimal" : null });
      value.value = entry.value;
      value.addEventListener("input", () => { entry.value = value.value; });
      valueField.replaceChildren(field("Value", value));
    }

    kind.addEventListener("change", () => {
      entry.type = kind.value;
      entry.value = entry.type === "bool" ? "false" : "";
      drawValue();
    });
    drawValue();
    entries.append(item);
    return name;
  }

  const add = button("Add coordinate", () => {
    const entry = { name: "", type: "str", value: "" };
    row.coordinates.push(entry);
    coordinate(entry).focus();
    changed();
  });
  for (const entry of row.coordinates) coordinate(entry);
  return details("Coordinates", entries, add);
}

function rowCoordinates(entries) {
  return Object.fromEntries(entries.map(({ name, type, value }) => [name, {
    type,
    value: type === "null" ? null : type === "bool" ? value === "true" : value,
  }]));
}

function deadline(value) {
  return value.trim() ? Number(value) : null;
}

function exceedsDeadline(value, maximum) {
  const seconds = deadline(value);
  return Number.isFinite(seconds) && Number.isFinite(maximum) && seconds > maximum;
}

function deadlineField(label, control, hint) {
  control.setAttribute("aria-describedby", hint.id);
  return element("div", { class: "project-deadline" }, field(label, control), hint);
}

function showDeadlineLimit(hint, maximum) {
  hint.hidden = !Number.isFinite(maximum);
  const text = hint.hidden ? "" : `Up to ${maximum} s`;
  if (hint.textContent !== text) hint.textContent = text;
}

function provenanceInputs(label, files) {
  if (!files.length) return "";
  return element("div", {},
    element("p", { class: "field-label" }, label),
    element("ul", { class: "project-evidence" }, ...files.map(file => element("li", {},
      element("strong", {}, file.kind, file.parameter ? ` · ${file.parameter}` : ""),
      element("span", {}, file.path), element("code", {}, file.sha256)))));
}

function provenanceDetails(row) {
  const evidence = row.provenance;
  const tables = evidence?.tables ?? [];
  const build = evidence?.build;
  return details("Evidence",
    element("dl", { class: "project-facts" },
      element("dt", {}, "Record digest"),
      element("dd", { class: "value" }, row.content_sha256 ?? "Unavailable"),
      element("dt", {}, "Record revision"),
      element("dd", { class: "value" }, row.record_revision ?? "Unavailable"),
      element("dt", {}, "Reuse"),
      element("dd", { class: "value" }, row.reuse_key ?? row.reuse_refusal ?? "Unavailable")),
    provenanceInputs("Solve inputs", evidence?.input_files ?? []),
    provenanceInputs("Build inputs", build?.input_files ?? []),
    tables.length ? element("ul", { class: "project-evidence" }, ...tables.map(table => element("li", {},
      element("strong", {}, table.name), element("span", {}, table.input ?? ""),
      table.content_sha256 ? element("code", {}, table.content_sha256) : ""))) : "",
    build ? element("div", { class: "project-evidence" },
      element("p", {}, ["Build", build.source, build.status, build.step].filter(Boolean).join(" · ")),
      ...(build.steps ?? []).map(step => element("p", { class: "value" }, step.name))) : "",
    row.reason ? element("p", {}, row.reason) : "",
    issueDetails(row.issues));
}

function refreshOptions(select, label, entries) {
  const current = select.value;
  select.replaceChildren(element("option", { value: "" }, label),
    ...Array.from(entries, ([value, name]) => element("option", { value }, name)));
  select.value = entries.has(current) ? current : "";
}

export function mount(root, context) {
  root.classList.add("project-view");

  const files = element("div", { class: "project-file-list" });
  const location = pathControl("Project path", context);
  const locationDetails = details("Project location", location.node,
    element("p", { class: "project-muted" }, "To open your own project, run ",
      element("code", {}, "netlab ui PROJECT"), ". Pass a directory to edit models and select inputs within it, or a single file to open just that file."));
  locationDetails.className = "project-location-details";
  const batchColumn = element("div", { class: "project-files-heading" },
    element("span", {}, "Name"), element("span", {}, "Batch"));
  const examples = element("select", {}, element("option", { value: "" }, "Choose an example"));
  const openExample = button("Open example", () => {
    if (examples.value) openEntry({ example: examples.value });
  });
  openExample.disabled = true;
  examples.addEventListener("change", updateRun);
  const newModel = button("New model", () => {
    if (!editor.busy && editor.leave()) {
      followDemo = false;
      fileDisclosure.open = false;
      editor.open({ kind: "model", text: "" });
    }
  });
  const refreshList = button("Refresh files", refreshFiles);
  const newModelHint = element("p", { class: "project-muted", hidden: true },
    "Launch NetLab with a writable project folder to create a model.");
  const problem = element("div", { class: "project-error", role: "alert", hidden: true });
  const folderDepthNotice = element("p", { class: "project-muted", hidden: true });
  let openingRead;
  const cancelOpening = button("Cancel opening", () => openingRead?.abort());
  cancelOpening.hidden = true;
  context.footer.append(cancelOpening);
  const sidebar = element("aside", { class: "project-sidebar", "aria-label": "Files" },
    locationDetails, element("div", { class: "project-actions" }, newModel, refreshList), newModelHint, batchColumn, files,
    folderDepthNotice,
    field("Examples", examples), openExample, problem);
  const fileDisclosure = details("Project files", sidebar);
  fileDisclosure.className = "project-files-disclosure";
  fileDisclosure.open = true;
  const fileSummary = fileDisclosure.querySelector("summary");
  // Over an open source the list closes with Escape and returns focus to its summary.
  fileDisclosure.addEventListener("keydown", event => {
    if (event.key !== "Escape" || !fileDisclosure.open || !editor.source) return;
    fileDisclosure.open = false;
    fileSummary.focus();
  });

  const stateFilter = element("select", {});
  const coordinateFilter = element("select", {});
  const filters = element("div", { class: "project-filters" },
    field("Run status", stateFilter), field("Coordinate", coordinateFilter));
  stateFilter.addEventListener("change", renderRows);
  coordinateFilter.addEventListener("change", renderRows);
  const rowsArea = element("div", {});
  const inspected = element("section", { class: "project-inspection", hidden: true });
  const relationship = recordNotice();
  const planArea = element("section", { class: "project-panel", hidden: true });
  const jobArea = element("section", { class: "project-panel project-job-panel",
    "aria-labelledby": "project-progress-heading", hidden: true });
  const jobStatus = statusMark(null);
  const jobCount = element("span", { class: "project-job-count" });
  const jobNote = element("span", { class: "project-job-note", hidden: true });
  const progress = element("div", { role: "status", class: "project-job-status" },
    jobStatus, " ", jobCount, " ", jobNote);
  const jobLocation = pathControl("Results folder", context);
  const jobRows = element("ul", { class: "project-job-rows" });
  const progressActions = element("div", { class: "project-actions project-job-actions" });
  const jobDetails = details("Batch details", jobLocation.node, jobRows);
  jobDetails.className = "project-job-details";
  jobDetails.addEventListener("toggle", renderJobDetails);
  jobArea.append(element("div", { class: "project-job-bar" },
    heading("Batch progress", "project-progress-heading"), progress, progressActions), jobDetails);
  const batchRows = element("div", {});
  const run = button("Run batch", startJob, "action--primary");
  const buildDeadline = element("input", { type: "text", inputmode: "decimal" });
  const buildHint = element("small", { id: "project-build-limit" });
  const buildField = deadlineField("Batch build deadline (s)", buildDeadline, buildHint);
  buildDeadline.addEventListener("input", updateRun);
  const batchNotice = element("span", { class: "project-muted", role: "status" });
  const batchError = element("div", { class: "project-error", role: "alert", hidden: true });
  const batch = element("section", { class: "project-panel", hidden: true },
    heading("Batch settings", "project-batch-heading"), batchRows,
    element("div", { class: "project-actions" }, buildField));

  let project = context.project;
  let job = project?.job;
  let selectionRead;
  let inspectedId;
  let inspectedRecord;
  let followDemo = false;
  let starting = false;
  let checkingInput;
  let inputControlsDisabled;
  let batchControlsDisabled;
  let cancelling = false;
  let disconnected = false;
  let streamError = "";
  let refreshDeferred = false;
  let refreshing;
  let fileStamp;
  let rowsStamp;
  let planStamp;
  let watch;
  let retryTimer;
  const knownFiles = new Map();
  const batchSources = new Map();
  const batchQuestionDraws = new Map();
  const previews = new Map();
  const auxiliarySelections = new Map();
  const inputRefusals = new Map();

  const editor = createEditor(context, {
    button, inputChoices, onState: updateRun, auxiliariesFor, run, batchNotice, batchError,
    onSaved(source) {
      const row = batchSources.get(source.id);
      if (row) Object.assign(row, { revision: source.revision, study: source.study });
      for (const [id, groups] of auxiliarySelections) {
        if (Object.values(groups).some(group => group.has(source.id) && group.get(source.id).revision !== source.revision)) {
          previews.delete(id);
        }
      }
      renderBatch();
    },
    onSaveFinished: refreshAfterSave,
    onPreview(source, questions, groups, rows) {
      if (questions) previews.set(source.id, { revision: source.revision, groups, rows, names: new Set(questions.map(question => question.name)) });
      else previews.delete(source.id);
      batchQuestionDraws.get(source.id)?.();
      updateRun();
    },
  });

  const noSource = element("p", { class: "project-muted project-no-source" },
    "Open a model in Project files to preview its network.");
  // The batch in the status line: its state, and a way to its progress.
  const jobLink = button("", () => showResults(root.querySelector("#project-progress-heading")), "project-job-link");
  jobLink.hidden = true;
  context.footer.prepend(jobLink);

  root.replaceChildren(fileDisclosure, element("div", { class: "project-work" },
    editor.root, element("div", { class: "project-results-pane" }, noSource, jobArea,
      element("section", { class: "project-panel", "aria-labelledby": "project-results-heading" },
        heading("Results", "project-results-heading"), filters, rowsArea, inspected),
      planArea, batch)));

  // Changing the view keeps the source; work in flight still holds the workspace.
  context.beforeLeave(({ reason }) => {
    if (selectionNotice() || starting || cancelling || editor.saving || context.opening) return false;
    if (reason === "view-change") return true;
    if (reason === "unload") return !editor.dirty();
    return editor.leave();
  });
  context.onDraftEvidence(evidence => showRecordNotice(relationship, inspectedRecord, evidence));
  context.on("opening", flushRefresh);
  context.on("job", event => accept(event.detail));
  context.handleProjectOpen(openEntry);
  context.onSelectionChange(() => {
    if (context.project !== project) {
      updateProject(context.project, { publish: false });
      if (active(job)) connect();
    }
    markSelectedRun();
  });
  context.onPlanChange(renderPlan);

  // Results opens before its target takes focus.
  function showResults(target) {
    if (context.showPanel("results", true)) target?.focus();
  }

  function report(error) {
    if (context.signal.aborted) return;
    if (fileDisclosure.open) {
      problem.replaceChildren(...errorMessage(error));
      problem.hidden = false;
    } else {
      context.status(error.message, { error: true });
    }
  }

  function auxiliariesFor(id) {
    if (!auxiliarySelections.has(id)) {
      auxiliarySelections.set(id, { inputs: new Map(), libraries: new Map(), results: new Map() });
    }
    return auxiliarySelections.get(id);
  }

  function sourceControlsLocked() {
    return !!checkingInput || editor.busy || starting || context.opening;
  }

  function pendingSource(row) {
    return row != null && row.revision === undefined;
  }

  function selectionNotice() {
    if (checkingInput) return `Checking ${checkingInput.file.name}…`;
    const pending = Array.from(batchSources.values()).filter(pendingSource);
    if (pending.length > 1) return `Checking ${pending.length} sources…`;
    return pending.length ? `Checking ${pending[0].name}…` : "";
  }

  function inputsLocked() {
    return sourceControlsLocked() || !!selectionNotice();
  }

  function syncBatchChecks() {
    const locked = sourceControlsLocked();
    batchControlsDisabled = locked;
    for (const input of files.querySelectorAll("input[data-batch-source]")) {
      const row = batchSources.get(input.dataset.batchSource);
      input.checked = !!row;
      input.disabled = locked || pendingSource(row);
    }
  }

  function syncSelection() {
    syncBatchChecks();
    editor.setInputPending(selectionNotice());
  }

  function inputChoices(label, selected, kinds, primaryId) {
    const candidates = Array.from(knownFiles.values()).filter(file => file.id !== primaryId && kinds.includes(file.kind));
    const refusal = `${primaryId} ${label}`;
    const notice = element("div", { class: "project-error", role: "alert", hidden: inputRefusals.has(refusal) ? null : "" },
      ...(inputRefusals.has(refusal) ? errorMessage(inputRefusals.get(refusal)) : []));

    function syncChoices() {
      for (const control of root.querySelectorAll("input[data-auxiliary]")) {
        if (control.dataset.owner === primaryId && control.dataset.group === label) {
          control.checked = selected.has(control.dataset.auxiliary);
        }
      }
    }

    function changed() {
      syncChoices();
      if (previews.delete(primaryId)) batchQuestionDraws.get(primaryId)?.();
      if (editor.source?.id === primaryId) editor.inputsChanged();
      else updateRun();
    }

    const options = candidates.map(file => {
      const awaiting = checkingInput?.file.id === file.id && checkingInput.selected === selected;
      const option = checked(file.name, selected.has(file.id) || awaiting, async value => {
        if (inputsLocked()) {
          input.checked = selected.has(file.id);
          return;
        }
        context.command();
        inputRefusals.delete(refusal);
        notice.hidden = true;
        if (!value) {
          selected.delete(file.id);
          changed();
          return;
        }
        const restoreFocus = document.activeElement === input;
        checkingInput = { file, selected };
        context.status("");
        syncSelection();
        if (editor.source?.id === primaryId) editor.checkInput();
        try {
          const revision = await context.request("/input", { id: file.id });
          selected.set(file.id, revision);
          changed();
        } catch (error) {
          if (context.signal.aborted) return;
          if (editor.source?.id === primaryId) editor.refuseInput();
          inputRefusals.set(refusal, error);
          if (notice.isConnected) {
            notice.replaceChildren(...errorMessage(error));
            notice.hidden = false;
          } else {
            report(error);
          }
        } finally {
          checkingInput = undefined;
          if (!context.signal.aborted) {
            syncSelection();
            syncChoices();
            if (restoreFocus && document.activeElement === document.body && input.isConnected) input.focus({ preventScroll: true });
          }
        }
      });
      const input = option.firstElementChild;
      input.dataset.auxiliary = file.id;
      input.dataset.owner = primaryId;
      input.dataset.group = label;
      input.disabled = inputsLocked();
      return option;
    });
    return details(label, element("div", { class: "project-checkboxes" }, ...options),
      options.length ? "" : element("p", { class: "project-muted" }, "Open a folder with the input files."), notice);
  }

  function renderFiles() {
    const listed = project?.files ?? [];
    for (const file of project?.inventory ?? []) knownFiles.set(file.id, file);
    for (const file of listed) {
      if (!knownFiles.has(file.id)) knownFiles.set(file.id, file);
    }
    const capability = project?.can_create_model === true;
    newModel.hidden = !capability;
    newModelHint.hidden = capability || !project || project.can_create_model == null;
    location.set(project?.location);
    locationDetails.hidden = !project?.location;
    folderDepthNotice.hidden = !project?.folder_depth_limited;
    folderDepthNotice.textContent = project?.folder_depth_limited
      ? `Subfolders beyond the ${project.limits.folder_depth}-level browsing limit are omitted.` : "";
    batchColumn.hidden = !listed.some(file => file.kind === "model" || file.kind === "recipe");
    refreshOptions(examples, "Choose an example",
      new Map((project?.examples ?? []).map(example => [example.id, example.name])));
    openExample.disabled = !examples.value;
    const focus = files.contains(document.activeElement) ? document.activeElement : null;
    files.replaceChildren(...listed.map(file => {
      const source = file.kind === "model" || file.kind === "recipe";
      const label = file.name === ".." ? "Parent folder" : file.name;
      const name = element("span", { class: "project-file-name", title: label }, label);
      const open = file.kind === "input" ? name
        : button(name, event => {
          if (source) openSource(file, event.currentTarget);
          else openEntry({ id: file.id }, file, event.currentTarget);
        });
      if (file.kind !== "input") {
        open.dataset.fileOpen = file.id;
        open.disabled = inputsLocked();
      }
      const choice = source ? checked(`Run ${file.name}`, batchSources.has(file.id), selected =>
        selectBatchSource(file, selected, choice.firstElementChild)) : "";
      if (choice) {
        const input = choice.firstElementChild;
        input.dataset.batchSource = file.id;
        input.disabled = sourceControlsLocked() || pendingSource(batchSources.get(file.id));
        choice.lastElementChild.className = "visually-hidden";
        choice.title = `Include ${file.name} in the batch`;
      }
      return element("div", { class: "project-file" }, open,
        element("small", { class: "project-muted" },
          file.kind === "model" || file.kind === "folder" ? "" : file.kind), choice);
    }));
    if (!listed.length) files.append(element("p", { class: "project-muted" }, "No files in this folder."));
    if (focus) {
      const key = focus.dataset.batchSource ? "batchSource" : "fileOpen";
      const replacement = [...files.querySelectorAll("button, input")].find(item => item.dataset[key] === focus.dataset[key]);
      (replacement && !replacement.disabled ? replacement : fileSummary).focus({ preventScroll: true });
    }
  }

  async function selectBatchSource(file, selected, input) {
    if (sourceControlsLocked() || pendingSource(batchSources.get(file.id))) {
      syncBatchChecks();
      return;
    }
    if (!selected) {
      batchSources.delete(file.id);
      renderBatch();
      return;
    }
    const shown = editor.source?.id === file.id ? editor.source : null;
    const item = { id: file.id, name: file.name, revision: shown?.revision,
      recipe: file.kind === "recipe", study: shown?.study, ...auxiliariesFor(file.id),
      questions: new Set(), coordinates: [], timeout: "" };
    batchSources.set(file.id, item);
    if (shown) {
      renderBatch();
      return;
    }
    const restoreFocus = document.activeElement === input;
    context.command();
    syncSelection();
    renderBatch();
    problem.hidden = true;
    const isCurrent = () => !context.signal.aborted && batchSources.get(file.id) === item;
    try {
      const loaded = await context.request("/input", { id: file.id, study: true });
      if (isCurrent()) Object.assign(item, { revision: loaded.revision, study: loaded.study });
    } catch (error) {
      if (isCurrent()) {
        batchSources.delete(file.id);
        report(error);
      }
    } finally {
      if (!context.signal.aborted) {
        syncSelection();
        renderBatch();
        const current = Array.from(files.querySelectorAll("input[data-batch-source]"))
          .find(control => control.dataset.batchSource === file.id);
        if (restoreFocus && document.activeElement === document.body) current?.focus();
      }
    }
  }

  function currentPreview(row) {
    const preview = previews.get(row.id);
    return preview && preview.revision === row.revision && sameInputs(preview.groups, auxiliaryPayload(row))
      ? preview : null;
  }

  const previewNames = row => currentPreview(row)?.names ?? null;

  // The files to run: the ones chosen for the batch, or the open study, which needs no further settings.
  function runSources() {
    const shown = editor.source;
    if (batchSources.size || !shown?.study) return Array.from(batchSources.values());
    return [{ id: shown.id, name: shown.name, revision: shown.revision, study: true, timeout: "",
      questions: new Set(), coordinates: [], ...auxiliariesFor(shown.id) }];
  }

  function questionNotice(row) {
    if (!row.questions.size) return "";
    const names = previewNames(row);
    const label = row.name || knownFiles.get(row.id)?.name;
    if (!names) return `Preview the saved source for ${label}, or clear the selection to run all questions.`;
    const missing = Array.from(row.questions).filter(name => !names.has(name));
    return missing.length
      ? `${missing.join(", ")} ${missing.length === 1 ? "is" : "are"} no longer available for ${label}. Update the question selection.`
      : "";
  }

  function renderBatch() {
    batch.hidden = batchSources.size === 0;
    batchQuestionDraws.clear();
    const expanded = new Map(Array.from(batchRows.children, fieldset => [fieldset.dataset.sourceId,
      new Set(Array.from(fieldset.querySelectorAll("details[open]"), disclosure => disclosure.firstElementChild.textContent))]));
    const ready = Array.from(batchSources.values()).filter(row => !pendingSource(row));
    batchRows.replaceChildren(...ready.map(row => {
      const name = element("input", { type: "text" });
      name.value = row.name;
      name.addEventListener("input", () => { row.name = name.value; updateRun(); });
      const timeout = element("input", { type: "text", inputmode: "decimal" });
      timeout.value = row.timeout;
      timeout.addEventListener("input", () => { row.timeout = timeout.value; updateRun(); });
      const solveHint = element("small", { id: `project-solve-limit-${row.id}` });
      showDeadlineLimit(solveHint, project?.limits?.solve_seconds);
      const questionChoices = element("div", {});
      function drawStudy() {
        const rows = currentPreview(row)?.rows;
        questionChoices.replaceChildren(element("p", { class: "project-muted" },
          "The file gives the rows, the questions and the metrics.",
          rows ? ` ${rows.length} ${rows.length === 1 ? "row" : "rows"}.` : ""));
      }
      function drawQuestions() {
        const focus = questionChoices.contains(document.activeElement) ? document.activeElement : null;
        const label = focus?.closest("label")?.textContent;
        const expanded = questionChoices.querySelector("details")?.open;
        const names = previewNames(row);
        const options = new Set([...(names ?? []), ...row.questions]);
        const choices = options.size ? details("Questions",
          element("div", { class: "project-checkboxes" },
            ...Array.from(options, name => element("div", { class: "project-actions" },
              checked(name, row.questions.has(name), selected => {
                if (selected) row.questions.add(name);
                else row.questions.delete(name);
                updateRun();
              }),
              names && !names.has(name) ? element("small", { class: "project-muted" }, "No longer available") : ""))))
          : element("p", { class: "project-muted" }, "All questions. Preview the saved source to choose questions.");
        if (expanded || names && Array.from(row.questions).some(name => !names.has(name))) choices.open = true;
        questionChoices.replaceChildren(choices);
        if (focus) {
          const matching = [...choices.querySelectorAll("label")].find(item => item.textContent === label);
          (matching?.querySelector("input") ?? choices.querySelector("summary"))?.focus({ preventScroll: true });
        }
      }
      const drawContents = row.study ? drawStudy : drawQuestions;
      batchQuestionDraws.set(row.id, drawContents);
      drawContents();
      const fieldset = element("fieldset", { class: "project-batch-row", "data-source-id": row.id },
        element("legend", {}, knownFiles.get(row.id)?.name ?? row.name),
        element("div", { class: "project-actions" }, row.study ? "" : field("Row name", name), deadlineField("Solve deadline (s)", timeout, solveHint)),
        questionChoices, row.recipe || row.study ? inputChoices("Recipe inputs", row.inputs, ["model", "input"], row.id) : "",
        inputChoices("Libraries", row.libraries, ["model"], row.id),
        inputChoices("Table inputs", row.results, ["model"], row.id),
        ...row.study ? [] : [details("Recorded readings",
          checked("Link loads", row.loads, value => { row.loads = value; }),
          checked("Timeline delivery", row.delivery, value => { row.delivery = value; }),
          checked("Timeline link loads (all links)", row.timeLoads, value => { row.timeLoads = value; }),
          element("small", { class: "project-muted" },
            "Timeline link loads keep every link direction over each time run, so a large network gives a larger record.")),
        coordinatesEditor(row, updateRun)]);
      const open = expanded.get(row.id);
      if (open) {
        for (const disclosure of fieldset.querySelectorAll("details")) {
          disclosure.open ||= open.has(disclosure.firstElementChild.textContent);
        }
      }
      return fieldset;
    }));
    updateRun();
  }

  function updateRun() {
    if (sourceControlsLocked() !== batchControlsDisabled) syncBatchChecks();
    const locked = inputsLocked();
    if (locked !== inputControlsDisabled) {
      inputControlsDisabled = locked;
      for (const input of root.querySelectorAll("input[data-auxiliary]")) input.disabled = locked;
      for (const button of files.querySelectorAll("button[data-file-open]")) button.disabled = locked;
      refreshList.disabled = locked;
    }
    const shown = editor.source;
    const selected = runSources();
    const study = selected.find(row => row.study);
    const selectedSource = selected.find(row => row.id === shown?.id);
    const dirtyBatchSource = selectedSource && editor.dirty();
    const differentRevision = selectedSource && selectedSource.revision !== shown.revision;
    const selectionIssue = study && selected.length > 1 ? `Run ${study.name} on its own: it has its own rows and metrics.`
      : selected.map(questionNotice).find(Boolean);
    const buildLimit = project?.limits?.build_seconds;
    const solveLimit = project?.limits?.solve_seconds;
    showDeadlineLimit(buildHint, buildLimit);
    const overLimitRow = selected.find(row => exceedsDeadline(row.timeout, solveLimit));
    const rowName = overLimitRow && (overLimitRow.name || knownFiles.get(overLimitRow.id)?.name);
    const deadlineNotice = [
      exceedsDeadline(buildDeadline.value, buildLimit) ? `Batch build deadline exceeds the service limit of ${buildLimit} s.` : "",
      overLimitRow ? `Solve deadline for ${rowName} exceeds the service limit of ${solveLimit} s.` : "",
    ].filter(Boolean).join(" ");
    const duplicate = selected.some(row =>
      new Set(row.coordinates.map(({ name }) => name)).size !== row.coordinates.length);
    run.disabled = !selected.length || locked || active(job) || !!dirtyBatchSource || !!differentRevision
      || duplicate || !!deadlineNotice || !!selectionIssue;
    batchNotice.textContent = selectionNotice() || deadlineNotice || selectionIssue || (duplicate ? "Use each coordinate name once per row."
      : dirtyBatchSource ? "Save changes to the selected source before running."
      : differentRevision ? "Reselect the open source to use its displayed revision."
      : shown?.id && !selected.length ? "Select a file for the batch in Project files." : "");
    run.textContent = study ? "Run study" : selected.some(row => row.recipe) ? "Build & run batch" : "Run batch";
    newModel.disabled = locked || active(job);
    openExample.disabled = !examples.value || locked || active(job);
    editor.setBatchVisible(selected.length > 0);
  }

  function markSelectedRun() {
    const row = inspectedId ?? context.selection.row;
    for (const item of rowsArea.querySelectorAll("tbody > tr")) {
      const link = item.querySelector("th > button");
      if (item.dataset.row === row) {
        item.dataset.selected = "true";
        link.setAttribute("aria-current", "true");
      } else {
        delete item.dataset.selected;
        link.removeAttribute("aria-current");
      }
    }
  }

  function renderRows() {
    const rows = project?.rows ?? [];
    const missingSim = rows.map(missingSimulation).find(Boolean);
    const states = new Map(rows.map(row => [row.status, readable(row.status)]));
    const coordinates = new Map();
    for (const row of rows) {
      for (const [name, coordinate] of Object.entries(row.coordinates ?? {})) {
        coordinates.set(coordinateKey(name, coordinate), coordinateLabel(name, coordinate));
      }
    }
    refreshOptions(stateFilter, "All statuses", states);
    refreshOptions(coordinateFilter, "All coordinates", coordinates);
    stateFilter.classList.toggle("project-filter-active", !!stateFilter.value);
    coordinateFilter.classList.toggle("project-filter-active", !!coordinateFilter.value);
    filters.hidden = !rows.length;
    coordinateFilter.disabled = !coordinates.size;
    const visible = rows.filter(row => (!stateFilter.value || row.status === stateFilter.value)
      && (!coordinateFilter.value || Object.entries(row.coordinates ?? {}).some(([name, value]) =>
        coordinateKey(name, value) === coordinateFilter.value)));
    if (!visible.length) {
      rowsArea.replaceChildren(element("p", { class: "project-muted" }, rows.length
        ? "No results match these filters."
        : active(job) ? "Results appear after publication." : "Open a run record or select sources to run."));
      return;
    }
    const tableRows = visible.map(row => {
      const rowQuestions = row.questions ?? [];
      const answers = new Map(row.summary?.questions?.map(answer => [answer.name, answer]));
      const items = rowQuestions.map(question => element("li", {},
        button(question.name, () => inspectRow(row, question.name)),
        element("span", { class: "project-question-status", "data-tone": tone(question.status) }, readable(question.status)),
        question.verdict ? statusMark(question.verdict) : "",
        question.time_complete === false ? statusMark("partial", "Partial coverage") : "",
        answers.has(question.name) ? shortAnswer(row, answers.get(question.name)) : ""));
      return element("tr", { "data-row": row.id },
        element("th", { scope: "row" }, button(row.name, () => inspectRow(row, null))),
        element("td", {}, ...Object.entries(row.coordinates ?? {}).map(([name, coordinate]) =>
          element("span", { class: "project-coordinate-value value" },
            element("span", { class: "project-coordinate-name" }, name), " = ",
            element("code", {}, coordinateValue(coordinate)),
            element("span", { class: "project-coordinate-type" }, ` (${coordinate.type})`)))),
        element("td", {}, statusMark(row.status),
          // The first line names the run, as the row header does; a run without a full answer adds its reason.
          ...(row.summary?.text?.slice(1) ?? []).map(line => element("p", { class: "project-muted" }, line)),
          row.summary?.reason && !row.summary.questions ? element("p", { class: "project-muted" }, row.summary.reason) : ""),
        element("td", {}, items.length ? element("ul", { class: "project-questions" }, ...items)
          : element("span", { class: "project-muted" }, row.questions_total > 0
            ? `${row.questions_total} recorded questions`
            : row.questions_total === 0 || row.questions ? "No recorded questions" : "Listing unavailable")),
        element("td", {}, row.questions ? "" : element("p", { class: "project-muted" }, row.reason ?? ""),
          provenanceDetails(row)));
    });
    const table = element("table", { class: "data-table project-results-table", "aria-labelledby": "project-results-heading" },
      element("thead", {}, element("tr", {}, ...["Run", "Coordinates", "Status", "Questions", "Provenance"]
        .map(label => element("th", { scope: "col" }, label)))),
      element("tbody", {}, ...tableRows));
    rowsArea.replaceChildren(missingSim ? element("p", { class: "project-error", role: "status" }, missingSim) : "",
      element("div", {
      class: "scroll-x", role: "region", "aria-label": "Run results", tabindex: "0",
    }, table));
    markSelectedRun();
  }

  // The lines of the Python summary, unchanged, and a way to each case or time run they name.
  function shortAnswer(row, answer) {
    const { name, text, shown } = answer;
    const links = [];
    function link(label, target, type) {
      if (context.hasView(type)) links.push(button(label, () => openChecked(row.id, name, target, type)));
    }
    const named = [answer.worst, ...(answer.studies ?? []).flatMap(study =>
      [study.loses_traffic === false ? null : study.worst, study.worst_delay])];
    for (const offset of new Set(named.filter(Boolean).map(({ ref }) => ref.offset))) {
      link(`Open case ${offset}`, { case: { row: row.id, question: name, offset } }, "cases");
    }
    if (shown) {
      const { study_index, run_index } = shown.ref;
      link("Open timeline", { time: { study_index, run_index } }, "timeline");
    }
    for (const node of links) node.setAttribute("aria-label", `${node.textContent} of ${name}`);
    return element("div", { class: "project-answer" }, ...text.map(line => element("p", { class: "value" }, line)),
      links.length ? element("div", { class: "project-actions" }, ...links) : "");
  }

  function openChecked(row, question, target, type) {
    followDemo = false;
    const base = { row, question, case: null, time: null, object: null };
    context.navigate(type, { ...base, ...target });
  }

  // Viewing a result is a command; inside an open it belongs to the open.
  function inspectRow(row, selectedQuestion) {
    context.command();
    const previousEvidence = inspectedId === row.id ? inspected.querySelector(":scope > details") : null;
    selectionRead?.abort();
    const operation = new AbortController();
    selectionRead = operation;
    inspectedId = row.id;
    inspectedRecord = undefined;
    markSelectedRun();
    followDemo = false;
    inspected.hidden = false;
    const title = element("h3", { tabindex: "-1" }, row.name);
    const summary = details("Run summary");
    const summaryBody = element("div", {});
    summary.append(summaryBody);
    summary.addEventListener("toggle", loadSummary, { signal: operation.signal });
    inspected.replaceChildren(title, element("p", { role: "status" }, "Opening checked result…"), previousEvidence ?? "", summary);
    showResults(title);
    load();

    async function loadSummary() {
      if (!summary.open || summaryBody.hasChildNodes()) return;
      summaryBody.replaceChildren(element("p", { role: "status" }, "Loading run summary…"));
      try {
        const { text } = await context.request("/run-summary", { row_id: row.id }, { signal: operation.signal });
        if (operation.signal.aborted) return;
        summaryBody.replaceChildren(element("pre", { class: "project-run-summary" }, text));
      } catch (error) {
        if (operation.signal.aborted) return;
        summaryBody.replaceChildren(element("div", { role: "alert" }, ...errorMessage(error)));
      }
    }

    async function load() {
      try {
        const detail = await context.request(`/rows/${encodeURIComponent(row.id)}`, undefined, { signal: operation.signal });
        if (recordKey(row) && recordKey(row) !== recordKey(detail)) {
          throw Object.assign(new Error("The checked record changed. Reopen it from Files."), { code: "conflict" });
        }
        const evidence = provenanceDetails(detail);
        evidence.open = previousEvidence?.open ?? false;
        inspectedRecord = detail;
        showRecordNotice(relationship, detail, context.draftEvidence);
        inspected.replaceChildren(title, relationship, evidence, summary);
        if (!detail.questions.length) {
          inspected.append(element("p", { class: "project-muted" }, detail.reason ?? "No questions to open."));
          return;
        }
        const questions = element("select", {});
        for (const question of detail.questions) {
          questions.append(element("option", { value: question.name }, question.name));
        }
        if (selectedQuestion) questions.value = selectedQuestion;
        const selected = element("div", {});
        function choose() {
          const question = detail.questions.find(item => item.name === questions.value);
          selected.replaceChildren(question ? questionDetails(row.id, question)
            : element("p", { class: "project-muted" }, "This question is no longer available."));
        }
        questions.addEventListener("change", choose);
        inspected.append(field("Question", questions), selected);
        choose();
      } catch (error) {
        if (operation.signal.aborted || context.signal.aborted) return;
        const stale = error.code === "conflict" || error.code === "not_found";
        inspected.replaceChildren(title, element("div", { class: "project-error", role: "alert" }, ...errorMessage(error)),
          stale ? button("Go to Files", () => { fileDisclosure.open = true; fileSummary.focus(); })
            : button("Retry", () => inspectRow(row, selectedQuestion)), stale ? "" : previousEvidence ?? "", summary);
      }
    }
  }

  function questionDetails(row, question) {
    function picker(label, options, activate, initial = 0) {
      const select = element("select", {});
      for (const [index, option] of options.entries()) {
        select.append(element("option", { value: index }, option.label));
      }
      select.value = initial;
      return element("div", { class: "project-actions" }, field(label, select),
        button(`Open ${label.toLowerCase()}`, () => activate(options[select.value].target)));
    }
    let cases;
    let timelines;
    if (question.cases_paged && context.hasView("cases")) {
      cases = button("Open full case explorer", () => openChecked(row, question.name, {}, "cases"));
    } else if (question.cases.length && context.hasView("cases")) {
      const options = question.cases.map(item => {
        const { ref, causes } = item;
        const states = ref.state.map(value => String(value)).join(", ");
        const failures = causes.map(cause => cause.failure).filter(value => value !== ref.study).join(", ");
        const label = [`Case ${ref.index}`, ref.study, failures, states].filter(Boolean).join(" · ");
        return { label, target: { case: { row, ...item } } };
      });
      cases = picker("Case", options, target => openChecked(row, question.name, target, "cases"));
    }
    if (context.hasView("timeline")) {
      const options = question.time_studies.flatMap(study => study.runs.map(item => {
        const { study_index, run_index, index, task, control, occurrence } = item.ref;
        const label = [`Run ${index}`, study.name ?? item.ref.study, task,
          control ? "Control" : occurrence, readable(item.status)]
          .filter(value => value != null && value !== "").join(" · ");
        return { label, target: { time: { study_index, run_index } } };
      }));
      const shown = options.findIndex(({ target: { time } }) => time.study_index === question.shown_run?.study_index
        && time.run_index === question.shown_run.run_index);
      if (options.length) timelines = picker("Timeline", options,
        target => openChecked(row, question.name, target, "timeline"), shown);
    }
    return element("section", { class: "project-question" },
      element("h4", {}, question.name),
      element("p", {}, [readable(question.status), question.verdict, question.reason].filter(Boolean).join(" · ")),
      question.time_complete === false ? statusMark("partial", "Partial coverage") : "",
      issueDetails(question.issues),
      cases ?? "", timelines ?? "",
      cases || timelines ? "" : element("p", { class: "project-muted" }, "No case or timeline available."));
  }

  function renderPlan(plan) {
    const nextPlan = JSON.stringify(plan);
    if (nextPlan === planStamp) return;
    planStamp = nextPlan;
    planArea.hidden = !plan;
    if (!plan) return;
    const receipt = plan.sha256 ? element("input", { type: "text", class: "value", spellcheck: "false" }) : null;
    if (receipt) {
      receipt.readOnly = true;
      receipt.value = plan.sha256;
      receipt.addEventListener("focus", () => receipt.select());
    }
    planArea.replaceChildren(heading("Study plan", "project-plan-heading"),
      element("p", {}, element("strong", {}, plan.name), " · ", readable(plan.status)),
      plan.reason ? element("p", { class: "project-muted" }, plan.reason) : "",
      receipt ? field("Plan SHA-256", receipt) : "",
      receipt && !plan.reason ? element("p", { class: "project-muted" },
        "Keep this SHA-256 separately to verify the plan after reopening.") : "",
      context.hasView("compare") ? button("Compare study", () => context.navigate("compare")) : "");
  }

  context.on("project", () => {
    editor.resetProject();
    knownFiles.clear();
    batchSources.clear();
    previews.clear();
    auxiliarySelections.clear();
    inputRefusals.clear();
    batchError.hidden = true;
    fileDisclosure.open = true;
    stateFilter.value = coordinateFilter.value = "";
    syncSelection();
    closeInspection();
  });

  function closeInspection() {
    selectionRead?.abort();
    inspected.hidden = true;
    inspectedId = undefined;
    inspectedRecord = undefined;
  }

  function updateProject(data, { publish = true, preserveSelection = true, activation = false, followExample = false, opened = false } = {}) {
    const limitsChanged = project?.limits?.solve_seconds !== data.limits?.solve_seconds
      || project?.limits?.build_seconds !== data.limits?.build_seconds;
    const announced = data.rows.find(row => row.id === inspectedId);
    if (inspectedId && (!announced || inspectedRecord && recordKey(inspectedRecord) !== recordKey(announced))) closeInspection();
    const destinationChanged = project?.new_model_prefix !== data.new_model_prefix;
    project = data;
    if (publish) context.setProject(data, { preserveSelection, activation, followExample }, opened);
    if (destinationChanged) editor.destinationChanged();
    if (data.job && (!job || data.job.id !== job.id || data.job.revision > job.revision)) {
      if (data.job.id !== job?.id || !active(data.job)) stopWatching();
      job = data.job;
    } else if (!data.job && job) {
      stopWatching();
      job = undefined;
    }
    const nextFiles = JSON.stringify([data.location, data.files, data.inventory, data.can_create_model, data.examples,
      data.folder_depth_limited, data.limits?.folder_depth]);
    const filesChanged = nextFiles !== fileStamp;
    if (filesChanged) {
      fileStamp = nextFiles;
      renderFiles();
      editor.filesChanged([...knownFiles.values()].map(file => file.name));
    }
    if (filesChanged || limitsChanged) renderBatch();
    const nextRows = JSON.stringify([data.rows, data.job?.status]);
    if (nextRows !== rowsStamp) {
      rowsStamp = nextRows;
      renderRows();
    }
    renderPlan(data.plan);
    renderJob();
  }

  function refreshProject() {
    if (context.opening || refreshing || starting) {
      refreshDeferred = true;
      return refreshing;
    }
    refreshing = context.request("/project").then(data => {
      updateProject(data);
      if (active(job)) connect();
      else maybeOpenDemo();
    }).catch(error => {
      // A later command replaced this read; read the project again once it settles.
      if (error.superseded) refreshDeferred = true;
      else report(error);
    }).finally(() => {
      refreshing = undefined;
      flushRefresh();
    });
    return refreshing;
  }

  async function refreshAfterSave() {
    if (refreshing) await refreshing;
    if (!context.signal.aborted) await (refreshing ?? refreshProject());
  }

  function flushRefresh() {
    if (!context.signal.aborted && refreshDeferred && !context.opening && !refreshing && !starting) {
      refreshDeferred = false;
      refreshProject();
    }
  }

  async function readOpening(path, body) {
    const current = new AbortController();
    openingRead = current;
    cancelOpening.hidden = false;
    try {
      return await context.request(path, body, { signal: current.signal });
    } finally {
      if (openingRead === current) openingRead = undefined;
      cancelOpening.hidden = true;
      if (current.signal.aborted) context.status("Opening cancelled.");
    }
  }

  async function openSource(file, control) {
    if (inputsLocked() || !editor.leave()) return;
    const opened = context.progress(`Opening ${file.name}…`);
    const target = await context.open(async () => {
      editor.setMoving(true, true);
      followDemo = false;
      problem.hidden = true;
      try {
        const source = await readOpening("/source", { id: file.id });
        const opening = editor.open(source);
        fileDisclosure.open = false;
        await opening;
        return editor;
      } catch (error) {
        if (error.name !== "AbortError") report(error);
        return control;
      }
    });
    opened();
    if (!context.signal.aborted) target?.focus();
  }

  // Lists the shown folder again. What is open and selected stays.
  async function refreshFiles() {
    if (inputsLocked()) return;
    const listed = context.progress("Reading the folder…");
    await context.open(async () => {
      problem.hidden = true;
      try {
        updateProject(await context.request("/files", {}));
      } catch (error) {
        if (!context.signal.aborted) report(error);
      }
    });
    listed();
    if (!context.signal.aborted) refreshList.focus({ preventScroll: true });
  }

  async function openEntry(body, file, control, menu) {
    const example = Object.hasOwn(body, "example");
    const record = file?.kind === "run";
    const switchesSelection = example || record;
    if (inputsLocked() || switchesSelection && !editor.leave()) return;
    const opened = context.progress(`Opening ${file?.name ?? "example"}…`);
    const target = await context.open(async () => {
      if (switchesSelection) editor.setMoving(true, true);
      if (!example) followDemo = false;
      problem.hidden = true;
      try {
        const data = record || file?.kind === "plan"
          ? await readOpening("/open", body)
          : await context.request("/open", body);
        if (example) followDemo = !menu;
        if (record) {
          editor.discardDraftEvidence();
          editor.open(null, { keepEvidence: true });
          fileDisclosure.open = true;
        }
        updateProject(data, { preserveSelection: !record, activation: example, followExample: Boolean(menu && example), opened: true });
        if (menu && switchesSelection) {
          context.openSelectedView(true);
          menu.focusMenu();
          return undefined;
        }
        if (active(job)) connect();
        if (example) {
          if (!active(job)) maybeOpenDemo();
          else showResults(root.querySelector("#project-progress-heading"));
        } else if (file.kind === "plan") {
          showResults(root.querySelector("#project-plan-heading"));
        } else if (file.kind === "folder") {
          fileSummary.focus({ preventScroll: true });
        } else {
          const row = data.rows.find(item => item.id === data.selection?.row_id);
          if (row) inspectRow(row, data.selection.question);
          else showResults(root.querySelector("#project-results-heading"));
        }
        menu?.focusMenu();
        return undefined;
      } catch (error) {
        if (context.signal.aborted) return undefined;
        if (error.name === "AbortError") return control;
        if (menu) menu.showOpenFailure(error);
        else report(error);
        return control;
      }
    });
    opened();
    if (!context.signal.aborted) target?.focus();
  }

  async function startJob() {
    const sources = runSources();
    if (inputsLocked() || run.disabled || !sources.length) return;
    const buildTimeout = buildDeadline.value.trim() ? { build_timeout: deadline(buildDeadline.value) } : {};
    const study = sources.find(row => row.study);
    const common = row => ({ id: row.id, revision: row.revision, ...auxiliaryPayload(row),
      ...(row.timeout.trim() ? { timeout: deadline(row.timeout) } : {}), ...buildTimeout });
    const rows = study ? [] : sources.map(row => ({
      ...common(row), name: row.name, questions: [...row.questions],
      coordinates: rowCoordinates(row.coordinates),
      settings: {
        ...(row.loads ? { outputs: { loads: true } } : {}),
        ...(row.delivery || row.timeLoads ? { time_outputs: {
          delivery: Boolean(row.delivery), tables_at: [], ...(row.timeLoads ? { loads: true } : {}),
        } } : {}),
      },
    }));
    starting = true;
    context.command();
    const previous = job;
    followDemo = false;
    batchError.hidden = true;
    updateRun();
    try {
      const started = await context.request("/jobs", study ? { study: common(study) } : { rows });
      stopWatching();
      job = started;
      renderJob();
      connect();
      showResults(root.querySelector("#project-progress-heading"));
      refreshProject();
    } catch (error) {
      job = previous;
      if (!context.signal.aborted) {
        batchError.replaceChildren(...errorMessage(error));
        if (error.code === "conflict") {
          batchError.append(element("p", {}, "Reopen a changed source from Files, then select it again for the batch.",
            sources.some(row => row.inputs.size || row.libraries.size || row.results.size)
              ? " To accept a changed auxiliary file, clear its checkbox and select it again." : ""));
        }
        batchError.hidden = false;
      }
    } finally {
      starting = false;
      if (!context.signal.aborted) updateRun();
      flushRefresh();
    }
  }

  const cancel = button("Cancel batch", cancelJob);
  const reconnect = button("Reconnect", () => connect());
  const refresh = button("Refresh results", () => {
    context.command();
    refreshProject();
  });
  const openStudy = element("a", { class: "action", href: "#/study", hidden: "" }, "Open study");
  progressActions.append(openStudy, cancel, reconnect, refresh);

  function renderJob() {
    jobArea.hidden = jobLink.hidden = !job;
    editor.setBlocked(active(job) || starting);
    if (!job) return;
    const status = readable(job.status);
    if (jobStatus.textContent !== status) {
      jobStatus.textContent = status;
      jobStatus.dataset.tone = tone(job.status) ?? "";
    }
    const published = job.rows.filter(row => row.state === "published").length;
    const count = `${published} of ${job.rows.length} published`;
    if (jobCount.textContent !== count) jobCount.textContent = count;
    const current = job.rows.find(row => row.state === "started");
    const note = [
      disconnected ? (streamError || "Progress connection closed") : "",
      job.reason,
      active(job) && current ? `${current.name} · ${readable(current.stage ?? current.state)}` : "",
    ].filter(Boolean).join(" · ");
    if (jobNote.textContent !== note) jobNote.textContent = note;
    jobNote.hidden = !note;
    const summary = ["Batch", status, count, disconnected ? (streamError || "Progress connection closed") : ""]
      .filter(Boolean).join(" · ");
    if (jobLink.textContent !== summary) jobLink.textContent = summary;
    if (jobDetails.open) renderJobDetails();
    openStudy.hidden = !published;
    cancel.hidden = !active(job);
    cancel.disabled = cancelling || job.status !== "running";
    reconnect.hidden = !disconnected || !active(job);
    refresh.hidden = active(job) && !disconnected;
  }

  function renderJobDetails() {
    if (!job || !jobDetails.open) return;
    jobLocation.set(job.location ?? "");
    jobRows.replaceChildren(...job.rows.map(row => element("li", {},
      element("strong", {}, row.name),
      element("span", { "data-tone": tone(row.status) }, [row.stage, row.state, row.status]
        .filter(Boolean).map(readable).join(" · ")))));
  }

  function stopWatching() {
    clearTimeout(retryTimer);
    watch?.abort();
    watch = undefined;
    disconnected = false;
    streamError = "";
  }

  function maybeOpenDemo() {
    const selection = project?.selection;
    if (!followDemo || active(job) || editor.dirty() || editor.source || !selection) return;
    const { row_id: row, question, case_index, study_index, run_index } = selection;
    if (case_index != null && context.hasView("cases")) {
      openChecked(row, question, { case: { row, question, offset: case_index } }, "cases");
    } else if (study_index != null && run_index != null && context.hasView("timeline")) {
      openChecked(row, question, { time: { study_index, run_index } }, "timeline");
    }
  }

  function accept(snapshot) {
    if (snapshot.id !== job?.id || snapshot.revision <= job.revision) return;
    const published = new Set(job.rows.filter(row => row.state === "published").map(row => row.id));
    job = snapshot;
    disconnected = false;
    renderJob();
    if (!active(snapshot)) {
      stopWatching();
      // The shell reads the project when a job it follows ends.
      if (context.following !== snapshot.id) refreshProject();
    } else if (snapshot.rows.some(row => row.state === "published" && !published.has(row.id))) {
      refreshProject();
    }
  }

  async function connect(retry = false) {
    if (!active(job) || watch || context.following === job.id) return;
    clearTimeout(retryTimer);
    const operation = new AbortController();
    watch = operation;
    const id = job.id;
    try {
      for await (const snapshot of context.stream(`/jobs/${encodeURIComponent(id)}/events`, { signal: operation.signal })) {
        if (operation.signal.aborted || context.signal.aborted || id !== job?.id) return;
        const reconnected = disconnected;
        disconnected = false;
        streamError = "";
        accept(snapshot);
        if (!active(job)) return;
        if (reconnected) renderJob();
      }
    } catch (error) {
      if (!operation.signal.aborted && !context.signal.aborted && id === job?.id) streamError = error.message;
    } finally {
      if (watch === operation) watch = undefined;
    }
    if (operation.signal.aborted || context.signal.aborted || id !== job?.id || !active(job)) return;
    disconnected = true;
    renderJob();
    if (!retry) retryTimer = setTimeout(() => connect(true), 1000);
  }

  async function cancelJob() {
    if (cancelling || job?.status !== "running") return;
    const id = job.id;
    if (document.activeElement === cancel) root.querySelector("#project-progress-heading").focus();
    context.command();
    cancelling = true;
    renderJob();
    try {
      const snapshot = await context.request(`/jobs/${encodeURIComponent(id)}/cancel`, {});
      accept(snapshot);
    } catch (error) {
      report(error);
    } finally {
      cancelling = false;
      if (!context.signal.aborted) renderJob();
    }
  }

  updateProject(project, { publish: false });
  const requested = knownFiles.get(context.requestedSource);
  if (requested) openSource(requested);
  else if (context.requestedSource) report(new Error("The linked file is not in this project."));
  if (active(job) && context.following !== job.id) {
    connect();
    refreshProject();
  }
  return () => {
    stopWatching();
    selectionRead?.abort();
  };
}
