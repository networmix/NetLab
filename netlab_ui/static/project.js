import { element, issueDetails } from "./dom.js";
import { auxiliaryPayload, createEditor } from "./project-editor.js";
import { sameInputs } from "./project-preview.js";

const active = job => job?.status === "running" || job?.status === "cancelling";
const readable = value => String(value ?? "Unavailable").replaceAll("_", " ");
const tones = new Map([
  ...["refused", "failed", "timeout"].map(value => [value, "danger"]),
  ["completed", "good"],
  ...["running", "started"].map(value => [value, "active"]),
  ...["cancelling", "cancelled"].map(value => [value, "caution"]),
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
  const noBatch = element("p", { class: "project-muted project-no-batch" }, "Check a file in Project files to run it.");
  // The batch in the status line: its state, and a way to its progress.
  const jobLink = button("", () => showRun(root.querySelector("#project-progress-heading")), "project-job-link");
  jobLink.hidden = true;
  context.footer.prepend(jobLink);

  root.replaceChildren(fileDisclosure, element("div", { class: "project-work" },
    editor.root, element("div", { class: "project-run-pane" }, noSource, noBatch, jobArea, batch)));

  // Changing the view keeps the source; work in flight still holds the workspace.
  context.beforeLeave(({ reason }) => {
    if (selectionNotice() || starting || cancelling || editor.saving || context.opening) return false;
    if (reason === "view-change") return true;
    if (reason === "unload") return !editor.dirty();
    return editor.leave();
  });
  context.on("opening", flushRefresh);
  context.on("read", () => {
    if (context.project === project) return;
    updateProject(context.project, { publish: false });
    if (active(job)) connect();
  });

  // The panel opens before its target takes focus.
  function showRun(target) {
    if (context.showPanel("run", true)) target.focus();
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

  context.on("project", () => {
    editor.resetProject();
    knownFiles.clear();
    batchSources.clear();
    previews.clear();
    auxiliarySelections.clear();
    inputRefusals.clear();
    batchError.hidden = true;
    fileDisclosure.open = true;
    syncSelection();
  });

  function updateProject(data, { publish = true, opened = false } = {}) {
    const limitsChanged = project?.limits?.solve_seconds !== data.limits?.solve_seconds
      || project?.limits?.build_seconds !== data.limits?.build_seconds;
    const destinationChanged = project?.new_model_prefix !== data.new_model_prefix;
    project = data;
    if (publish) context.setProject(data, opened);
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
      problem.hidden = true;
      try {
        const source = await readOpening("/source", { id: file.id });
        const opening = editor.open(source);
        // The list has served once a file is chosen in it. A file named by the link leaves the list as it is.
        if (control) fileDisclosure.open = false;
        await opening;
        return editor;
      } catch (error) {
        // With no source to show, the list is where to go on.
        if (!editor.source) fileDisclosure.open = true;
        if (error.name !== "AbortError") report(error);
        return control;
      }
    });
    opened();
    // Who is in the list by then stays there, unless the file was chosen in it.
    if (!context.signal.aborted && (control || !fileDisclosure.contains(document.activeElement))) target?.focus();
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

  // A folder is listed here. A record, a plan and an example have an answer, and its screen replaces this page.
  async function openEntry(body, file, control) {
    const folder = file?.kind === "folder";
    if (inputsLocked() || !folder && !editor.leave()) return;
    const opened = context.progress(`Opening ${file?.name ?? "example"}…`);
    const target = await context.open(async () => {
      if (!folder) editor.setMoving(true, true);
      problem.hidden = true;
      try {
        const data = file?.kind === "run" || file?.kind === "plan"
          ? await readOpening("/open", body)
          : await context.request("/open", body);
        if (!folder) {
          editor.open(null);
          context.showStudy();
          return undefined;
        }
        updateProject(data, { opened: true });
        return fileSummary;
      } catch (error) {
        if (context.signal.aborted) return undefined;
        if (error.name !== "AbortError") report(error);
        return control;
      }
    });
    opened();
    if (!context.signal.aborted) target?.focus({ preventScroll: true });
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
    batchError.hidden = true;
    updateRun();
    try {
      const started = await context.request("/jobs", study ? { study: common(study) } : { rows });
      stopWatching();
      job = started;
      renderJob();
      connect();
      showRun(root.querySelector("#project-progress-heading"));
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
  const openStudy = element("a", { class: "action", href: "#/study", hidden: "" }, "Open study");
  progressActions.append(openStudy, cancel, reconnect);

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

  function accept(snapshot) {
    if (snapshot.id !== job?.id || snapshot.revision <= job.revision) return;
    const published = new Set(job.rows.filter(row => row.state === "published").map(row => row.id));
    job = snapshot;
    disconnected = false;
    renderJob();
    if (!active(snapshot)) {
      stopWatching();
      refreshProject();
    } else if (snapshot.rows.some(row => row.state === "published" && !published.has(row.id))) {
      refreshProject();
    }
  }

  async function connect(retry = false) {
    if (!active(job) || watch) return;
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
  if (requested) {
    fileDisclosure.open = false;
    openSource(requested);
  } else if (context.requestedSource) report(new Error("The linked file is not in this project."));
  if (active(job)) {
    connect();
    refreshProject();
  }
}
