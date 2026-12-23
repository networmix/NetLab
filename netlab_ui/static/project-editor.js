import { chooser, element } from "./dom.js";
import { createAnswer } from "./project-answer.js";
import { sameInputs } from "./project-evidence.js";
import { createPreview, previewDelta } from "./project-preview.js";

export function auxiliaryPayload({ inputs, libraries, results }) {
  return { inputs: [...inputs.values()], libraries: [...libraries.values()], results: [...results.values()] };
}

const emptyInputs = () => ({ inputs: [], libraries: [], results: [] });
const formatOf = name => name?.endsWith(".json") ? "json" : "yaml";
const simpleName = name => name && !name.startsWith(".") && !/[\\/]/.test(name);
const decisions = {
  stale: "This place belongs to an earlier draft.",
  hidden: "Open the source to see this place.",
  "external-source": "This place belongs to a different source.",
  "unknown-location": "The SDK cannot establish a location in this source.",
  "unresolved-path": "The path cannot be confirmed in this source.",
  "coordinate-mismatch": "The location and path point to different places.",
};

function previewReferences({ topology }) {
  return {
    nodes: topology.nodes.map(node => node.address),
    sites: topology.physical.filter(item => item.ends === null).map(item => item.address),
    links: topology.wires.map(wire => wire.identity[0]),
    demands: topology.demands.map(demand => demand.address),
  };
}

export function createEditor(context, {
  button, inputChoices, auxiliariesFor, onSaved, onSaveFinished, onPreview, onState, run, batchNotice, batchError,
}) {
  const title = element("h2", { id: "project-source-heading", tabindex: "-1" });
  const name = element("input", { id: "project-source-name", type: "text", spellcheck: "false" });
  const nameField = element("label", { class: "project-field", for: name.id },
    element("span", { class: "field-label" }, "File name"), name);
  const info = element("p", { role: "status", class: "project-validation", "aria-label": "Source validation" });
  const fileState = element("span", { class: "project-file-state" });
  const identity = element("div", { class: "project-source-identity" });
  const identityLabel = element("summary", {}, "Source revision");
  const sourceDetails = element("details", { class: "project-source-details" }, identityLabel, identity);
  const errorBox = element("p", { class: "project-error", role: "alert", hidden: "" });
  const inputs = element("div", { class: "project-source-inputs" });
  const host = element("div", { class: "project-source-host" });
  const readOnlyDetails = element("div", { class: "project-source-information", hidden: true });
  const sourcePanel = element("div", { class: "project-source-panel" }, nameField, host, inputs, readOnlyDetails);
  const previewButton = button("Preview", () => {
    context.command();
    schedule({ immediate: true, explicit: true });
  });
  const save = button("Save", submitSave);
  const reopen = button("Reopen source", reload);
  reopen.hidden = true;
  const showDiagnostic = button("Show source diagnostics", () => showText(true));
  showDiagnostic.hidden = true;
  const placeNotice = element("p", { class: "project-muted project-place-status", role: "status", "aria-label": "Source location" });
  const modes = new Map();
  const modeGroup = element("div", { class: "project-mode-buttons", role: "group", "aria-label": "Source view" });
  const compactToggle = button("Show network", () => {
    compactPanel = compactPanel === "source" ? "network" : "source";
    if (compactPanel === "network") flushScheduled();
    else resumeScheduled();
    update();
  });
  compactToggle.classList.add("project-compact-toggle");
  const preview = createPreview({ button, signal: context.signal, reveal });
  const answer = createAnswer(context);
  const answerButton = button("Previous answer", () => showAnswer(!answerShown));
  const rowChoice = element("div", { class: "project-row-choice" });
  const panels = element("div", { class: "project-source-panes" }, sourcePanel, preview.root, answer.root);
  const heading = element("div", { class: "project-editor-heading" },
    element("div", { class: "project-source-label" }, title),
    element("div", { class: "project-view-controls" }, modeGroup, compactToggle, answerButton),
    element("div", { class: "project-source-actions" },
      element("div", { role: "group", "aria-label": "Source actions" }, previewButton, save), run));
  const toolbarStatus = element("div", { class: "project-toolbar-status" }, rowChoice, sourceDetails, batchNotice);
  // Syntax, model check and draft state, shown in the status line.
  const statusFields = element("div", { class: "project-status-fields" }, info, fileState);
  const root = element("section", { class: "project-panel project-editor", "aria-label": "Source workbench", hidden: "" },
    heading, toolbarStatus, element("div", { class: "project-notices" }, reopen, showDiagnostic, placeNotice, errorBox, batchError),
    statusFields, panels);
  const compact = window.matchMedia("(max-width: 768px)");

  let source;
  let editor;
  let loaded;
  let inventory = [];
  let mode = "split";
  let modeChosen = false;
  let compactPanel = "source";
  let batchVisible = false;
  let answerShown = false;
  // The previewed row of a study, and the rows its last accepted preview declared.
  let row = 0;
  let rows;
  let saving = false;
  let moving = false;
  let blocked = false;
  let inputPending = false;
  let accepted;
  let phase = "loading";
  let message = "";
  let hasDiagnostics = false;
  let conflict = false;
  let sequence = 0;
  let requestNumber = 0;
  let timer;
  let pending;
  let active;
  const baselines = new Map();

  for (const [id, label] of [["model", "Model"], ["split", "Split"], ["network", "Network"]]) {
    const control = button(label, () => setMode(id));
    modes.set(id, control);
    modeGroup.append(control);
  }

  compact.addEventListener("change", () => {
    const focus = document.activeElement;
    if (compact.matches && mode === "split" && preview.root.contains(focus)) compactPanel = "network";
    update();
    if (textVisible()) resumeScheduled();
    else if (networkVisible()) flushScheduled();
  }, { signal: context.signal });

  function dirty() {
    return Boolean(source && ((loaded && editor.getSnapshot().text !== source.text) || (!source.id && name.value)));
  }

  function textVisible() {
    return mode !== "network" && !(mode === "split" && compact.matches && compactPanel === "network");
  }

  function networkVisible() {
    return mode === "network" || mode === "split" && (!compact.matches || compactPanel === "network");
  }

  function update() {
    const editing = Boolean(source);
    const readOnly = source?.text === null;
    const newFile = editing && !source.id;
    const prefix = context.project.new_model_prefix;
    root.hidden = !editing && !batchVisible;
    const headingText = source?.name || (editing ? "New model" : "Project batch");
    if (title.textContent !== headingText) title.textContent = headingText;
    const unsaved = dirty();
    fileState.dataset.unsaved = String(unsaved);
    const fileLabel = unsaved ? "Unsaved" : source?.id ? "Saved" : "New file";
    if (fileState.textContent !== fileLabel) fileState.textContent = fileLabel;
    modeGroup.hidden = !editing || readOnly;
    compactToggle.hidden = !editing || readOnly || mode !== "split" || !compact.matches;
    compactToggle.textContent = compactPanel === "source" ? `Show ${context.view.toLowerCase()}` : "Show source";
    modeGroup.dataset.mode = mode;
    for (const [id, control] of modes) control.setAttribute("aria-pressed", String(mode === id));
    panels.dataset.mode = mode;
    panels.dataset.compactPanel = compactPanel;
    panels.hidden = !editing;
    sourcePanel.hidden = !editing || !readOnly && !textVisible();
    host.hidden = readOnly;
    readOnlyDetails.hidden = !readOnly;
    answerButton.hidden = !source?.study;
    answerButton.setAttribute("aria-pressed", String(answerShown));
    answer.root.hidden = !editing || !answerShown || !networkVisible();
    preview.root.hidden = !editing || readOnly || answerShown || !networkVisible();
    nameField.hidden = Boolean(source?.id);
    name.readOnly = saving || moving;
    editor?.setView({ mode, visible: editing && !readOnly && textVisible(), readOnly: saving || moving });
    previewButton.hidden = !source?.id || readOnly;
    previewButton.disabled = !loaded || saving || moving || inputPending;
    save.hidden = !editing || readOnly;
    save.disabled = !loaded || saving || moving || blocked || inputPending || conflict || context.foreign || (newFile && (!name.value || !prefix));
    reopen.hidden = !source?.id || !conflict;
    reopen.disabled = saving || moving || inputPending;
    showDiagnostic.hidden = !hasDiagnostics || textVisible();
    const snapshot = loaded ? editor.getSnapshot() : null;
    statusFields.hidden = sourceDetails.hidden = !editing;
    info.dataset.previewState = phase;
    info.dataset.draftVersion = snapshot?.version ?? "";
    info.dataset.previewRequest = requestNumber || "";
    info.dataset.sourceId = source?.id ?? "";
    info.dataset.sourceRevision = source?.revision ?? "";
    if (info.textContent !== message) info.textContent = message;
    const label = newFile ? "Save location" : "Source revision";
    if (identityLabel.textContent !== label) {
      sourceDetails.open = false;
      identityLabel.textContent = label;
    }
    const origin = source?.id ? `${source.source}. Saved revision ${source.revision}. Draft ${snapshot?.version ?? "unknown"}.${requestNumber ? ` Check ${requestNumber}.` : ""}`
      : prefix ? prefix + (simpleName(name.value) ? name.value : "") : "This folder does not allow creating a model.";
    if (identity.textContent !== origin) identity.textContent = origin;
    onState();
  }

  function drawRows() {
    rowChoice.replaceChildren(rows?.length > 1
      ? chooser("Previewed row", "row", rows.map((item, index) => [String(index), `${item.name}: ${item.label}`]), String(row), value => {
        row = Number(value);
        schedule({ immediate: true, explicit: true });
      }) : "");
  }

  function showAnswer(next) {
    if (next && !context.showPanel("network")) return;
    answerShown = next;
    if (next) {
      mode = "split";
      compactPanel = "network";
      answer.show();
    }
    update();
  }

  function setMode(next) {
    // Network shows this draft's preview in place of the view beside the source.
    if (next === "network" && !context.showPanel("network")) return;
    modeChosen = true;
    if (mode === next) return;
    mode = next;
    if (next === "network") flushScheduled();
    else if (textVisible()) resumeScheduled();
    update();
  }

  function showText(focus = false) {
    if (mode === "network") mode = "split";
    compactPanel = "source";
    update();
    if (focus) editor?.focus();
  }

  function reveal(reading, kind) {
    const current = accepted;
    if (!current || !reading || reading.status === "unknown") {
      placeNotice.textContent = "The SDK cannot establish a place for this field in the source.";
      return;
    }
    const sameSource = reading.places.filter(place => place.source === current.snapshot.file.source);
    if (!sameSource.length) {
      const external = reading.places.map(place => place.source).filter(Boolean);
      placeNotice.replaceChildren(external.length ? decisions["external-source"] : decisions["unknown-location"],
        ...[...new Set(external)].map(path => element("span", {}, path)));
      return;
    }
    const targetKind = reading.status === "shared" ? "declaration" : kind;
    const before = { mode, compactPanel, focus: document.activeElement };
    showText();
    function visit(places) {
      if (accepted !== current) return;
      const result = editor.reveal({ snapshot: current.snapshot, places, kind: targetKind });
      const outcome = result.status;
      const output = outcome === "choose" ? [
        "Choose a location. ",
        ...result.places.map(place => button(`Line ${place.line}, column ${place.column}`, () => visit([place]))),
      ] : outcome === "revealed"
        ? [reading.status === "shared" ? "Shared declaration." : ""]
        : [decisions[result.reason], ...places.map(place => element("span", {}, place.source ?? ""))];
      placeNotice.replaceChildren(...output);
      if (outcome === "choose") placeNotice.querySelector("button")?.focus();
      if (outcome === "unavailable") {
        ({ mode, compactPanel } = before);
        update();
        before.focus?.focus({ preventScroll: true });
      }
    }
    visit(sameSource);
  }

  function publishEvidence(savedOnly = false) {
    if (context.signal.aborted) return;
    if (!source?.id) {
      if (context.draftEvidence) context.setDraftEvidence(null);
      return;
    }
    const { id, kind, source: path, revision, sha256 } = source;
    const previewEvidence = savedOnly ? undefined : accepted?.response.provenance;
    const unsaved = !savedOnly && dirty();
    const prior = context.draftEvidence;
    if (prior?.saved.id === id && prior.saved.revision === revision &&
      prior.preview === previewEvidence && prior.dirty === unsaved) return;
    context.setDraftEvidence({ saved: { id, kind, source: path, revision, sha256 },
      preview: previewEvidence, dirty: unsaved });
  }

  function clearCheck({ cancelActive = false, reset = false, keepEvidence = false } = {}) {
    clearTimeout(timer);
    pending = undefined;
    if (active && (cancelActive || !active.sent)) active.controller.abort();
    requestNumber = 0;
    accepted = undefined;
    hasDiagnostics = false;
    placeNotice.replaceChildren();
    errorBox.hidden = true;
    if (loaded) editor.setSDK({ snapshot: editor.getSnapshot() });
    preview.hide({ reset });
    if (!keepEvidence) publishEvidence();
  }

  function capture() {
    return {
      source,
      snapshot: editor.getSnapshot(),
      groups: source.id ? auxiliaryPayload(auxiliariesFor(source.id)) : emptyInputs(),
    };
  }

  function current(operation) {
    if (context.signal.aborted || !loaded || source !== operation.source
      || editor.getSnapshot() !== operation.snapshot || (operation.number && requestNumber !== operation.number)) return false;
    if (operation.creation && (name.value !== operation.creation.name ||
      context.project.new_model_prefix !== operation.creation.prefix)) return false;
    return sameInputs(operation.groups, source.id ? auxiliaryPayload(auxiliariesFor(source.id)) : emptyInputs());
  }

  function showError(action, error, operation) {
    phase = error.code === "busy" ? "busy" : error.code === "conflict" ? "conflict" : "refused";
    const issues = error.issues ?? [];
    const dependencyChanged = phase === "conflict" && issues.some(issue => issue.rule === "input-changed");
    conflict = phase === "conflict" && !dependencyChanged && !operation.creation;
    hasDiagnostics = Boolean(issues.length);
    message = phase === "busy" ? "Workspace busy. Retry when available."
      : dependencyChanged ? "A selected input changed." : hasDiagnostics ? "SDK found source issues." : `${action} failed.`;
    const destination = action === "Save" ? operation.creation?.path : undefined;
    const submittedSource = destination && issues.some(issue => issue.places?.some(place => place.source === destination))
      ? destination : undefined;
    editor.setSDK({ snapshot: operation.snapshot, issues, action, submittedSource });
    if (phase !== "busy" && !hasDiagnostics) {
      errorBox.textContent = error.message;
      errorBox.hidden = false;
    }
    if (hasDiagnostics) {
      const place = issues.flatMap(issue => issue.places ?? [])
        .find(place => place.source === (submittedSource ?? operation.snapshot.file.source) && place.line > 0);
      preview.describeEmpty(dependencyChanged ? "Select the changed input again to update the preview."
        : place ? `Fix line ${place.line} to update the preview.` : "Resolve the source issues to update the preview.");
    } else {
      preview.describeEmpty("The SDK could not update the preview.");
    }
  }

  function schedule({ immediate = false, explicit = false, preserveConflict = false } = {}) {
    clearCheck();
    if (!preserveConflict) conflict = false;
    if (!source?.id || !loaded) {
      phase = "unverified";
      message = "Save to preview.";
      preview.describeEmpty("Save this source before previewing it.");
      update();
      return;
    }
    const operation = { ...capture(), number: ++sequence, explicit: explicit || networkVisible(), ready: immediate };
    requestNumber = operation.number;
    pending = operation;
    phase = "pending";
    message = "Preview pending.";
    preview.describeEmpty("Waiting to check this draft.");
    update();
    if (immediate) dispatch();
    else resumeScheduled();
  }

  function resumeScheduled() {
    if (!pending || (!textVisible() && !pending.explicit)) return;
    clearTimeout(timer);
    if (pending.ready) dispatch();
    else timer = setTimeout(() => {
      if (!pending) return;
      pending.ready = true;
      dispatch();
    }, 240);
  }

  function flushScheduled() {
    if (!pending) return;
    clearTimeout(timer);
    pending.explicit = true;
    pending.ready = true;
    dispatch();
  }

  async function dispatch() {
    if (!pending?.ready || active || saving || moving || inputPending || (!pending.explicit && !textVisible())) return;
    const operation = pending;
    pending = undefined;
    if (!current(operation)) return;
    operation.controller = new AbortController();
    active = operation;
    phase = "checking";
    message = "Checking draft…";
    preview.describeEmpty("Checking this draft with the SDK…");
    update();
    const { file, text } = operation.snapshot;
    const body = { id: file.id, revision: file.revision, text, ...operation.groups, ...(row ? { row } : {}) };
    try {
      const response = await context.request("/preview", body,
        { signal: operation.controller.signal, onDispatch: () => { operation.sent = true; } });
      if (!current(operation)) return;
      const { source: verified } = response.provenance;
      if (file.id !== verified.id || file.revision !== verified.revision || file.source !== verified.source ||
        operation.source.kind !== verified.kind ||
        !sameInputs(operation.groups, response.provenance)) {
        throw new Error("The returned preview identifies different inputs. Retry the preview.");
      }
      const shownRow = `${file.id} ${row}`;
      const baseline = baselines.get(shownRow);
      const difference = previewDelta(baseline, response);
      const entry = { snapshot: operation.snapshot, response, body };
      preview.render(response, difference, readAccepted(entry));
      editor.setSDK({ snapshot: operation.snapshot, references: previewReferences(response) });
      baselines.set(shownRow, response);
      if (JSON.stringify(rows) !== JSON.stringify(response.rows)) {
        rows = response.rows;
        drawRows();
      }
      accepted = entry;
      phase = "accepted";
      message = "Preview accepted";
      conflict = false;
      if (!dirty()) onPreview(source, response.questions, operation.groups, response.rows);
      publishEvidence();
    } catch (error) {
      if (!current(operation) || operation.controller.signal.aborted) return;
      // A later command replaced this check; check the same draft again.
      if (!error.superseded) showError("Preview", error, operation);
      else if (!pending) pending = { ...operation, ready: true, sent: false };
    } finally {
      if (active === operation) active = undefined;
      if (!context.signal.aborted) {
        if (current(operation)) update();
        dispatch();
      }
    }
  }

  // Later reads of an accepted preview send its exact checked request: id, revision, text and inputs.
  // The server rebuilds provenance; a preview frame must name the same provenance as the accepted one.
  function readAccepted({ body, response }) {
    return async (path, fields, signal) => {
      const reply = await context.request(path, { ...body, ...fields }, { signal });
      if (path === "/preview" && JSON.stringify(reply.provenance) !== JSON.stringify(response.provenance)) {
        throw new Error("The returned preview identifies different inputs. Retry the preview.");
      }
      return reply;
    };
  }

  function refreshInputs() {
    const expanded = new Set(Array.from(inputs.children).filter(field => field.open).map(field => field.dataset.label));
    inputs.replaceChildren();
    editor?.setInventory(inventory);
    if (!source?.id) return;
    const opened = source;
    const selected = auxiliariesFor(opened.id);
    for (const [label, entries, kinds] of [
      ...(opened.kind === "recipe" || opened.study ? [["Recipe inputs", selected.inputs, ["model", "input"]]] : []),
      ["Libraries", selected.libraries, ["model"]],
      ["Table inputs", selected.results, ["model"]],
    ]) {
      const field = inputChoices(label, entries, kinds, opened.id);
      field.dataset.label = label;
      field.open = expanded.has(label);
      inputs.append(field);
    }
  }

  async function open(next, { keepMode = false, keepEvidence = false } = {}) {
    if (source?.id !== next?.id) {
      row = 0;
      rows = undefined;
      drawRows();
      answerShown = false;
      answer.reset();
    }
    source = next;
    loaded = false;
    clearCheck({ cancelActive: true, reset: true, keepEvidence });
    preview.describeEmpty("Opening the source…");
    conflict = false;
    name.value = "";
    inputs.replaceChildren();
    if (!next) {
      update();
      return;
    }
    if (!keepMode) {
      mode = next.id ? "split" : "model";
      modeChosen = false;
      compactPanel = "source";
    }
    if (next.text === null) {
      mode = "model";
      phase = "accepted";
      message = `Opened read-only · ${next.size.toLocaleString()} bytes`;
      readOnlyDetails.replaceChildren(element("h3", {}, "Questions"),
        next.questions?.length ? element("ul", {}, ...next.questions.map(question =>
          element("li", {}, `${question.name} · ${question.type}`)))
          : element("p", {}, "No questions in this source."));
      onPreview(next, next.questions ?? [], auxiliaryPayload({ inputs: new Map(), libraries: new Map(), results: new Map() }));
      update();
      return;
    }
    phase = "loading";
    message = "Opening source…";
    update();
    try {
      if (!editor) {
        const { createModelEditor } = await import("./model-editor.js");
        if (source !== next || context.signal.aborted) return;
        editor = createModelEditor(host, { onChange: () => schedule({ preserveConflict: conflict }) });
        statusFields.prepend(editor.syntaxStatus);
      }
      editor.setDocument({ file: { id: next.id ?? null, source: next.source ?? null, revision: next.revision ?? null },
        text: next.text, format: formatOf(next.name) });
      loaded = true;
      refreshInputs();
      schedule({ immediate: true, explicit: !textVisible() });
      if (!moving) focusSource();
    } catch (error) {
      if (source !== next || context.signal.aborted) return;
      phase = "refused";
      message = "Could not open the editor.";
      errorBox.textContent = error.message;
      errorBox.hidden = false;
      update();
    }
  }

  function leave() {
    return !dirty() || window.confirm("Discard unsaved source changes?");
  }

  async function reload() {
    if (!source?.id || saving || moving || inputPending || context.opening || !leave()) return;
    const opened = source;
    await context.open(async () => {
      setMoving(true, true);
      try {
        const next = await context.request("/source", { id: opened.id });
        if (source !== opened) return;
        onSaved(next);
        await open(next, { keepMode: true });
      } catch (error) {
        if (!context.signal.aborted && source === opened) {
          phase = "conflict";
          message = "Could not reopen the source.";
          errorBox.textContent = error.message;
          errorBox.hidden = false;
        }
      }
    });
    if (source !== opened) focusSource();
  }

  async function submitSave() {
    if (save.disabled || !source || !loaded) return;
    context.command();
    saving = true;
    const operation = capture();
    const { file, text } = operation.snapshot;
    const payload = file.id ? { id: file.id, revision: file.revision, text, ...operation.groups }
      : { name: name.value, text, new_model_prefix: context.project.new_model_prefix };
    if (!file.id) {
      const prefix = payload.new_model_prefix;
      operation.creation = { name: payload.name, prefix,
        path: prefix && simpleName(payload.name) ? prefix + payload.name : undefined };
    }
    clearCheck({ cancelActive: true });
    phase = "saving";
    message = "Saving with SDK validation…";
    update();
    let saved = false;
    try {
      const response = await context.request("/save", payload);
      if (!current(operation)) return;
      const creation = operation.creation;
      const matched = creation
        ? Boolean(creation.path) && response.source === creation.path && response.name === creation.name &&
          response.kind === "model" && typeof response.id === "string"
        : response.id === file.id && response.source === file.source && response.kind === source.kind;
      if (!matched || !response.id || !response.revision || response.text !== text ||
        !editor.setBaseRevision(operation.snapshot, response)) {
        throw new Error(creation ? "The save response does not match the requested destination."
          : "The saved response identifies a different source buffer.");
      }
      source = response;
      if (!file.id && !modeChosen) {
        mode = "split";
        compactPanel = "source";
      }
      name.value = "";
      conflict = false;
      phase = "saved";
      message = "Saved.";
      saved = true;
      publishEvidence();
      onSaved(response);
      refreshInputs();
      await onSaveFinished();
    } catch (error) {
      if (current(operation)) showError("Save", error, operation);
    } finally {
      saving = false;
      if (!context.signal.aborted) {
        update();
        if (saved) schedule();
        else dispatch();
      }
    }
  }

  function setMoving(value, invalidate = false) {
    moving = value;
    if (invalidate && source && loaded) {
      clearCheck({ cancelActive: true, keepEvidence: true });
      phase = "unverified";
      message = "Opening source…";
    } else if (!moving && phase === "unverified" && source?.id) {
      message = "Choose Preview to check this source.";
    }
    if (!context.signal.aborted) {
      update();
      if (!moving) dispatch();
    }
  }

  function checkInput() {
    if (!loaded) return;
    clearCheck();
    phase = "pending";
    message = "Checking input…";
    preview.describeEmpty("Waiting for the selected input.");
    update();
  }

  function refuseInput() {
    if (!loaded) return;
    phase = "unverified";
    message = "Choose Preview to check the selected inputs.";
    preview.describeEmpty("The input could not be opened.");
    update();
  }

  function focusSource() {
    if (!loaded || !source) return;
    if (!source.id) name.focus();
    else if (textVisible()) editor.focus();
  }

  name.addEventListener("input", () => {
    if (!loaded) return;
    editor.setFormat(formatOf(name.value));
    schedule();
  });
  root.addEventListener("keydown", event => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s" && !save.hidden) {
      event.preventDefault();
      submitSave();
    }
  });
  context.on("opening", () => setMoving(context.opening));
  // A chosen view beside the source is shown: Model widens to Split, one narrow panel shows the view.
  context.on("view", () => {
    answerShown = false;
    if (mode === "model") mode = "split";
    compactPanel = "network";
    flushScheduled();
    update();
  });
  // The server's project may differ from the one shown: the last preview no longer stands for it.
  context.on("stale", () => {
    if (loaded && source?.id) {
      clearCheck({ cancelActive: true });
      phase = "unverified";
      message = "Choose Preview to check this source.";
    }
    update();
  });
  context.signal.addEventListener("abort", () => {
    clearTimeout(timer);
    pending = undefined;
    active?.controller.abort();
    editor?.destroy();
  }, { once: true });

  return {
    root, dirty, leave, open, setMoving, checkInput, refuseInput, focus: focusSource,
    get source() { return source; },
    get busy() { return saving; },
    get saving() { return saving; },
    filesChanged(names) {
      inventory = names;
      if (loaded) refreshInputs();
    },
    inputsChanged() { if (loaded) schedule(); },
    destinationChanged() { if (source && !source.id && loaded) schedule(); },
    setInputPending(value) {
      inputPending = Boolean(value);
      update();
      if (!inputPending) dispatch();
    },
    setBlocked(value) { blocked = value; update(); },
    setBatchVisible(value) { batchVisible = value; root.hidden = !source && !value; },
    discardDraftEvidence() {
      if (source?.id && dirty()) publishEvidence(true);
    },
    resetProject() {
      baselines.clear();
      open(null);
    },
  };
}
