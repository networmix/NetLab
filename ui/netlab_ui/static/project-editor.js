import { element } from "./dom.js";
import { mountTopology, projectDrawing } from "./topology.js";

export function auxiliaryPayload({ inputs, libraries, results }) {
  return { inputs: [...inputs.values()], libraries: [...libraries.values()], results: [...results.values()] };
}

export function createEditor(context, { button, inputChoices, auxiliariesFor, onSaved, onSaveFinished, onPreview, onState }) {
  const title = element("h2", { tabindex: "-1" }, "Source");
  const name = element("input", { id: "project-source-name", type: "text", spellcheck: "false" });
  const nameField = element("label", { class: "project-field", for: name.id },
    element("span", { class: "field-label" }, "File name"), name);
  const text = element("textarea", { id: "project-source-text", spellcheck: "false",
    autocapitalize: "off", autocomplete: "off", wrap: "off", rows: "13" });
  const info = element("span", { role: "status", class: "project-muted" });
  const inputs = element("div", {});
  const errorBox = element("div", { class: "project-error", role: "alert", hidden: true });
  const previewBox = element("section", { class: "project-preview", hidden: true });
  const preview = button("Preview", () => submit("preview"));
  const save = button("Save", () => submit("save"), "action--primary");
  const reopen = button("Reopen source", reload);
  reopen.hidden = true;
  const root = element("section", { class: "project-panel project-editor", hidden: true },
    title, nameField,
    element("label", { class: "visually-hidden", for: text.id }, "Source text"),
    text, inputs,
    element("div", { class: "project-actions" }, preview, save, reopen, info),
    errorBox, previewBox);

  let source;
  let initialText = "";
  let busy = false;
  let saving = false;
  let blocked = false;
  let moving = false;
  let inputPending = "";
  let feedback = "";
  let output;
  let previewLifetime;
  context.signal.addEventListener("abort", clearPreview, { once: true });

  function dirty() {
    return !!source && (text.value !== initialText || (!source.id && !!name.value));
  }

  function update() {
    root.hidden = !source;
    nameField.hidden = !!source?.id;
    name.readOnly = text.readOnly = busy || moving;
    save.disabled = busy || blocked || moving || !!inputPending;
    preview.hidden = !source?.id;
    preview.disabled = busy || moving || !!inputPending;
    reopen.disabled = busy || moving || !!inputPending;
    const idle = [dirty() ? "Unsaved changes" : "", feedback].filter(Boolean).join(" · ");
    info.textContent = inputPending || (busy ? "Checking source…" : idle);
    onState();
  }

  function clearFeedback() {
    errorBox.hidden = reopen.hidden = true;
    feedback = "";
    clearPreview();
  }

  function clearPreview() {
    previewLifetime?.abort();
    previewLifetime = undefined;
    previewBox.hidden = true;
    previewBox.replaceChildren();
    output = undefined;
  }

  function renderPreview(response) {
    const { topology, questions } = response;
    const count = (amount, label) => `${amount} ${label}${amount === 1 ? "" : "s"}`;
    const summary = [
      count(topology.nodes.length, "node"), count(topology.wires.length, "link"),
      count(topology.demands.length, "demand"),
    ].join(" · ");
    previewBox.replaceChildren(element("h3", {}, "Preview"),
      element("p", { class: "project-muted" }, summary),
      questions.length ? element("ul", {}, ...questions.map(question => element("li", {},
        element("span", {}, question.name), element("small", { class: "project-muted" }, question.type))))
        : element("p", {}, "No questions in this source."));
    previewBox.hidden = false;

    const drawing = projectDrawing(topology, [], topology.demands[0]?.sources[0] ?? null, null);
    const layers = [
      { layer: "logical", title: "Logical topology", graph: drawing.logical, start: drawing.logicalStart },
      { layer: "physical", title: "Physical topology", graph: drawing.physical, start: drawing.physicalStart },
    ].filter(({ graph }) => graph.nodes.length || graph.edges.length);
    if (!layers.length) return;

    const picker = element("select", {}, element("option", { value: "" }, "None"));
    const diagrams = element("div", { class: "project-preview-diagrams" });
    previewBox.append(element("div", { class: "project-preview-tools" },
      element("p", { class: "project-muted" }, "Topology before solving"),
      element("label", { class: "project-field" }, element("span", { class: "field-label" }, "Highlight object"), picker)),
    diagrams);
    previewLifetime = new AbortController();
    const { signal } = previewLifetime;
    const renderers = [];
    function select(id) {
      picker.value = id;
      for (const renderer of renderers) renderer.highlight(id || null);
    }
    picker.addEventListener("change", () => select(picker.value), { signal });
    for (const { layer, title, graph, start } of layers) {
      const group = element("optgroup", { label: title });
      for (const item of graph.nodes) {
        group.append(element("option", { value: item.id }, `${layer === "logical" ? "Node" : "Site"} ${item.label}`));
      }
      for (const item of graph.edges) {
        group.append(element("option", { value: item.id }, `${layer === "logical" ? "Link" : "Carrier"} ${item.label}`));
      }
      picker.append(group);
      const renderer = mountTopology(diagrams, { layer, title, signal, onSelect: select });
      renderers.push(renderer);
      renderer.render(graph, start);
    }
  }

  function refreshInputs() {
    const expanded = new Set(Array.from(inputs.children).filter(field => field.open).map(field => field.dataset.label));
    inputs.replaceChildren();
    if (!source?.id) return;
    const current = source;
    const selected = auxiliariesFor(current.id);
    const changed = () => {
      if (current !== source) return;
      clearFeedback();
      onPreview(current, null);
    };
    const labels = [
      ...(current.kind === "recipe" ? [["Recipe inputs", selected.inputs, ["model", "input"]]] : []),
      ["Libraries", selected.libraries, ["model"]],
      ["Table inputs", selected.results, ["model"]],
    ];
    for (const [label, entries, kinds] of labels) {
      const field = inputChoices(label, entries, changed, kinds, current.id);
      field.dataset.label = label;
      field.open = expanded.has(label);
      inputs.append(field);
    }
  }

  function show(next) {
    source = next;
    title.textContent = source?.name || "New model";
    text.value = source?.text ?? "";
    initialText = text.value;
    name.value = "";
    clearFeedback();
    refreshInputs();
    update();
  }

  function leave() {
    return !dirty() || window.confirm("Discard unsaved source changes?");
  }

  function draft() {
    if (text.value === initialText) return source.text;
    const original = source.text;
    return original.includes("\r\n") && !original.replaceAll("\r\n", "").includes("\n")
      ? text.value.replaceAll("\n", "\r\n") : text.value;
  }

  function jump(line, column) {
    const lines = text.value.split("\n", line + 1);
    const target = lines[line - 1];
    if (target === undefined) return;
    const characters = Array.from(target);
    const position = column > 0 ? column - 1 : 0;
    const start = lines.slice(0, line - 1).reduce((offset, item) => offset + item.length + 1, 0)
      + characters.slice(0, position).join("").length;
    const length = column > 0 ? (characters[position]?.length ?? 0) : 0;
    text.focus();
    text.setSelectionRange(start, start + length);
    text.scrollTop = Math.max(0, line - 3) * parseFloat(getComputedStyle(text).lineHeight);
  }

  function displayError(action, error, documentName) {
    const diagnostics = error.issues ?? [];
    const repeatsMessage = diagnostics.some(issue => issue.message?.trim() === error.message.trim());
    const issues = diagnostics.map(issue => element("li", {},
      element("p", {}, issue.message ?? issue.rule ?? "Source issue"),
      ...(issue.places ?? []).map(place => {
        const file = place.source ?? place.file;
        const { line, column } = place;
        const location = [file, line || null, column || null].filter(part => part != null).join(":");
        if (file === documentName && line > 0) {
          const label = column > 0 ? `Line ${line}, column ${column}` : `Line ${line}`;
          return button(label, () => jump(line, column));
        }
        return location ? element("span", { class: "value issue-place" }, location) : "";
      })));
    const inputsChanged = error.code === "conflict" && source?.id
      && Object.values(auxiliariesFor(source.id)).some(entries => entries.size);
    errorBox.replaceChildren(element("strong", {}, `${action} failed`),
      repeatsMessage ? "" : element("p", {}, error.message),
      inputsChanged ? element("p", {}, "If an auxiliary input changed, clear its checkbox and select it again.") : "",
      ...(issues.length ? [element("ul", { class: "issue-list" }, ...issues)] : []));
    errorBox.hidden = false;
    reopen.hidden = !(source?.id && error.code === "conflict");
  }

  async function reload() {
    if (!source?.id || busy || moving || inputPending || !leave()) return;
    busy = true;
    update();
    try {
      const next = await context.request("/source", { id: source.id });
      if (!context.signal.aborted) {
        show(next);
        feedback = "Source reopened";
        onPreview(next, null);
        onSaved(next);
        text.focus();
      }
    } catch (error) {
      if (!context.signal.aborted) displayError("Reopen", error, source.source ?? source.name);
    } finally {
      busy = false;
      if (!context.signal.aborted) update();
    }
  }

  async function submit(action) {
    if (busy || moving || inputPending || (action === "save" && blocked)) return;
    const current = source;
    const contents = draft();
    const body = current.id ? { id: current.id, revision: current.revision, text: contents,
      ...auxiliaryPayload(auxiliariesFor(current.id)) }
      : { name: name.value, text: contents };
    errorBox.hidden = reopen.hidden = true;
    feedback = "";
    if (action === "preview") clearPreview();
    busy = true;
    saving = action === "save";
    update();
    let savedSource;
    try {
      const response = await context.request(`/${action}`, body);
      if (context.signal.aborted || current !== source) return;
      if (action === "preview") {
        renderPreview(response);
        output = response;
        feedback = "Preview ready";
        if (!dirty()) onPreview(current, response.questions);
      } else {
        const checkedQuestions = output?.questions;
        show(response);
        feedback = "Source saved";
        if (checkedQuestions) onPreview(response, checkedQuestions);
        savedSource = response;
      }
    } catch (error) {
      if (!context.signal.aborted && current === source) {
        if (action === "preview" || error.code === "conflict") clearPreview();
        displayError(action === "save" ? "Save" : "Preview", error, current.source ?? current.name ?? body.name);
      }
    } finally {
      try {
        if (!context.signal.aborted && saving) {
          if (savedSource) onSaved(savedSource);
          await onSaveFinished();
        }
      } finally {
        busy = saving = false;
        if (!context.signal.aborted) update();
      }
    }
  }

  function edited() {
    clearFeedback();
    update();
  }

  text.addEventListener("input", edited);
  name.addEventListener("input", edited);
  root.addEventListener("keydown", event => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
      event.preventDefault();
      submit("save");
    }
  });

  return {
    root, dirty, leave,
    get source() { return source; },
    get busy() { return busy; },
    get saving() { return saving; },
    filesChanged: refreshInputs,
    inputsChanged() { clearFeedback(); refreshInputs(); },
    setInputPending(message) { inputPending = message; update(); },
    setBlocked(value) { blocked = value; update(); },
    setMoving(value) { moving = value; update(); },
    open(next) { show(next); if (next) (next.id ? text : name).focus(); },
  };
}
