import { element } from "./dom.js";
import { lineDocument, sourceText } from "./editor-line-endings.js";
import { createSyntaxCheck, parseTree } from "./editor-syntax.js";
import {
  Compartment, EditorState, EditorView, HighlightStyle, SearchQuery, autocompletion,
  closeCompletion, closeSearchPanel, defaultKeymap, findNext, findPrevious,
  foldAll, foldGutter, foldKeymap, foldedRanges, getSearchQuery, history,
  highlightActiveLine, highlightActiveLineGutter, historyKeymap,
  insertCompletionText, isMap, isScalar, isSeq, isolateHistory, keymap, lineNumbers,
  openSearchPanel, redo, replaceAll, replaceNext, runScopeHandlers, search,
  searchKeymap, setSearchQuery, syntaxHighlighting, tags, undo, unfoldAll, unfoldEffect, yaml,
} from "./editor-deps.js";

const localOK = "Local syntax OK";
const colors = HighlightStyle.define([
  { tag: [tags.propertyName, tags.attributeName], color: "#254f62", fontWeight: "600" },
  { tag: [tags.string, tags.special(tags.string)], color: "#17633f" },
  { tag: [tags.number, tags.bool, tags.null], color: "#7a3d22" },
  { tag: tags.comment, color: "#536565", fontStyle: "italic" },
]);
const unlocated = {
  "external-source": "This location is in another source.",
  "unknown-location": "The source location is unknown.",
  "unresolved-path": "The path does not identify a unique value here.",
  "coordinate-mismatch": "The coordinates do not match this path.",
};

function sameKey(key, step) {
  if (!isScalar(key) || !key.range) return false;
  if (step?.type === "int") return typeof key.value === "bigint" && key.value.toString() === step.value;
  if (step?.type === "float") return typeof key.value === "number" && key.value === step.value;
  return (typeof step === "string" || typeof step === "boolean") && key.value === step;
}

function pathNode(tree, path) {
  let value = tree.contents;
  let key;
  for (const step of path) {
    if (isSeq(value) && Number.isSafeInteger(step?.position) && step.position >= 0
        && Object.keys(step).length === 1) {
      value = value.items[step.position];
      key = undefined;
    } else if (isMap(value)) {
      const pairs = value.items.filter(pair => sameKey(pair.key, step));
      if (pairs.length !== 1) return null;
      ({ key, value } = pairs[0]);
    } else {
      return null;
    }
  }
  return value?.range || key?.range ? { value, key } : null;
}

function pointOffset(doc, line, column) {
  if (!Number.isSafeInteger(line) || line < 1 || line > doc.lines
      || !Number.isSafeInteger(column) || column < 1) return null;
  const row = doc.line(line);
  let offset = row.from;
  let remaining = column - 1;
  for (const character of row.text) {
    if (remaining === 0) break;
    remaining -= 1;
    offset += character.length;
  }
  return remaining === 0 ? offset : null;
}

function location(doc, offset) {
  const line = doc.lineAt(offset);
  return `${line.number}:${[...doc.sliceString(line.from, offset)].length + 1}`;
}

function resolvePlace(doc, parsed, source, place, kind) {
  if (!source || !place?.source) return "unknown-location";
  if (place.source !== source) return "external-source";
  if (!place.line || !place.column) return "unknown-location";
  const point = pointOffset(doc, place.line, place.column);
  if (point === null) return "coordinate-mismatch";
  const path = place.key_path;
  if (!Array.isArray(path)) return "unresolved-path";
  if (!path.length) return kind === "point" ? [point, point] : "unresolved-path";
  if (!parsed) return "unresolved-path";
  const node = pathNode(parsed.tree, path);
  if (!node?.value?.range || (kind !== "point" && parsed.problem)) return "unresolved-path";

  const value = node.value.range;
  const key = node.key?.range;
  const inRange = range => range && point >= range[0] && point < range[1];
  if (!inRange(key) && point !== value[0] && !(kind === "point" && inRange(value))) return "coordinate-mismatch";
  const range = kind === "declaration" && key ? key : value;
  return kind === "point" ? [point, point] : range.slice(0, 2);
}

function diagnosticSource(file, action, submittedSource) {
  if (file.source || file.id != null || action !== "Save") return file.source;
  return typeof submittedSource === "string" && /^(?:\/|[A-Za-z]:[\\/]|\\\\)/.test(submittedSource)
    ? submittedSource : file.source;
}

function button(label, run) {
  const control = element("button", { type: "button" }, label);
  control.addEventListener("click", run);
  return control;
}

function selectRange(view, from, to) {
  const effects = [EditorView.scrollIntoView(from, { y: "center" })];
  foldedRanges(view.state).between(from, Math.max(to, from + 1), (start, end) => {
    if (start < Math.max(to, from + 1) && end > from) effects.push(unfoldEffect.of({ from: start, to: end }));
  });
  view.dispatch({ selection: { anchor: from, head: to }, effects });
}

function replaceSelectedText(event, view) {
  const { state } = view;
  if (event.inputType !== "insertText" || typeof event.data !== "string"
      || !event.cancelable || event.isComposing || view.compositionStarted || state.readOnly
      || state.selection.ranges.length !== 1) return false;

  let { anchor, head } = state.selection.main;
  const native = view.contentDOM.ownerDocument.getSelection();
  if (native?.rangeCount && view.contentDOM.contains(native.anchorNode)
      && view.contentDOM.contains(native.focusNode)) {
    // The browser may have selected text before its selection event reached the view.
    anchor = view.posAtDOM(native.anchorNode, native.anchorOffset);
    head = view.posAtDOM(native.focusNode, native.focusOffset);
  }
  if (anchor === head && !event.data.includes("\r")) return false;

  // Native replacement across styled lines can introduce an inline style.
  event.preventDefault();
  const from = Math.min(anchor, head);
  const to = Math.max(anchor, head);
  const insert = state.toText(event.data);
  view.dispatch({
    changes: { from, to, insert },
    selection: { anchor: from + insert.length },
    scrollIntoView: true,
    userEvent: "input.type",
  });
  return true;
}

function openFind(view) {
  openSearchPanel(view);
  const field = view.dom.querySelector(".model-editor-find [main-field]");
  if (!field) return false;
  field.focus();
  field.select();
  return true;
}

function closeFind(view) {
  if (!closeSearchPanel(view)) return false;
  view.focus();
  return true;
}

const findKeys = [
  { key: "Mod-f", scope: "editor search-panel", run: openFind },
  { key: "Escape", scope: "editor search-panel", run: closeFind },
];

function searchPanel(view) {
  const initial = getSearchQuery(view.state);
  const find = element("input", { "aria-label": "Find", placeholder: "Find", name: "search", "main-field": "", type: "text" });
  const replacement = element("input", { "aria-label": "Replace", placeholder: "Replace", name: "replace", type: "text" });
  const matchCase = element("input", { type: "checkbox" });
  const count = element("output", { "aria-live": "polite" });
  const notice = element("output", { role: "status" });
  find.value = initial.search;
  replacement.value = initial.replace;
  matchCase.checked = initial.caseSensitive;

  function sync() {
    const query = new SearchQuery({
      search: find.value, replace: replacement.value, caseSensitive: matchCase.checked, literal: true,
    });
    if (!query.eq(getSearchQuery(view.state))) view.dispatch({ effects: setSearchQuery.of(query) });
  }

  function run(command) {
    notice.textContent = "";
    sync();
    const replacing = command === replaceNext || command === replaceAll;
    if (replacing && view.state.readOnly) return;
    const before = view.state.doc;
    if (!command(view)) return;
    if (command === replaceAll) {
      const changes = before.eq(view.state.doc) ? 0 : matches(view.state, before).total;
      notice.textContent = `${changes} replacement${changes === 1 ? "" : "s"}`;
    } else if (!replacing) {
      const { from, to } = view.state.selection.main;
      if (foldedRanges(view.state).size) selectRange(view, from, to);
    }
  }

  for (const input of [find, replacement, matchCase]) input.addEventListener("input", sync);
  const next = button("Next", () => run(findNext));
  const previous = button("Previous", () => run(findPrevious));
  const one = button("Replace", () => run(replaceNext));
  const all = button("Replace all", () => run(replaceAll));
  const close = button("Close", () => closeFind(view));
  close.setAttribute("aria-label", "Close search");
  const dom = element("div", { class: "model-editor-find" },
    element("div", {}, find, previous, next, count, close),
    element("div", {}, replacement, one, all, notice, element("label", {}, matchCase, " Match case")));
  dom.addEventListener("keydown", event => {
    if (runScopeHandlers(view, event, "search-panel")) {
      event.preventDefault();
      event.stopPropagation();
      return;
    }
    if (event.key !== "Enter" || event.isComposing || (event.target !== find && event.target !== replacement)) return;
    event.preventDefault();
    event.stopPropagation();
    run(event.target === replacement ? replaceNext : event.shiftKey ? findPrevious : findNext);
  });

  function refresh() {
    const { total, selected } = matches(view.state, view.state.doc);
    count.textContent = selected ? `${selected} of ${total}` : `${total} match${total === 1 ? "" : "es"}`;
    replacement.disabled = one.disabled = all.disabled = view.state.readOnly;
  }

  return {
    dom,
    mount: refresh,
    update(update) {
      if (update.docChanged || update.selectionSet || update.startState.readOnly !== update.state.readOnly
          || !getSearchQuery(update.startState).eq(getSearchQuery(update.state))) refresh();
    },
  };
}

function matches(state, doc) {
  const query = getSearchQuery(state);
  let total = 0;
  let selected = 0;
  if (query.valid) {
    const cursor = query.getCursor(doc);
    const { from, to } = state.selection.main;
    while (!cursor.next().done) {
      total += 1;
      if (cursor.value.from === from && cursor.value.to === to) selected = total;
    }
  }
  return { total, selected };
}

function outlineList(node, text, go) {
  const list = element("ul");
  function showFrom(start) {
    const end = Math.min(start + 60, node.items.length);
    for (let index = start; index < end; index += 1) {
      const { key, value } = isMap(node) ? node.items[index] : { value: node.items[index] };
      const range = key?.range ?? value?.range;
      if (!range) continue;
      const label = key ? text.slice(range[0], range[1]).replace(/\s+/g, " ") : `[${index}]`;
      const jump = button(label, () => go(range[0], range[1]));
      if ((isMap(value) || isSeq(value)) && value.items.length) {
        jump.textContent = "Go to source";
        jump.setAttribute("aria-label", `Go to ${label}`);
        const branch = element("details", {}, element("summary", {}, label), jump);
        branch.addEventListener("toggle", () => {
          if (branch.open && branch.childElementCount === 2) branch.append(outlineList(value, text, go));
        });
        list.append(element("li", {}, branch));
      } else {
        list.append(element("li", {}, jump));
      }
    }
    if (end === node.items.length) return;
    const more = element("li");
    more.append(button("Show more", () => {
      const prior = more.previousElementSibling;
      more.remove();
      showFrom(end);
      prior?.nextElementSibling?.querySelector("button, summary")?.focus();
    }));
    list.append(more);
  }
  showFrom(0);
  return list;
}

const topLevelFields = ["units", "vars", "physical", "network", "domains", "demands", "failures", "questions"];
const memberFields = [
  [["network", "nodes"], ["location", "tags"]],
  [["network", "links"], ["ends", "capacity", "metric", "via"]],
  [["physical"], ["ends", "length", "segments"]],
  [["demands"], ["source", "destination", "rate"]],
  [["questions"], ["type", "demands", "failures", "max_loss", "max_delay"]],
];

function keysAt(tree, path) {
  const value = tree && pathNode(tree, path)?.value;
  return isMap(value) ? value.items.flatMap(({ key }) => typeof key?.value === "string" ? [key.value] : []) : [];
}

function inSection(entry, context, format) {
  const { pos, state } = context;
  const range = entry?.value?.range;
  if (range && pos >= range[0] && pos <= range[2]) return true;
  if (format !== "yaml" || !entry?.key?.range) return false;
  const owner = state.doc.lineAt(entry.key.range[0]);
  const line = state.doc.lineAt(pos);
  const indent = entry.key.range[0] - owner.from;
  const after = Math.max(owner.to, range?.[2] ?? 0);
  return line.from >= after && !owner.text.slice(0, indent).trim()
    && /^[ \t]*/.exec(line.text)[0].length > indent
    && !state.sliceDoc(after, line.from).trim();
}

function fieldNames(tree, modelPath, context, format) {
  if (!tree) return topLevelFields;
  for (const [path, names] of memberFields) {
    const map = pathNode(tree, [...modelPath, ...path])?.value;
    if (isMap(map) && map.items.some(entry => inSection(entry, context, format))) {
      return names;
    }
  }
  if (inSection(pathNode(tree, [...modelPath, "network"]), context, format)) return ["nodes", "links"];
  return modelPath.length && !inSection(pathNode(tree, modelPath), context, format)
    ? ["model", "recipe"] : topLevelFields;
}

function scalarAt(node, position, reference) {
  const range = node?.range;
  if (!range || position < range[0] || position > range[1]) return null;
  if (isScalar(node)) return { node, reference };
  if (isMap(node)) {
    for (const { key, value } of node.items) {
      if (isScalar(key) && key.range && position >= key.range[0] && position <= key.range[1]) {
        return { node: key, field: true };
      }
      const target = scalarAt(value, position, key?.value);
      if (target) return target;
    }
  } else if (isSeq(node)) {
    for (const item of node.items) {
      const target = scalarAt(item, position, reference);
      if (target) return target;
    }
  }
  return null;
}

function completion(context, tree, references, inventory, format) {
  const word = context.matchBefore(/[\w$./-]*$/);
  if (!word) return null;
  const { pos, state } = context;
  const target = scalarAt(tree?.contents, pos);
  const { node, reference } = target ?? {};
  const [from, to] = node?.range ?? [pos, pos];
  const quoted = node?.type === "QUOTE_DOUBLE" || node?.type === "QUOTE_SINGLE";
  if (node) {
    if ((!quoted && node.type !== "PLAIN") || (quoted && (pos <= from || pos >= to))
        || tree.errors.some(error => error.pos[0] <= to && error.pos[1] >= from)) return null;
  } else if (state.doc.lineAt(pos).text.trim()) {
    return null;
  }
  const modelPath = tree && isMap(pathNode(tree, ["model"])?.value) ? ["model"] : [];
  const local = (...path) => keysAt(tree, [...modelPath, ...path]);
  let names;
  let fields = false;
  if (!target?.field && word.text.startsWith("$")) {
    names = local("vars").map(name => `$${name}`);
  } else if (reference === "via" || reference === "segments" || reference === "location") {
    names = [...local("physical"), ...(reference === "location" ? references.sites ?? [] : [])];
  } else if (reference === "demands") {
    names = [...local("demands"), ...(references.demands ?? [])];
  } else if (reference === "links") {
    names = [...local("network", "links"), ...(references.links ?? [])];
  } else if (reference === "file") {
    names = inventory;
  } else if (reference === "ends" && tree
      && inSection(pathNode(tree, [...modelPath, "physical"]), context, format)) {
    names = [...local("physical"), ...(references.sites ?? [])];
  } else if (["source", "destination", "ends", "nodes"].includes(reference)) {
    names = [...local("network", "nodes"), ...(references.nodes ?? [])];
  } else if (target?.field || !node || node === tree.contents) {
    if (!word.text && !context.explicit) return null;
    fields = true;
    names = fieldNames(tree, modelPath, context, format);
  } else {
    return null;
  }
  // Filter on the typed word and replace the scalar established by the syntax tree.
  return {
    from: Math.max(word.from, from + Number(quoted)),
    options: [...new Set(names)].map(label => ({
      label,
      type: fields ? "property" : "variable",
      apply(view) {
        if (view.state.doc !== state.doc) return;
        const bare = /^[A-Za-z_$][\w$./-]*$/.test(label) && !/^(?:true|false|null|yes|no|on|off)$/i.test(label);
        const name = format === "json" || quoted || !bare ? JSON.stringify(label) : label;
        const suffix = fields && !/^[ \t]*:/.test(state.sliceDoc(to, state.doc.lineAt(to).to)) ? ": " : "";
        view.dispatch(insertCompletionText(view.state, name + suffix, from, to));
      },
    })),
  };
}

/** Mount the source editor. The caller owns SDK requests and file authorization. */
export function createModelEditor(parent, { onChange, showSyntaxStatus = true } = {}) {
  const editable = new Compartment();
  const structure = element("div", { class: "model-editor-outline" });
  const outline = element("details", {}, element("summary", {}, "Outline"), structure);
  const syntaxStatus = element("p", { class: "model-editor-status", role: "status", hidden: "" });
  const navigationStatus = element("p", { class: "model-editor-navigation", role: "status" });
  const diagnostics = element("div", { class: "model-editor-issues", role: "alert", hidden: "" });
  const host = element("div", { class: "model-editor-input" });
  const tools = element("div", { class: "model-editor-tools" },
    button("Find in text", () => openFind(view)),
    button("Fold all", () => foldAll(view)),
    button("Unfold all", () => unfoldAll(view)),
    outline, syntaxStatus);
  const root = element("div", { class: "model-editor" }, tools, diagnostics, navigationStatus, host);
  parent.append(root);

  let version = 0;
  let file = Object.freeze({ id: null, source: null, revision: null });
  let snapshot;
  let format = "yaml";
  let parsed;
  let syntaxReport = { state: "pending" };
  let visible = true;
  let readOnly = false;
  let inventory = [];
  let references = {};
  let sdkDiagnostics;
  let destroyed = false;
  const checker = createSyntaxCheck(finishSyntax);

  function openState(text) {
    const opened = lineDocument(text);
    return EditorState.create({
      doc: opened.text,
      extensions: [
        EditorState.lineSeparator.of("\n"),
        opened.extension,
        yaml(),
        editable.of([EditorState.readOnly.of(readOnly), EditorView.editable.of(!readOnly)]),
        EditorView.cspNonce.of(document.getElementById("netlab-entry")?.nonce ?? ""),
        EditorView.contentAttributes.of({ "aria-label": "Source text", spellcheck: "false" }),
        EditorView.domEventHandlers({ beforeinput: replaceSelectedText }),
        EditorView.lineWrapping,
        lineNumbers(), foldGutter(), highlightActiveLine(), highlightActiveLineGutter(), syntaxHighlighting(colors),
        history(),
        EditorState.transactionExtender.of(transaction => transaction.isUserEvent("input.replace")
          ? { annotations: isolateHistory.of("full") } : null),
        search({ literal: true, createPanel: searchPanel }),
        keymap.of([...findKeys, ...searchKeymap, ...foldKeymap, ...historyKeymap, ...defaultKeymap]),
        autocompletion({
          override: [context => context.state.readOnly ? null
            : completion(context, (parsed ?? (context.explicit ? getParsed() : null))?.tree, references, inventory, format)],
        }),
        EditorView.updateListener.of(update => {
          if (update.docChanged) publish(true);
        }),
      ],
    });
  }

  const view = new EditorView({ state: openState(""), parent: host });

  function getParsed() {
    if (syntaxReport.state === "ok" && !parsed) {
      try {
        parsed = { tree: parseTree(view.state.sliceDoc(), false), problem: null };
      } catch {
        return null;
      }
    }
    return parsed;
  }

  function refreshOutline() {
    if (destroyed || !outline.open) return;
    if (syntaxReport.state !== "ok") {
      structure.replaceChildren(syntaxReport.state === "pending" ? "Checking syntax…"
        : "Outline is unavailable for the current text.");
      return;
    }
    const current = getParsed();
    if (!current) {
      structure.replaceChildren("Source structure is unavailable.");
      return;
    }
    const root = current.tree.contents;
    if (!isMap(root) && !isSeq(root)) {
      structure.replaceChildren("No sections.");
      return;
    }
    const { version: currentVersion } = snapshot;
    const currentFormat = format;
    structure.replaceChildren(outlineList(root, view.state.sliceDoc(), (from, to) => {
      if (destroyed || !visible || snapshot.version !== currentVersion || format !== currentFormat) return;
      selectRange(view, from, to);
      view.focus();
    }));
  }

  outline.addEventListener("toggle", () => {
    if (outline.open && !structure.firstChild) refreshOutline();
  });

  function renderSyntax() {
    if (!showSyntaxStatus) return;
    const { state, problem } = syntaxReport;
    syntaxStatus.dataset.syntax = state;
    syntaxStatus.hidden = false;
    if (!problem) {
      const label = state === "pending" ? "Checking syntax…" : state === "ok" ? localOK : "Local syntax check unavailable";
      if (syntaxStatus.textContent !== label) syntaxStatus.textContent = label;
      return;
    }
    const at = problem?.at;
    const located = Number.isSafeInteger(at) && at >= 0 && at <= view.state.doc.length;
    const sameLine = located && sdkDiagnostics?.issues.some(issue => issue.places?.some(place =>
      sdkDiagnostics.source && place.source === sdkDiagnostics.source && !place.key_path?.length
      && place.line === view.state.doc.lineAt(at).number));
    if (sameLine) {
      syntaxStatus.hidden = true;
      syntaxStatus.replaceChildren();
      return;
    }
    const label = `${format.toUpperCase()} syntax error${located ? ` at ${location(view.state.doc, at)}` : ""}`;
    syntaxStatus.replaceChildren(located ? button(label, () => {
      selectRange(view, at, at);
      view.focus();
    }) : label, " ", problem.message);
  }

  function finishSyntax(result, large) {
    parsed = result?.tree ? result : null;
    syntaxReport = { state: !result ? "unavailable" : result.problem ? "error" : "ok", problem: result?.problem };
    renderSyntax();
    if (!outline.open) return;
    if (large && syntaxReport.state === "ok") {
      structure.replaceChildren(button("Load outline", refreshOutline));
    } else {
      refreshOutline();
    }
  }

  function resetSyntax() {
    checker.cancel();
    parsed = null;
    syntaxReport = { state: "pending" };
    structure.replaceChildren();
    if (outline.open) structure.textContent = "Checking syntax…";
    renderSyntax();
  }

  function publish(notify = false) {
    const text = view.state.sliceDoc();
    snapshot = Object.freeze({ file, version: ++version, text: sourceText(view.state, text) });
    if (Object.keys(references).length) {
      const current = snapshot;
      queueMicrotask(() => {
        if (!destroyed && snapshot === current) closeCompletion(view);
      });
    }
    references = {};
    sdkDiagnostics = undefined;
    navigationStatus.textContent = "";
    diagnostics.hidden = true;
    diagnostics.replaceChildren();
    resetSyntax();
    if (notify) onChange?.(snapshot);
    if (!destroyed) checker.check(text, format, snapshot.version);
  }

  function reveal({ snapshot: captured, places, kind = "value" }) {
    return revealPlaces(captured, places, kind, file.source);
  }

  function revealPlaces(captured, places, kind, source) {
    if (destroyed || captured !== snapshot) return { status: "unavailable", reason: "stale" };
    if (!visible) return { status: "unavailable", reason: "hidden" };
    const ranges = new Map();
    let reason;
    for (const place of places) {
      const local = place.source === source && place.key_path?.length ? getParsed() : parsed;
      const range = resolvePlace(view.state.doc, local, source, place, kind);
      if (typeof range === "string") reason ??= range;
      else ranges.set(range.join(","), { place, range });
    }
    const choices = [...ranges.values()];
    if (!choices.length) {
      if (reason === "unresolved-path" && syntaxReport.state === "pending") {
        navigationStatus.textContent = "Wait for the local syntax check to locate this field.";
      }
      return { status: "unavailable", reason: reason ?? "unknown-location" };
    }
    if (choices.length > 1) return { status: "choose", places: choices.map(({ place }) => place) };
    const [{ range }] = choices;
    selectRange(view, ...range);
    view.focus();
    navigationStatus.textContent = kind === "declaration" ? "Edits to this declaration apply to all objects defined here." : "";
    return { status: "revealed" };
  }

  function setSDK({ snapshot: captured, issues = [], references: names = {}, action, submittedSource }) {
    if (destroyed || captured !== snapshot) return false;
    if (Object.keys(references).length) closeCompletion(view);
    references = names;
    const source = issues.length ? diagnosticSource(file, action, submittedSource) : file.source;
    const current = { source, issues };
    sdkDiagnostics = current;
    diagnostics.hidden = issues.length === 0;
    diagnostics.replaceChildren();
    if (issues.length) {
      if (action) diagnostics.append(element("strong", {}, `${action} failed`));
      diagnostics.append(element("ul", {}, ...issues.map(issue => element("li", {},
        element("p", {}, issue.message ?? issue.rule ?? "Source issue"),
        ...(issue.places ?? []).map(place => diagnosticPlace(place, captured, current))))));
    }
    renderSyntax();
    return true;
  }

  function diagnosticPlace(place, captured, current) {
    const { source } = current;
    const line = place.line > 0 ? `Line ${place.line}` : "";
    const coordinate = place.column > 0 && line ? `${line}, column ${place.column}` : line;
    const kind = "point";
    const range = resolvePlace(view.state.doc, parsed, source, place, kind);
    const details = label => element("details", {},
      element("summary", {}, label),
      element("p", {}, JSON.stringify({
        source: place.source ?? null, line: place.line ?? null,
        column: place.column ?? null, key_path: place.key_path ?? null,
      })));
    if (typeof range !== "string" || (range === "unresolved-path" && !parsed)) {
      const jump = button(coordinate, () => {
        if (current !== sdkDiagnostics) return;
        const result = revealPlaces(captured, [place], kind, source);
        if (result.status === "unavailable" && snapshot === captured && syntaxReport.state !== "pending") {
          navigationStatus.textContent = unlocated[result.reason] ?? "This location is unavailable.";
        }
      });
      return typeof range === "string" ? element("div", {}, jump, details("Location details")) : jump;
    }
    const message = range === "external-source" ? "Other source" : unlocated[range];
    return details(coordinate ? `${message} · ${coordinate}` : message);
  }

  publish();
  return {
    syntaxStatus,
    setDocument(document) {
      if (destroyed) return;
      ({ format } = document);
      file = Object.freeze({ ...document.file });
      view.setState(openState(document.text));
      publish();
    },
    getSnapshot: () => snapshot,
    setFormat(next) {
      if (destroyed || format === next) return;
      format = next;
      closeCompletion(view);
      setSDK({ snapshot });
      resetSyntax();
      checker.check(view.state.sliceDoc(), format, snapshot.version);
    },
    setView({ mode: presentation, visible: shown, readOnly: locked }) {
      if (destroyed) return;
      root.dataset.mode = presentation;
      visible = shown;
      root.hidden = !shown;
      if (readOnly === locked) return;
      readOnly = locked;
      view.dispatch({ effects: editable.reconfigure([EditorState.readOnly.of(locked), EditorView.editable.of(!locked)]) });
    },
    setInventory(names) { inventory = [...names]; },
    setSDK,
    setBaseRevision(captured, savedFile) {
      if (destroyed || captured !== snapshot) return false;
      file = Object.freeze({ id: savedFile.id, source: savedFile.source, revision: savedFile.revision });
      snapshot = Object.freeze({ ...snapshot, file });
      setSDK({ snapshot });
      return true;
    },
    reveal,
    focus() { if (!destroyed && visible) view.focus(); },
    undo() { return !destroyed && !readOnly && undo(view); },
    redo() { return !destroyed && !readOnly && redo(view); },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      checker.cancel();
      view.destroy();
      root.remove();
    },
  };
}
