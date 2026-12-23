import { element, issueDetails } from "./dom.js";
import { mount as mountCase } from "./case.js";
import { writeLink } from "./link.js";
import { mount as mountProject } from "./project.js";
import { embedScreen, openScreens, sessionEnded } from "./screens.js";
import { mount as mountStudy } from "./study.js";
import { mount as mountTables } from "./tables.js";

// The study, tables and case screens, opened by a link to one of them.
const screens = [
  { id: "study", mount: mountStudy },
  { id: "tables", mount: mountTables },
  { id: "case", mount: mountCase },
];

// Reads whose refusal means the shown project may be out of date. Refused commands keep their own diagnostics.
const reads = /^\/(?:project|source|input)$/;
// Reads of the exact accepted draft. What they return does not depend on later actions, so only the reader ends
// them, through its signal.
const readsDraft = (path, body) => path.startsWith("/preview/") || path === "/preview" && Boolean(body.focus);
const superseded = () => Object.assign(new Error("A later action replaced this request."), { superseded: true });

export function createWorkspace(root, transport, requestedSource) {
  const toolbar = root.querySelector("#workspace-project");
  const navigation = root.querySelector("#workspace-nav");
  const main = root.querySelector("#workspace-main");
  const footer = root.querySelector("#workspace-footer");
  const statusLine = root.querySelector("#workspace-status");
  const change = new EventTarget();
  const banner = element("div", { class: "workspace-open-error", role: "alert" });
  main.before(banner);
  let draftGuard;
  let project;
  // Each accepted command takes the next number; a reply to an older number is not applied, except to a read of a draft.
  let epoch = 0;
  let opening = false;
  let foreign = false;
  let draftEvidence;
  let progressTimer;

  // What stands beside an open source.
  const panels = new Map([["network", "Network preview", "Network"], ["run", "Run", "Run"]].map(
    ([id, label, text]) => [id, element("button", {
      class: "workspace-link workspace-panel", type: "button", "aria-label": label === text ? null : label,
    }, text)]));
  const separator = element("div", {
    class: "workspace-separator", role: "separator", tabindex: "0", "aria-orientation": "vertical",
    "aria-label": "Resize source and view", "aria-valuemin": "25", "aria-valuemax": "75",
  });

  function markPanel(id) {
    main.dataset.projectPanel = id;
    for (const [name, button] of panels) button.setAttribute("aria-pressed", String(name === id));
  }

  // An approved step of an open or a start skips the refusal and is not a command of its own.
  function showPanel(id, approved = false) {
    if (!approved) {
      if (!canLeave("view-change")) return false;
      command();
    }
    markPanel(id);
    change.dispatchEvent(new Event("view"));
    return true;
  }

  // The share of the width taken by the source, in percent.
  function resize(value) {
    const share = Math.min(75, Math.max(25, Math.round(value)));
    separator.setAttribute("aria-valuenow", String(share));
    main.style.setProperty("--source-share", `${share}%`);
  }

  function status(message, { error = false } = {}) {
    clearInterval(progressTimer);
    progressTimer = undefined;
    statusLine.textContent = message;
    statusLine.hidden = !message;
    statusLine.classList.toggle("is-error", error);
  }

  // Shows a wait and its seconds at once; the returned function clears it unless another status replaced it.
  function progress(message) {
    status(message);
    const started = performance.now();
    const seconds = element("span", { "aria-hidden": "true" });
    statusLine.append(seconds);
    const timer = progressTimer = setInterval(() => {
      seconds.textContent = ` ${Math.round((performance.now() - started) / 1000)} s`;
    }, 1000);
    return () => { if (progressTimer === timer) status(""); };
  }

  // An open in progress stays the current command until it settles.
  function command() {
    return opening ? epoch : ++epoch;
  }

  // Every request takes this path: a reply to an older command is not applied unless it reads a draft, and a lost reply
  // or a refused read shows the banner and reads the project once.
  async function call(path, body, options) {
    const number = epoch;
    const draft = readsDraft(path, body);
    let response;
    try {
      response = await transport.request(path, body, options);
    } catch (error) {
      if (number !== epoch) throw draft ? error : superseded();
      // No reply arrived: the server may still have carried out the request.
      const dropped = !error.status && error.name !== "AbortError";
      if (dropped || error.status < 500 && reads.test(path)) {
        warn(dropped ? "Connection lost" : error.message);
        if (dropped) change.dispatchEvent(new Event("stale"));
        // The shell reads the project once for this failure; a failed read of the project is not repeated.
        error.reread = path !== "/project";
        if (error.reread) recover(dropped);
      }
      throw error;
    }
    if (number !== epoch && !draft) throw superseded();
    return response;
  }

  function warn(text) {
    const refresh = element("button", { class: "action", type: "button" }, "Refresh");
    refresh.addEventListener("click", () => {
      command();
      recover();
    });
    banner.replaceChildren(element("p", {}, text, " — ", refresh));
  }

  // One full read of the project, never a repeated command.
  async function recover(clear = true) {
    const data = await call("/project").catch(() => undefined);
    if (!data) return;
    if (data.location !== project?.location && !canLeave()) {
      // The text stays, and nothing is saved into a project this page does not show.
      foreign = true;
      warn("Another project is open on the server, so Save is unavailable");
      change.dispatchEvent(new Event("stale"));
      return;
    }
    replaceProject(data);
    if (clear) banner.replaceChildren();
  }

  async function operation(task) {
    if (opening) return undefined;
    command();
    opening = true;
    lock(true);
    try {
      return await task();
    } finally {
      opening = false;
      lock(false);
    }
  }

  function lock(value) {
    for (const control of [...navigation.children, ...banner.querySelectorAll("button")]) control.disabled = value;
    change.dispatchEvent(new Event("opening"));
  }

  // "view-change" keeps the open document; other reasons may replace it.
  function canLeave(reason = "navigation") {
    return draftGuard?.({ reason }) !== false;
  }

  function projectContext(signal) {
    const lifetimeSignal = current => current ? AbortSignal.any([signal, current]) : signal;
    return {
      get project() { return project; },
      get opening() { return opening; },
      get foreign() { return foreign; },
      command,
      open: operation,
      get draftEvidence() { return draftEvidence; },
      setDraftEvidence(evidence) {
        if (signal.aborted) return;
        draftEvidence = evidence;
        change.dispatchEvent(new Event("draft-evidence"));
      },
      // The shell's "opening", "project", "read", "stale", "view" and "draft-evidence" events.
      on(event, listener) {
        change.addEventListener(event, listener, { signal });
      },
      // The name of the panel beside the source, and an event when the person chooses one.
      get view() { return panels.get(main.dataset.projectPanel).textContent; },
      footer,
      showPanel,
      // The screens keep their own state and are not part of the project's request order.
      embed: (outlet, id, onAnswer) => embedScreen(outlet, transport, screens.find(item => item.id === id), onAnswer),
      showStudy() { window.location.hash = writeLink("study"); },
      get requestedSource() { return requestedSource; },
      setProject(data, approved = false) {
        if (approved || data.location === project?.location || canLeave()) replaceProject(data);
      },
      beforeLeave(callback) { draftGuard = callback; },
      status,
      progress,
      async request(path, body, options = {}) {
        const requestSignal = lifetimeSignal(options.signal);
        const response = await call(path, body, { signal: requestSignal, onDispatch: options.onDispatch });
        // A reply that arrives after its operation was cancelled is not delivered.
        requestSignal.throwIfAborted();
        return response;
      },
      stream(path, options = {}) {
        return transport.stream(path, { signal: lifetimeSignal(options.signal) });
      },
      signal,
    };
  }

  function replaceProject(data) {
    const sameProject = data.location === project?.location;
    foreign = false;
    if (!sameProject) {
      banner.replaceChildren();
      draftEvidence = undefined;
    }
    project = data;
    toolbar.replaceChildren(element("strong", { class: "project-name", title: data.location }, data.name));
    if (!sameProject) change.dispatchEvent(new Event("project"));
    change.dispatchEvent(new Event("read"));
  }

  for (const [id, button] of panels) button.addEventListener("click", () => showPanel(id));
  navigation.replaceChildren(...panels.values());
  markPanel("network");
  resize(43);
  separator.addEventListener("keydown", event => {
    const now = Number(separator.getAttribute("aria-valuenow"));
    const next = { ArrowLeft: now - 2, ArrowRight: now + 2, Home: 25, End: 75 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    resize(next);
  });
  separator.addEventListener("pointerdown", event => {
    event.preventDefault();
    separator.setPointerCapture(event.pointerId);
    const move = moved => {
      const box = main.getBoundingClientRect();
      resize((moved.clientX - box.left) / box.width * 100);
    };
    separator.addEventListener("pointermove", move);
    separator.addEventListener("lostpointercapture", () => separator.removeEventListener("pointermove", move), { once: true });
  });
  window.addEventListener("beforeunload", event => {
    if (canLeave("unload")) return;
    event.preventDefault();
    event.returnValue = true;
  });

  return {
    // Shows a project that the server has just named.
    open(data) {
      replaceProject(data);
      const outlet = element("section", { class: "view", "aria-label": "Project" });
      main.replaceChildren(outlet, separator);
      mountProject(outlet, projectContext(new AbortController().signal));
    },
  };
}

export function createTransport(token) {
  const readerSlotPaths = new Set(["/preview", "/preview/objects", "/preview/facts", "/preview/sites", "/open", "/source", "/save", "/screens/case"]);
  const cancellablePaths = new Set(["/open", "/source"]);
  const pendingOperations = [];
  let reading;

  async function send(path, { body, signal, accept, inspection }) {
    const url = new URL(`/api/v1${path}`, window.location.origin);
    if (!path.startsWith("/") || !url.pathname.startsWith("/api/v1/")) {
      throw new TypeError("Expected a workspace API path");
    }
    const writes = body !== undefined;
    const headers = { Accept: accept, Authorization: `Bearer ${token}` };
    if (writes) headers["Content-Type"] = "application/json";
    if (inspection) headers["X-NetLab-Inspection"] = inspection;
    try {
      return await fetch(url, {
        method: writes ? "POST" : "GET",
        mode: "same-origin",
        redirect: "error",
        cache: "no-store",
        headers,
        body,
        ...(writes ? { referrerPolicy: "same-origin" } : {}),
        signal,
      });
    } catch (error) {
      throw Object.assign(error, { unanswered: error.name !== "AbortError" });
    }
  }

  async function responseError(response) {
    const payload = await response.json().catch(() => null);
    return Object.assign(
      new Error(payload?.error?.message ?? `Request failed (${response.status}).`),
      { code: payload?.error?.code, issues: payload?.error?.issues ?? [], status: response.status },
    );
  }

  // A file of the answer's own type, named by the server.
  async function download(path, body, { signal } = {}) {
    const response = await send(path, { body: JSON.stringify(body), signal, accept: "text/csv" });
    if (!response.ok) throw await responseError(response);
    const name = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") ?? "")?.[1];
    return { name, content: await response.blob() };
  }

  async function requestNow(path, body, signal, inspection) {
    const response = await send(path, { body, signal, inspection, accept: "application/json" });
    if (!response.ok) throw await responseError(response);
    return response.json();
  }

  function cancelPreview(id) {
    return requestNow("/inspection/cancel", JSON.stringify({ id, running_only: true }));
  }

  async function dispatch(operation, previousPreview) {
    try {
      operation.signal?.throwIfAborted();
      operation.dispatched = true;
      operation.onDispatch?.();
      const read = () => requestNow(operation.path, operation.payload, undefined, operation.inspection);
      const result = await read().catch(async error => {
        // A request still on its way to the host may enter the reader after cancellation.
        if (!previousPreview || error.code !== "busy") throw error;
        await cancelPreview(previousPreview);
        operation.signal?.throwIfAborted();
        return read();
      });
      operation.resolve(result);
    } catch (error) {
      operation.reject(error);
    } finally {
      operation.dispatched = false;
      operation.detach();
    }
  }

  async function drainReaderSlot() {
    if (reading) return;
    while (pendingOperations.length) {
      reading = pendingOperations.shift();
      reading.reply = dispatch(reading);
      await reading.reply;
      while (reading.opening) {
        const opening = reading.opening;
        await opening;
        if (reading.opening === opening) break;
      }
      reading = undefined;
    }
  }

  async function request(path, body, { signal, onDispatch } = {}) {
    signal?.throwIfAborted();
    const preview = path === "/preview";
    const id = signal && (preview || cancellablePaths.has(path)) && !body?.example ? crypto.randomUUID() : null;
    const payload = JSON.stringify(id && !preview ? { ...body, operation: id } : body);
    if (!readerSlotPaths.has(path)) {
      onDispatch?.();
      return requestNow(path, payload, signal);
    }
    return new Promise((resolve, reject) => {
      // Leaving a Case update drops its waiter, not the server's work. A pick on the
      // same drawing can take the reply still in flight. A different demand changes the insets.
      const sameMap = path === "/screens/case" && body.map && reading?.path === path
        && reading.dispatched && reading.signal?.aborted && reading.payload === payload;
      const operation = sameMap ? reading : { path, payload, onDispatch, inspection: preview ? id : null };
      Object.assign(operation, { signal, resolve, reject, detach: () => signal?.removeEventListener("abort", abort) });
      function abort() {
        const index = pendingOperations.indexOf(operation);
        if (index !== -1) pendingOperations.splice(index, 1);
        if (operation.dispatched && id) {
          if (preview) operation.cancellation = cancelPreview(id).catch(() => operation.reply);
          else requestNow("/inspection/cancel", JSON.stringify({ id })).catch(() => {});
        }
        reject(signal.reason);
      }
      signal?.addEventListener("abort", abort, { once: true });
      if (sameMap) return;
      if ((path === "/open" || path === "/source") && reading?.cancellation) {
        // Opening a different file can proceed as soon as the server releases the reader.
        // Keep later inspections ordered with both in-flight requests.
        const { inspection, opening, cancellation } = reading;
        reading.opening = (opening ?? cancellation).then(() => dispatch(operation, inspection));
      } else {
        pendingOperations.push(operation);
        drainReaderSlot();
      }
    });
  }

  async function* stream(path, { signal } = {}) {
    const response = await send(path, { signal, accept: "text/event-stream" });
    if (!response.ok) throw await responseError(response);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    let data = [];
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) return;
        buffer += value;
        let end;
        while ((end = buffer.indexOf("\n")) !== -1) {
          const line = buffer.slice(0, end).replace(/\r$/, "");
          buffer = buffer.slice(end + 1);
          if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
          if (line === "" && data.length) {
            const snapshot = JSON.parse(data.join("\n"));
            data = [];
            yield snapshot;
          }
        }
      }
    } finally {
      // The reader can already be in the aborted state when a view leaves.
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }

  return { request, download, stream };
}

// The key belongs to the origin, port included, so a copied link opens in a new tab of the same session.
function launchToken() {
  const fragment = window.location.hash.slice(1);
  // A launch bearer is the URL-safe encoding of the host's 32 random bytes.
  if (/^[A-Za-z0-9_-]{43}$/.test(fragment)) {
    window.history.replaceState(null, "", window.location.pathname + window.location.search);
    window.localStorage.setItem("netlab-ui-token", fragment);
    return fragment;
  }
  return window.localStorage.getItem("netlab-ui-token");
}

async function openWorkspace(root) {
  const view = root.querySelector("#workspace-main");
  const message = (heading, ...content) => view.replaceChildren(
    element("section", { class: "empty-state" }, element("h1", {}, heading), ...content),
  );
  let token;
  try {
    token = launchToken();
  } catch {
    message("Unable to start session", element("p", {},
      "Allow session storage for this local page and reopen the launch URL."));
    return;
  }
  if (!token) {
    message("Launch NetLab", element("p", {}, "Open the session URL printed by netlab ui."));
    return;
  }
  const transport = createTransport(token);
  const showsScreen = () => window.location.hash.startsWith("#/");
  const screen = showsScreen();
  // The screens and the editor share one address and differ in its fragment. Going from one to the other loads
  // the page again, and the editor asks first when a draft is unsaved.
  window.addEventListener("hashchange", () => {
    if (showsScreen() !== screen) window.location.reload();
  });
  if (screen) {
    openScreens(root, transport, screens);
    return;
  }
  const edit = /^#edit(?:=([\w-]+))?$/.exec(window.location.hash);
  async function loadProject() {
    message("Opening project", element("p", { role: "status" }, "Loading workspace…"));
    let project;
    try {
      project = await transport.request("/project");
    } catch (error) {
      if (error.status === 403) {
        message("Session ended", element("p", { role: "alert" }, sessionEnded));
        return;
      }
      const retry = element("button", { class: "action", type: "button" }, "Try again");
      retry.addEventListener("click", loadProject, { once: true });
      message("Unable to open project", element("p", { role: "alert" }, error.message),
        issueDetails(error.issues), retry);
      return;
    }
    // Records already have an answer to show. The editor opens for a source, or when a link asks for it.
    if (!edit && (project.rows.length || project.job?.status === "running")) {
      window.location.replace(writeLink("study"));
      return;
    }
    createWorkspace(root, transport, edit?.[1]).open(project);
  }
  await loadProject();
}

if (typeof document !== "undefined") openWorkspace(document);
