import { element, issueDetails } from "./dom.js";
import { mount as mountCase } from "./case.js";
import { mount as mountCases } from "./cases.js";
import { mount as mountCompare } from "./compare.js";
import { recordKey, recordNotice, showRecordNotice } from "./project-evidence.js";
import { mount as mountProject } from "./project.js";
import { embedScreen, openScreens, sessionEnded } from "./screens.js";
import { mount as mountStudy } from "./study.js";
import { mount as mountTables } from "./tables.js";
import { mount as mountTimeline } from "./timeline.js";

const views = [
  { id: "project", label: "Project", mount: mountProject },
  { id: "cases", label: "Case explorer", text: "Case", mount: mountCases },
  { id: "timeline", label: "Timeline", mount: mountTimeline },
  { id: "compare", label: "Compare", mount: mountCompare },
];

// The study, tables and case screens, opened by a link to one of them.
const screens = [
  { id: "study", mount: mountStudy },
  { id: "tables", mount: mountTables },
  { id: "case", mount: mountCase },
];

const emptySelection = Object.freeze({
  project: null, row: null, question: null, case: null, time: null, object: null, caseLink: null,
});
const running = new Set(["running", "cancelling"]);
const rowPath = /^\/rows\/[\w-]+$/;
// Reads whose refusal means the shown project may be out of date. Refused commands keep their own diagnostics.
const reads = /^\/(?:project|source|input|run-summary|cases?|sites|objects|facts|time|rows\/[\w-]+)$/;
// Reads of a checked record or of the exact accepted draft. What they return does not depend on later actions, so
// only the reader ends them, through its signal.
const evidencePath = /^\/(?:run-summary|cases?|sites|objects|facts|time|focus|preview\/(?:objects|facts)|rows\/[\w-]+)$/;
const readsEvidence = (path, body) => evidencePath.test(path) || path === "/preview" && Boolean(body.focus);
const superseded = () => Object.assign(new Error("A later action replaced this request."), { superseded: true });
// Open, save and job start already refresh project state on success.
const verificationPaths = new Map([
  ["/source", true], ["/input", true], ["/run-summary", true], ["/case", true], ["/cases", true], ["/sites", true],
  ["/facts", true],
  ["/objects", true], ["/time", true], ["/focus", true], ["/preview", true],
  ["/preview/objects", true], ["/preview/facts", true],
  ["/files", false], ["/open", false], ["/save", false], ["/jobs", false],
]);

function planStatusText(plan) {
  return `${plan.name} · ${plan.status}${plan.reason ? ` · ${plan.reason}` : ""}`;
}

export function createWorkspace(root, views, transport, requestedSource) {
  const toolbar = root.querySelector("#workspace-project");
  const navigation = root.querySelector("#workspace-nav");
  const main = root.querySelector("#workspace-main");
  const footer = root.querySelector("#workspace-footer");
  const statusLine = root.querySelector("#workspace-status");
  const exampleStatus = root.querySelector("#workspace-example");
  const change = new EventTarget();
  const caseProvenance = recordNotice();
  const banner = element("div", { class: "workspace-open-error", role: "alert" });
  main.before(banner);
  let selection = emptySelection;
  let active;
  let lifetime;
  let cleanup;
  let draftGuard;
  let projectOpen;
  let projectRoot;
  let project;
  // Each accepted command takes the next number; a reply to an older number is not applied, except to a read of evidence.
  let epoch = 0;
  let opening = false;
  let foreign = false;
  let draftEvidence;
  let checkedRecord;
  let projectLifetime = new AbortController();
  let exampleLifetime;
  let exampleJob;
  let progressTimer;

  const entries = new Map(views.map(view => [
    view.id,
    { ...view, button: element("button", {
      class: "workspace-link", type: "button", "aria-label": view.text ? view.label : null,
    }, view.text ?? view.label) },
  ]));
  // Network preview and Results choose the right-hand panel of Project.
  const panels = new Map([["network", "Network preview", "Network"], ["results", "Results", "Results"]].map(
    ([id, label, text]) => [id, element("button", {
      class: "workspace-link workspace-panel", type: "button", "aria-label": label === text ? null : label,
    }, text)]));
  // The view beside an open source; Project itself stays mounted.
  const view = element("div", { class: "workspace-view" });
  const separator = element("div", {
    class: "workspace-separator", role: "separator", tabindex: "0", "aria-orientation": "vertical",
    "aria-label": "Resize source and view", "aria-valuemin": "25", "aria-valuemax": "75",
  });

  function markPanels() {
    for (const [id, button] of panels) {
      button.setAttribute("aria-pressed", String(active === "project" && main.dataset.projectPanel === id));
    }
  }

  // The visible name of the view beside the source.
  function shownView() {
    return active === "project" ? panels.get(main.dataset.projectPanel).textContent : entries.get(active).button.textContent;
  }

  function showPanel(id, approved = false) {
    if (!switchView("project", {}, approved, !approved)) return false;
    main.dataset.projectPanel = id;
    markPanels();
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

  async function syncPlanStatus(number, location, expected) {
    const snapshot = project;
    const plan = snapshot?.plan;
    if (number !== epoch || expected?.status !== "verified" || plan?.status !== "verified" ||
        snapshot.location !== location || expected.plan_id !== plan.plan_id ||
        expected.sha256 !== plan.sha256) return;

    const { signal } = projectLifetime;
    // A failed read shows the banner; the action's own result or diagnostic still belongs to its view.
    const updated = await call("/project").catch(() => undefined);
    if (!updated || signal.aborted || project !== snapshot || snapshot.plan !== plan || !updated.plan ||
        updated.location !== location || updated.plan.plan_id !== plan.plan_id ||
        updated.plan.sha256 !== plan.sha256) return;
    const { status, reason } = updated.plan;
    if (status === plan.status && reason === plan.reason) return;

    snapshot.plan = { ...plan, status, reason };
    const heading = toolbar.querySelector(".project-plan-status");
    if (heading) heading.textContent = planStatusText(snapshot.plan);
    change.dispatchEvent(new Event("plan"));
  }

  // An open in progress stays the current command until it settles.
  function command() {
    return opening ? epoch : ++epoch;
  }

  // Every request takes this path: a reply to an older command is not applied unless it is evidence, and a lost reply or a
  // refused read shows the banner and reads the project once.
  async function call(path, body, options) {
    const number = epoch;
    const { location, plan } = project ?? {};
    const evidence = readsEvidence(path, body);
    const verifies = rowPath.test(path) || verificationPaths.has(path);
    let response;
    try {
      response = await transport.request(path, body, options);
    } catch (error) {
      if (number !== epoch) throw evidence ? error : superseded();
      // No reply arrived: the server may still have carried out the request.
      const dropped = !error.status && error.name !== "AbortError";
      if (dropped || error.status < 500 && reads.test(path)) {
        warn(dropped ? "Connection lost" : error.message);
        if (dropped) change.dispatchEvent(new Event("stale"));
        // The shell reads the project once for this failure; a failed read of the project is not repeated.
        error.reread = path !== "/project";
        if (error.reread) recover(dropped);
      } else if (error.status && verifies) await syncPlanStatus(number, location, plan);
      throw error;
    }
    if (verifies && verificationPaths.get(path) !== false) await syncPlanStatus(number, location, plan);
    if (number !== epoch && !evidence) throw superseded();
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
    replaceProject(data, { preserveSelection: true });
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
    for (const control of [...navigation.children, ...toolbar.querySelectorAll("button, select"), ...banner.querySelectorAll("button")]) {
      control.disabled = value;
    }
    change.dispatchEvent(new Event("opening"));
  }

  function applySelection(patch) {
    if (changesProjectOrRow(patch)) {
      checkedRecord = undefined;
      patch = { ...patch, caseLink: null };
    }
    const next = Object.freeze({ ...selection, ...patch });
    if (Object.keys(next).every(key => Object.is(next[key], selection[key]))) return false;
    selection = next;
    renderCaseProvenance();
    change.dispatchEvent(new Event("selection"));
    return true;
  }

  // "view-change" keeps the open document; other reasons may replace it.
  function canLeave(reason = "navigation") {
    return draftGuard?.({ reason }) !== false;
  }

  function changesProjectOrRow(patch) {
    return ["project", "row"].some(key => Object.hasOwn(patch, key) && patch[key] !== selection[key]);
  }

  function select(patch) {
    if (changesProjectOrRow(patch) && !canLeave("view-change")) return;
    applySelection(patch);
  }

  function navigate(id, patch = {}) {
    switchView(id, patch, false, true);
  }

  function switchView(id, patch, approved = false, isCommand = false) {
    const entry = entries.get(id);
    if (!entry) throw new RangeError(`Unknown workspace view: ${id}`);
    // The one refusal for a person's choice of view or panel, before its command.
    if (!approved && !canLeave("view-change")) return false;
    if (isCommand) command();
    if (active === id) {
      applySelection(patch);
      return true;
    }

    const restoreFocus = active !== undefined;
    lifetime?.abort();
    lifetime = undefined;
    exampleStatus.hidden = id !== "cases";
    cleanup?.();
    cleanup = undefined;
    applySelection({ caseLink: null, ...patch });
    active = id;
    main.dataset.view = id;
    if (!selection.caseLink) checkedRecord = undefined;
    renderCaseProvenance();
    for (const [name, item] of entries) {
      if (name === id) item.button.setAttribute("aria-current", "page");
      else item.button.removeAttribute("aria-current");
    }
    markPanels();
    status("");
    if (!projectRoot) {
      projectRoot = element("section", { class: "view", "aria-label": entries.get("project").label });
      main.replaceChildren(projectRoot, separator, view);
      entries.get("project").mount(projectRoot, viewContext("project", new AbortController().signal));
    }

    let outlet = projectRoot;
    if (id !== "project") {
      outlet = element("section", { class: "view", "aria-label": entry.label });
      view.replaceChildren(...(id === "cases" ? [caseProvenance, outlet] : [outlet]));
      lifetime = new AbortController();
      cleanup = entry.mount(outlet, viewContext(id, lifetime.signal));
    } else {
      view.replaceChildren();
    }
    change.dispatchEvent(new Event("view"));
    if (restoreFocus && !outlet.contains(root.activeElement)) {
      main.focus({ preventScroll: true });
    }
    return true;
  }

  function viewContext(id, signal) {
    const lifetimeSignal = current => current ? AbortSignal.any([signal, current]) : signal;
    return {
      get selection() { return selection; },
      get project() { return project; },
      get opening() { return opening; },
      get foreign() { return foreign; },
      // The job whose progress the shell already follows.
      get following() { return exampleJob?.id; },
      command,
      open: operation,
      get draftEvidence() { return draftEvidence; },
      setDraftEvidence(evidence) {
        if (signal.aborted) return;
        draftEvidence = evidence;
        change.dispatchEvent(new Event("draft-evidence"));
        renderCaseProvenance();
      },
      onDraftEvidence(listener) {
        change.addEventListener("draft-evidence", () => listener(draftEvidence), { signal });
      },
      // The shell's "opening", "project", "stale", "view" and "job" events.
      on(event, listener) {
        change.addEventListener(event, listener, { signal });
      },
      handleProjectOpen(handler) { projectOpen = handler; },
      // The name of the view beside the source, and an event when the person chooses one.
      get view() { return shownView(); },
      footer,
      // Shows a Project panel; an approved step of an open or a start skips the refusal.
      showPanel,
      // The new screens keep their own state and are not part of the project's request order.
      embed: (outlet, id, onAnswer) => embedScreen(outlet, transport, screens.find(item => item.id === id), onAnswer),
      get requestedSource() { return requestedSource; },
      setProject(data, options, approved = false) {
        const sameProject = data.location === project?.location;
        const target = data.selection?.row_id ?? data.rows[0]?.id ?? null;
        if (approved || sameProject && (options?.preserveSelection || target === selection.row) || canLeave()) {
          replaceProject(data, options);
        }
      },
      select,
      choose(patch) {
        command();
        select(patch);
      },
      onSelectionChange(listener) {
        change.addEventListener("selection", () => listener(selection), { signal });
      },
      onPlanChange(listener) {
        change.addEventListener("plan", () => listener(project.plan), { signal });
      },
      onRecordLost(listener) {
        change.addEventListener("record-lost", event => listener(event.detail), { signal });
      },
      isCaseOpening(record) { return checkedRecord === record; },
      beforeLeave(callback) { draftGuard = callback; },
      navigate,
      openSelectedView,
      hasView: name => entries.has(name),
      status,
      progress,
      async request(path, body, options = {}) {
        const requestSignal = lifetimeSignal(options.signal);
        try {
          const response = await call(path, body, {
            signal: requestSignal, onDispatch: options.onDispatch, finishDispatched: Boolean(options.opening),
          });
          // A reply that arrives after its view or operation was cancelled is not delivered.
          requestSignal.throwIfAborted();
          if ((id === "cases" || id === "timeline") && rowPath.test(path)) {
            const rowId = path.slice("/rows/".length);
            const announced = project.rows.find(row => row.id === rowId);
            const key = recordKey(response);
            const opening = options.opening;
            if (response.id !== rowId || recordKey(announced) !== key ||
                opening && (checkedRecord !== opening || recordKey(opening) !== key)) {
              throw Object.assign(new Error("The checked record changed. Reopen it from Project."), { code: "conflict" });
            }
            if (selection.row === rowId) {
              checkedRecord = opening ?? response;
              renderCaseProvenance();
              return checkedRecord;
            }
          }
          return response;
        } catch (error) {
          if (error.openingLost && options.opening && checkedRecord === options.opening) {
            checkedRecord = undefined;
            renderCaseProvenance();
            change.dispatchEvent(new CustomEvent("record-lost", { detail: error }));
            if (selection.caseLink) applySelection({ caseLink: null, time: null });
          }
          throw error;
        }
      },
      stream(path, options = {}) {
        return transport.stream(path, { signal: lifetimeSignal(options.signal) });
      },
      signal,
    };
  }

  function renderCaseProvenance() {
    if (active !== "cases") return;
    const announced = project?.rows.find(row => row.id === selection.row);
    const record = recordKey(announced) === recordKey(checkedRecord) ? checkedRecord : undefined;
    const fileName = project?.location.endsWith(".run.json") ? project.location.split("/").at(-1) : undefined;
    showRecordNotice(caseProvenance, record, draftEvidence, fileName);
  }

  function replaceProject(data, { preserveSelection = false, followExample = false, activation = false } = {}) {
    const sameProject = !activation && data.location === project?.location;
    const previousRecord = project?.rows.find(row => row.id === selection.row);
    foreign = false;
    if (!sameProject) {
      banner.replaceChildren();
      draftEvidence = undefined;
      checkedRecord = undefined;
    }
    project = data;
    projectLifetime.abort();
    projectLifetime = new AbortController();
    if (!sameProject) change.dispatchEvent(new Event("project"));
    let changed = false;
    if (!sameProject || !preserveSelection) {
      const initial = data.selection;
      const identity = initial?.case_index == null ? null : {
        row: initial.row_id, question: initial.question, offset: initial.case_index,
      };
      changed = applySelection({
        project: data.location,
        row: initial?.row_id ?? data.rows[0]?.id ?? null,
        question: initial?.question ?? null,
        case: identity,
        time: initial?.study_index == null || initial?.run_index == null ? null : {
          study_index: initial.study_index, run_index: initial.run_index,
        },
        object: null,
        caseLink: null,
      });
    } else if (selection.row != null) {
      const announced = data.rows.find(row => row.id === selection.row);
      if (!announced || recordKey(previousRecord) && recordKey(previousRecord) !== recordKey(announced)) {
        checkedRecord = undefined;
        changed = applySelection({ row: announced?.id ?? null, question: null, case: null, time: null, object: null, caseLink: null });
        status("The record changed. Its previous selection was cleared.");
      }
    }
    renderCaseProvenance();
    if (!changed) change.dispatchEvent(new Event("selection"));
    renderProject(data);
    const replacedJob = exampleJob && exampleJob.id !== data.job?.id;
    if (followExample || !sameProject || replacedJob) {
      exampleLifetime?.abort();
      exampleJob = followExample && running.has(data.job?.status) ? data.job : null;
      if (exampleJob) watchExample();
      else exampleStatus.replaceChildren();
    }
  }

  function openSelectedView(approved = false) {
    const view = selection.time ? "timeline" : selection.row || exampleJob ? "cases" : "project";
    switchView(view, {}, approved);
  }

  async function watchExample() {
    exampleLifetime?.abort();
    exampleLifetime = new AbortController();
    const { signal } = exampleLifetime;
    const path = `/jobs/${encodeURIComponent(exampleJob.id)}`;
    const label = element("p", { class: "case-muted", role: "status" });
    const cancel = element("button", { class: "action", type: "button" }, "Cancel example");
    const error = element("div", { class: "workspace-open-error" });
    const retry = element("button", { class: "action", type: "button" }, "Reconnect");
    retry.hidden = true;
    retry.addEventListener("click", watchExample, { signal });
    exampleStatus.replaceChildren(label, cancel, retry, error);
    function show(snapshot) {
      exampleJob = snapshot;
      change.dispatchEvent(new CustomEvent("job", { detail: snapshot }));
      const row = snapshot.rows.find(item => item.state === "started");
      label.textContent = row
        ? `${row.name} · ${row.stage ?? row.state}`
        : `Example ${snapshot.status}`;
      cancel.disabled = snapshot.status !== "running";
    }
    function failed(problem) {
      if (signal.aborted) return;
      error.replaceChildren(element("p", {}, problem.message), issueDetails(problem.issues));
    }
    cancel.addEventListener("click", async () => {
      cancel.disabled = true;
      command();
      try {
        const snapshot = await call(`${path}/cancel`, {}, { signal });
        if (!signal.aborted && snapshot.revision >= exampleJob.revision) show(snapshot);
      } catch (problem) {
        failed(problem);
        if (!signal.aborted) cancel.disabled = exampleJob.status !== "running";
      }
    }, { signal });
    show(exampleJob);
    try {
      for await (const snapshot of transport.stream(`${path}/events`, { signal })) {
        if (signal.aborted) return;
        if (snapshot.revision < exampleJob.revision) continue;
        show(snapshot);
        if (running.has(snapshot.status)) continue;
        const updated = await call("/project");
        if (signal.aborted) return;
        exampleJob = null;
        exampleLifetime.abort();
        exampleStatus.replaceChildren();
        replaceProject(updated);
        if (active === "cases") openSelectedView();
        if (snapshot.status !== "completed") {
          status(snapshot.reason ?? `Example ${snapshot.status}`, { error: snapshot.status === "failed" });
        }
        return;
      }
      if (!signal.aborted) {
        label.textContent = "Example progress connection closed";
        retry.hidden = false;
      }
    } catch (problem) {
      failed(problem);
      if (!signal.aborted) retry.hidden = false;
    }
  }

  function renderProject(data) {
    const records = data.rows.filter(recordKey);
    const variants = element("select", { "aria-label": "Run variant", class: "project-selector" },
      element("option", { value: "", disabled: "" }, "Choose a run"),
      ...records.map(row => element("option", { value: row.id }, row.name)));
    const activeVariant = element("p", { class: "project-location value" });
    function showVariant() {
      variants.value = records.some(row => row.id === selection.row) ? selection.row : "";
      const option = variants.selectedOptions[0];
      activeVariant.hidden = !option?.value;
      activeVariant.textContent = option?.value ? `Run variant · ${option.textContent}` : "";
    }
    showVariant();
    variants.addEventListener("change", () => {
      if (variants.value) navigate("cases", { row: variants.value, time: null });
      showVariant();
    });
    const menu = element("details", { class: "project-menu" },
      element("summary", {}, element("strong", { class: "project-name" }, data.name)));
    const files = element("div", { class: "project-files" },
      element("p", { class: "project-location value" }, data.location), activeVariant);
    menu.append(files);
    const alert = element("div", { role: "alert", class: "workspace-open-error" });

    function showOpenFailure(error) {
      alert.replaceChildren(element("p", {}, error.message), issueDetails(error.issues));
      status("Open failed", { error: true });
    }

    function openButton(label, body, file) {
      const button = element("button", { class: "action", type: "button" }, label);
      button.addEventListener("click", () => {
        alert.replaceChildren();
        projectOpen(body, file, button, { showOpenFailure, focusMenu: () => toolbar.querySelector("summary").focus() });
      });
      return button;
    }

    const artifacts = data.files.filter(file => ["folder", "run", "plan"].includes(file.kind));
    if (artifacts.length) {
      files.append(element("h2", {}, "Artifacts"),
        ...artifacts.map(file => openButton(file.name, { id: file.id }, file)));
    }
    if (data.examples.length) {
      files.append(element("h2", {}, "Examples"),
        ...data.examples.map(example => openButton(example.name, { example: example.id })));
    }
    if (data.plan) {
      files.append(element("p", { class: "project-location project-plan-status" }, planStatusText(data.plan)));
      if (data.plan.sha256) {
        const pin = element("input", {
          class: "plan-receipt value", value: data.plan.sha256, readonly: "", "aria-label": "Original plan SHA-256",
        });
        pin.addEventListener("focus", () => pin.select());
        files.append(pin, element("p", { class: "project-location" },
          "Keep this receipt separately to verify the plan in a later session."));
      }
    }
    files.append(alert);
    toolbar.replaceChildren(menu);
    if (records.length > 1 || records.length === 1 && !variants.value) toolbar.append(variants);
    change.addEventListener("selection", showVariant, { signal: projectLifetime.signal });
  }

  for (const [id, entry] of entries) {
    entry.button.addEventListener("click", () => navigate(id));
  }
  for (const [id, button] of panels) button.addEventListener("click", () => showPanel(id));
  const [projectButton, ...viewButtons] = Array.from(entries.values(), entry => entry.button);
  navigation.replaceChildren(projectButton, panels.get("network"), ...viewButtons, panels.get("results"));
  main.dataset.projectPanel = "network";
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

  return { navigate, status, setProject: replaceProject, openSelectedView };
}

export function createTransport(token) {
  const readerSlotPaths = new Set([
    "/case", "/cases", "/sites", "/objects", "/facts", "/time", "/focus", "/preview", "/preview/objects", "/preview/facts",
    "/open", "/source", "/compare", "/save", "/run-summary",
  ]);
  const cancellablePaths = new Set(["/open", "/source", "/compare"]);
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
      { code: payload?.error?.code, issues: payload?.error?.issues ?? [], status: response.status,
        openingLost: payload?.error?.opening_lost === true },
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

  async function request(path, body, { signal, onDispatch, finishDispatched = false } = {}) {
    signal?.throwIfAborted();
    const preview = path === "/preview";
    const id = signal && (preview || cancellablePaths.has(path)) && !body?.example ? crypto.randomUUID() : null;
    const payload = JSON.stringify(id && !preview ? { ...body, operation: id } : body);
    if (!readerSlotPaths.has(path) && !rowPath.test(path)) {
      onDispatch?.();
      return requestNow(path, payload, signal);
    }
    return new Promise((resolve, reject) => {
      const operation = { path, payload, signal, onDispatch, resolve, reject,
        inspection: preview ? id : null, detach: () => signal?.removeEventListener("abort", abort) };
      function abort() {
        const index = pendingOperations.indexOf(operation);
        if (index !== -1) pendingOperations.splice(index, 1);
        if (operation.dispatched && id) {
          if (preview) operation.cancellation = cancelPreview(id).catch(() => operation.reply);
          else requestNow("/inspection/cancel", JSON.stringify({ id })).catch(() => {});
        } else if (operation.dispatched && finishDispatched) return;
        reject(signal.reason);
      }
      signal?.addEventListener("abort", abort, { once: true });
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
export function launchToken() {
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
  const requestedSource = /^#edit=([\w-]+)$/.exec(window.location.hash)?.[1];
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
    const workspace = createWorkspace(root, views, transport, requestedSource);
    workspace.setProject(project, { followExample: !requestedSource });
    workspace.openSelectedView();
  }
  await loadProject();
}

if (typeof document !== "undefined") openWorkspace(document);
