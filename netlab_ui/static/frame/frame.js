// The frame around the pages: the header with the file, the sections and the actions of the page, the notice and the
// status line. It turns an address into a page and its state. See dev/ARCHITECTURE.md for what a page gives back.
import { tupleKey } from "../identity.js";
import { chosenFileAddress } from "../pages/model/inputs.js";
import { savedFileLabels } from "../pages/results/labels.js";
import { button, dialog, element, focusOn, keepFocus, openMenu, watchPress } from "./controls.js";
import { createDraft } from "./draft.js";
import { fileAddress } from "./files.js";
import { acts, leaveLevel, watchFocus } from "./focus.js";
import { createHelp } from "./help.js";
import { active, createJobs, jobMessage, outcome, shownBy, tellsHowMuch } from "./jobs.js";
import { readAddress, writeAddress } from "./address.js";
import { createInputVersions, currentRecord, isRecordChange, isUnreadable, readRecord, recordAddress, refusalOf } from "./record.js";
import { createRecordRun } from "./record-run.js";
import { text } from "./text.js";
import { setTheme, theme, themes } from "./theme.js";
import { createSend } from "./send.js";
import { createStage } from "./stage.js";
import { leaveNumbers, settle } from "./stale.js";
import { createStatusMore } from "./status.js";
import { dropDetachedTips, hideTip, tip, watchTips } from "./tips.js";
import { createVisit, patient } from "./visit.js";

const folder = new URL("../pages/", import.meta.url);
const pageEntry = { netlabPage: true };

export async function openFrame(root, { transport, files, pages }) {
  const waits = new Set();  // The requests that wait for a server that answers later, each with its reason.
  const waiting = { onWait(reason) {
    const one = { reason };
    waits.add(one);
    refresh();
    return () => { waits.delete(one); refresh(); };
  } };
  const request = patient(transport.request, waiting), download = patient(transport.download, waiting);
  const draft = createDraft(), known = new Map(pages.map(one => [one.id, one])), open = new Map();
  const header = element("header", { class: "top" }), host = element("main", { class: "pages" });
  const recordProblem = element("section", { class: "page record-problem", hidden: "" });
  host.append(recordProblem);
  const replacement = element("div", { class: "record-replaced record-notice", hidden: "" });
  const inputVersions = createInputVersions(visit => { if (visit === stage.visit) follow({ again: true }); }, {
    open: one => app.open(one.kind === "plan" ? "study" : "results", { record: one.name, revision: one.revision }),
    again() {
      const now = resultAction();
      if (now?.disabled && (now.waits ?? now.about)) say(now.waits ?? now.about); else press("run");
    },
    restore: restoreRunModel, say,
  });
  const showsVersions = new Set(["results", "case", "study", "run"]);
  /** Whether two addresses are about the same record beside the same one. An address without a revision means any. */
  const sameRecords = (one, other) => ["record", "versus"].every(name => (one[name] ?? null) === (other[name] ?? null))
    && ["revision", "versus_revision"].every(name => !other[name] || other[name] === one[name]);
  const notice = element("div", { class: "notice", role: "status", hidden: "" }), footer = element("footer", { class: "status" }, inputVersions.root);
  const runSeconds = element("span", { role: "timer" });
  let ticker = null;
  const narrow = matchMedia("(max-width: 839px)"), phone = matchMedia("(max-width: 599px)");
  const fitStatusMore = createStatusMore(footer, phone);
  const help = createHelp([new URL("help.txt", import.meta.url), ...pages.map(one => new URL(`${one.id}/help.txt`, folder))], {
    changed: blockCovered, fallback: () => header.querySelector("[data-action=help]")?.focus(),
  });
  let styled = null;  // The style of the page on the screen.
  let model = null;
  const last = {};  // The address that a section showed last and its model, so that its tab returns to it for that model.
  const stage = createStage(request, staged);
  let draftCheck = new AbortController();
  function endDraftCheck() {
    draftCheck.abort();
    draftCheck = new AbortController();
  }
  let followed = null, loading = false, forgetPending = null;
  const asked = new Map();  // The state that each page was asked for last.
  const settleFocus = watchFocus(document.body, { shown: () => [...host.children].find(node => !node.hidden) ?? null, whole: () => !loading && !host.inert });
  // The first control of the page, seen only while it has the focus.
  const drawn = () => {
    const map = current?.drawing?.();
    return map?.checkVisibility() ? map.querySelector(".chosen[data-key]") ?? map.querySelector("[data-key][tabindex]") : null;
  };
  const skip = button(text.skip, () => drawn()?.focus(), { class: "skip", hidden: "" });
  document.addEventListener("keydown", event => { if (event.key === "Tab") skip.hidden = !drawn(); }, true);
  let switching = false, refusal = null, finishedJob = null;

  const app = {
    request, download, stream: transport.stream, files, draft,
    /** The state of the page: texts by name. */
    get state() { return stage.state; },
    /** The signal of the shown page with its file. What an action may do ends with it, see `seen.js`. */
    get place() { return stage.place; },
    /** A check of the draft can finish while another view is shown. */
    get draftCheck() { return draftCheck.signal; },
    /** The address of a page in a state, for a link. */
    href: (page, state = {}) => writeAddress(page, recordAddress(state, stage.state)),
    /** Changes the state of this page. With `replace` the Back button skips the state before, as for a moment that is dragged. */
    move(change, options) {
      const state = { ...stage.state, ...change };
      if (state.record !== stage.state.record) state.revision = change.revision;
      return go(stage.page, state, options);
    },
    /** Opens a page in a state. */
    open: go,
    say, refresh, leaving, help: help.open,
    /** Opens the menu with the files of the project. */
    /**
     * Saves or runs what was checked and is shown, see `send.js`. The frame then follows the run. Its results open in the
     * end, or the page that `then` names: { page, state, row }, with the record of that row of a study.
     */
    save: (mine, options) => send.save(mine, options), run: (mine, options, then) => send.run(mine, options, then),
    get running() { return jobs.running || jobs.preparing; },
    /** The question that the run follows over time, and the model file that it is in. Null for any other run. */
    get simulating() { return jobs.running && next?.state?.question ? { question: next.state.question, model: jobs.model } : null; },
    get job() { return jobs.job; },
    /** Waits for the end of the run that goes on. */
    ended: () => jobs.running ? new Promise(done => { ends.push(done); }) : Promise.resolve(),
  };
  const ends = [];
  const settleEnds = () => { for (const done of ends.splice(0)) done(); };
  const send = createSend({ request, draft, files, start });
  const recordRun = createRecordRun(request, start, refresh);
  let next = null;  // What opens instead of the results.
  let here = null;  // Where the person pressed Run. The results open by themselves only when they are still there.
  let ahead = null;  // The address of a study that opened before its first record. That page finds the records itself.
  const jobs = createJobs(transport, files.project.job, {
    onChange: () => refresh(),
    async onRecord(path, job, signal) {
      await files.refresh({ request: (path, body) => transport.request(path, body, { signal }) }).catch(() => {});
      if (!signal.aborted && here === location.hash && !draft.changed) results(job, next);
    },
    onEnd(job) {
      refresh();
      settleEnds();
      if (refusal === job.id) clearNotice();
      // What is ready of a stopped run is its study, whatever one row was asked for.
      const cancelled = job.status === "cancelled", target = cancelled ? null : next, found = outcome(job, target), opened = found && stage.state.record === found.state.record && stage.state.revision === found.state.revision;
      if (tellsHowMuch(job, stage) || job.status === "completed" && opened) return;
      // A run that was stopped before its first record has only its count to show.
      if (cancelled && !found && here === location.hash && !draft.changed && stage.shown?.page === "model") {
        go("results", { file: draft.file, stopped: job.id });
        return;
      }
      if (location.hash === ahead && (job.status !== "failed" || !found)) {
        if (cancelled && !found) go("results", { file: draft.file, stopped: job.id }, { replace: true });
        return;
      }
      const message = jobMessage(job, found);
      say(message, ...found && (cancelled || !opened) ? [button(text.run.open, () => {
        if (job.status !== "completed") clearNotice();
        results(job, target);
      })] : []);
      finishedJob = job;
    },
    onLost: again => say(text.run.lost, button(text.start.again, () => { clearNotice(); again(); })),
  });

  async function start(body, then = null) {
    if (jobs.preparing) return;
    here = location.hash;
    next = then;
    const id = (body.model ?? body.study)?.id, recordSource = sourceOf(stage.shown?.record);
    const source = id === draft.id ? draft.file : recordSource?.id === id ? recordSource?.name : files.project.inventory.find(one => one.id === id)?.name;
    if (source && source === (finishedJob?.source ?? finishedJob?.model)) clearNotice();
    ahead = null;
    await jobs.start(body, then?.row, source);
    if (then || !jobs.running || shownBy(jobs.job) !== "study" || here !== location.hash || draft.changed) return;
    here = null;
    ahead = app.href("study", { file: draft.file });
    go("study", { file: draft.file }, { again: true });
  }

  function results(job, target) {
    const { page, state } = outcome(job, target);
    go(page, state);
  }

  /** With `again` the file is read again, and with `discard` the changes of the open one are lost once the other is there. */
  function go(id, next = {}, { replace = false, again = false, discard = false } = {}) {
    const address = app.href(id, next), changed = address !== location.hash;
    if (changed) history[replace ? "replaceState" : "pushState"](pageEntry, "", address);
    else if (!again) return undefined;
    return follow({ again, discard, replace: replace && changed });
  }

  /** Tells something and returns a way to close that notice. Buttons can stand beside it. */
  function say(message, ...buttons) {
    refusal = finishedJob = null;
    const close = button("×", clearNotice, { class: "close", "aria-label": text.close });
    const words = element("span", {}, message);
    notice.replaceChildren(words, ...buttons, close);
    notice.hidden = false;
    return () => { if (words.parentNode === notice) clearNotice(); };
  }

  function clearNotice() { refusal = finishedJob = null; notice.hidden = true; notice.replaceChildren(); }

  /** The style of a page counts only while the page is shown, because pages use the same names for different things. */
  function counts(style, on) { if (style?.sheet) style.sheet.disabled = !on; }

  async function load(id) {
    const { mount } = await import(new URL(`${id}/page.js`, folder).href);
    const style = element("link", { rel: "stylesheet", href: new URL(`${id}/page.css`, folder).href });
    // A page measures its room when it draws, so its style comes first.
    await new Promise(done => { style.onload = style.onerror = done; document.head.append(style); });
    counts(style, false);
    const node = element("section", { class: `page ${id}`, hidden: "" });
    host.append(node);
    const page = { node, style, ...mount(node, app) };
    if (id === "model") model = page;
    return page;
  }

  /** The file that a record came from. In a study of several files it is the one of the runs that the page has chosen. */
  function sourceOf(record) {
    if (!record?.study) return record?.source;
    const chosen = record === stage.shown?.record && stage.usable && current?.chosenRows?.() || [];
    const found = record.study.sources.filter(one => one.rows.some(row => chosen.includes(row)));
    return found.length === 1 ? found[0] : undefined;
  }

  /** Results return to their address only for the models they are about. A study of several files is about each of them. */
  function returnAddress({ state, record, address }) {
    const sources = record?.study?.sources ?? [record?.source];
    const named = sources.filter(one => one?.id).map(one => one.name);
    return { address, models: !record ? [state.file ?? null] : named.length ? named : [files.project.record_model ?? null] };
  }

  /** What the page shows has changed: another file is being read, has been read, or could not be. */
  function staged() {
    host.classList.toggle("opening", stage.opening);
    blockCovered();
    refresh();
  }

  function blockCovered() {
    host.inert = stage.opening || switching || help.shown;
    replacement.inert = footer.inert = help.shown;
    notice.inert = switching || help.shown;
  }

  /** Shows what the address says. With `back` it is the file before, after another one could not be read. */
  async function follow({ again = false, discard = false, back = false, replace = false } = {}) {
    if (switching) return;
    const said = readAddress(location.hash);
    followed = location.hash;
    if (!said || !known.has(said.page)) {
      if (said) say(text.missing.page(said.page));
      history.replaceState(pageEntry, "", writeAddress(pages[0].id));
      follow();
      return;
    }
    if (!history.state?.netlabPage) history.replaceState(pageEntry, "");
    const next = known.get(said.page), { shown } = stage, record = (said.state.record ?? said.state.file) !== (shown?.state.record ?? shown?.state.file);
    const other = next.section === "model" ? (said.state.file ?? null) !== draft.file : record;
    if (other && next.section === "model" && draft.changed && !discard) {
      history.replaceState(pageEntry, "", shown.address);
      followed = location.hash;
      if (!stage.usable) follow();
      leaving(() => go(said.page, said.state, { discard: true }));
      return;
    }
    // An address replaced during its read cannot be the way back from its replacement.
    if (replace) forgetPending?.();
    hideTip();
    if (next.section === "model" && (again || other)) endDraftCheck();
    const covers = stage.place.aborted || again || other || next.id !== shown?.page || said.state.revision !== shown?.state.revision;
    const target = { page: next.id, state: said.state, address: location.hash, covers };
    // A dialog is about the page and the file that it was opened on.
    if (covers) for (const sheet of document.querySelectorAll("dialog[open]")) sheet.close();
    if (!open.has(next.id)) open.set(next.id, load(next.id).catch(error => { open.delete(next.id); throw error; }));
    loading = true;
    replacement.hidden = true;
    if (!showsVersions.has(next.id) || !sameRecords(shown?.state ?? {}, said.state)) inputVersions.clear();
    const { section } = next, previous = last[section];
    let remembered, refused = false;
    function remember() {
      if (!refused) remembered = last[section] = returnAddress(target);
    }
    function forget() {
      if (last[section] !== (remembered ?? previous)) return;
      if (previous && previous.address !== target.address) last[section] = previous;
      else delete last[section];
    }
    function refuse() {
      if (refused) return;
      refused = true;
      forget();
      refresh();
    }
    forgetPending = forget;
    try {
      const done = await stage.show(target, async visit => {
        const made = await visit(open.get(next.id));
        const { state } = target, { numbers = [] } = made;
        const before = asked.get(next.id);
        asked.set(next.id, state);
        visit.pin = change => {
          visit.signal.throwIfAborted();
          Object.assign(state, change);
          followed = target.address = writeAddress(next.id, state);
          history.replaceState(pageEntry, "", target.address);
          if (stage.shown === target) remember();
        };
        visit.refuse = refuse;
        visit.waits = () => {
          visit.signal.throwIfAborted();
          if (loading) { loading = false; refresh(); }
        };
        const showOnly = page => { for (const node of host.children) node.hidden = node !== page; };
        const showPage = () => {
          showOnly(made.node);
          if (styled === made.style) return;
          counts(made.style, true);
          counts(styled, false);
          styled = made.style;
        };
        const problem = (...parts) => {
          refuse();
          target.blocked = true;
          recordProblem.replaceChildren(element("div", { role: "alert" }, ...parts));
          showOnly(recordProblem);
        };
        try {
          if (state.record && next.section === "results") {
            const record = await visit(readRecord(files, state, visit, again));
            if (!record) { problem(element("p", {}, text.missing.record(state.record)),
              button(text.file.menu, () => fileMenu())); return; }
            target.record = record;
            if (!state.revision) visit.pin({ revision: record.revision });
          }
          showPage();
          if (showsVersions.has(next.id)) inputVersions.offer(visit);
          const showing = made.show(state, visit, { again });
          // Also what the page has just drawn, because it has no new answer yet.
          if (before) leaveNumbers(made.node, numbers, before, state);
          if (visit.record || !state.record && !state.file) visit.opened();
          const reason = await visit(showing);
          if (reason) {
            refuse();
            if (shown && !back) throw new Error(reason);
          }
          if (finishedJob?.status === "completed" && target.record && (finishedJob.rows.some(({ record }) =>
            record?.path === state.record && record.content_sha256 === target.record.revision)
            || target.record.kind === "plan" && tellsHowMuch(finishedJob, { page: "study", state }))) {
            clearNotice();
          }
          if (numbers.length) settle(made.node);
          if (showsVersions.has(next.id)) await visit(inputVersions.read(visit));
          else if (visit.record) inputVersions.offer(visit);
        } catch (error) {
          if (!visit.signal.aborted && error.name !== "AbortError") refuse();
          if (state.record && (back || stage.shown === target) && isUnreadable(error)) {
            // The record on the screen cannot be read any more, so what is drawn of it does not stay.
            const words = refusalOf(error);
            if (notice.firstChild?.textContent === words.join(" ")) clearNotice();
            problem(...words.map(one => element("p", {}, one)), button(text.file.menu, () => fileMenu()));
            return;
          }
          if (!isRecordChange(error)) throw error;
          const current = currentRecord(next.id, state, error.code === "comparison_changed");
          target.blocked = true;
          showOnly(null);
          inputVersions.clear();
          replacement.replaceChildren(tip(element("span", { class: "record-notice-text", role: "alert" }, text.record.changed), text.record.changedHelp),
            button(text.record.current, () => go(current.page, current.state, { replace: true, again: true })));
          replacement.hidden = false;
        }
      }, remember);
      if (!done) return;
    } catch (error) {
      if (error.name !== "AbortError") say(refusalOf(error).join(" "));
      if (error.name !== "AbortError" && stage.shown && stage.shown !== target && !back) {
        history.replaceState(pageEntry, "", stage.shown.address);
        follow({ back: true });
        return;
      }
    } finally {
      if (forgetPending === forget) forgetPending = null;
    }
    loading = false;
    settleFocus();
    if (stage.shown === target) {
      if (draftRun(target)) model.watchRun(stage.place);
      else recordRun.check(sourceOf(target.record), stage.place);
    }
    refresh();
  }

  let current = null, owed = false, focusStop = null;
  document.addEventListener("focusin", event => {
    if (event.target.dataset?.action !== "run") focusStop = null;
  });
  // A press takes the focus from a field, whose change draws the header again, and a run draws it with every answer.
  // Both wait for the end of the press.
  const pressing = watchPress([header, footer], () => { if (owed) refresh(); });

  /** Draws the header and the status line again, when an action or the draft has changed. */
  async function refresh() {
    owed = pressing();
    if (owed) return;
    const { page } = stage.shown ?? stage, made = await open.get(page)?.catch(() => null);
    if (!made || page !== (stage.shown ?? stage).page) return;
    current = made;
    const usable = stage.usable && !switching, state = stage.shown?.state ?? {}, local = current.actions?.() ?? [];
    const result = resultAction(), run = result ?? local.find(one => one.id === "run");
    const actions = local.filter(one => one.id !== "run");
    const modelHeader = page === "model";
    const commonAction = one => modelHeader && phone.matches && one.id === "options";
    const drawAction = one => action(usable ? one : { ...one, disabled: true });
    const buttons = actions.filter(one => !commonAction(one)).map(drawAction);
    const besideHelp = actions.find(commonAction);
    const stop = app.running ? stopButton() : null;
    if (!stop && run) buttons.push(action(usable ? run : { ...run, disabled: true }));
    const file = fileButton(state, stage.shown?.record);
    const openedFile = sourceOf(stage.shown?.record)?.name ?? state.file;
    header.classList.toggle("running", Boolean(stop));
    header.classList.toggle("model-header", modelHeader);
    header.classList.toggle("has-edits", modelHeader && draft.changed);
    keepFocus(header, () => header.replaceChildren(logo(), file,
      sections(known.get(page).section), element("div", { class: "right" },
      element("div", { class: "actions controls" }, element("div", { class: "actions page-actions" }, ...buttons),
        stop ? element("div", { class: "actions run-controls" }, progress(openedFile), stop) : ""),
      element("div", { class: "actions common" }, besideHelp ? drawAction(besideHelp) : "", iconButton(text.theme.title, "◐", themeMenu),
        button("?", event => help.toggle(page, event.currentTarget), { class: "icon", title: text.help.title, "aria-label": text.help.title, "data-action": "help" })))));
    if (stop && focusStop && !stop.disabled) { focusStop = null; focusOn(stop); }
    // Whether the model is saved is not told below the name of a record.
    const kept = !usable || known.get(page).section !== "model" ? "" : draft.changed ? text.unsaved : draft.file ? text.saved : "";
    const status = result && usable && !(result.sourceUnavailable && !inputVersions.root.hidden)
      ? result.status.map(one => {
        const label = element("span", { class: "draft-status" }, one);
        if (!result.sourceUnavailable) return label;
        return tip(label, inputVersions.restoring().length ? text.record.restoreFromFiles : text.record.sourceUnavailable);
      }) : [];
    const [held] = waits, fileStatus = loading || switching ? held ? "" : text.loading : kept;
    footer.classList.toggle("model-status", page === "model");
    const said = [...usable ? current.status?.() ?? [] : [], ...status, fileStatus ? element("span", { class: "file-status" }, fileStatus) : "", held ? tip(element("span", { class: "waiting", role: "status" }, text.waits[held.reason]),
      held.reason === "busy" ? text.busyHelp : "") : ""];
    // The part about the inputs of a run is not drawn again with the rest.
    keepFocus(footer, () => {
      for (const node of [...footer.childNodes]) if (node !== inputVersions.root) node.remove();
      inputVersions.root.before(...said);
      fitStatusMore();
    });
    dropDetachedTips();
    if (jobs.running && ticker === null) ticker = setInterval(showSeconds, 250);
    if (!jobs.running && ticker !== null) { clearInterval(ticker); ticker = null; }
    document.title = [stage.shown?.record?.source?.name ?? stage.shown?.record?.study?.name ?? state.record ?? state.file ?? draft.file, "NetLab"].filter(Boolean).join(" · ");
  }

  function showSeconds() {
    const label = text.run.seconds(jobs.elapsed);
    if (runSeconds.textContent !== label) runSeconds.textContent = label;
  }
  function stopButton() {
    const name = jobs.source ? text.run.stopFile(jobs.source) : text.run.stop;
    return button(text.run.stop, () => attempt(jobs.stop), { class: "primary", "data-action": "stop",
      "aria-label": name, title: name, disabled: jobs.stopping ? "" : null });
  }
  function progress(file) {
    const [done, total] = jobs.progress;
    const state = jobs.stopping ? text.run.stopping : jobs.preparing ? text.run.preparing : text.run.running;
    const rows = jobs.running && !jobs.stopping && total > 1 ? text.run.ready(done, total) : "";
    const source = jobs.source !== file ? jobs.source : "";
    showSeconds();
    return element("span", { class: "progress" }, element("span", { role: "status", "aria-label": text.run.progress },
      [state, rows, source].filter(Boolean).join(" · ")),
      ...jobs.preparing ? [] : [", ", runSeconds]);
  }

  const logo = () => element("span", { class: "logo", "aria-hidden": "true" }, "N");
  const iconButton = (label, sign, run) => button(sign, run, { class: "icon", title: label, "aria-label": label });

  /** A record of the model in the editor can run that same checked draft. */
  /** Run of the open model, on its results and where it has none. */
  function draftRun({ page, state, record }) {
    const source = sourceOf(record);
    const mine = record ? source?.id && source.id === draft.id
      : known.get(page).section === "results" && state.file && state.file === draft.file;
    return mine ? model?.runAction?.() : null;
  }

  function resultAction() {
    const { record } = stage.shown ?? {}, source = sourceOf(record);
    const run = stage.shown && draftRun(stage.shown);
    // A form beside the results opens the model of the record. The check of its saved file holds until its text changes.
    const own = run?.waits && !draft.changed && recordRun.checked(source, stage.place, draft.revision) ? null : run;
    const action = own ? { ...own, status: [own.waits ?? (own.disabled && !app.running ? own.about : text.run.good), draft.changed ? text.unsaved : text.saved] }
      : recordRun.action(record, source, stage.place, draft.changed && Boolean(source) && draft.file === source.name, app.running);
    if (!record?.study) return action;
    // The page has not yet said which run is chosen.
    if (!source) return loading ? { ...action, status: [] } : action;
    // The header names the study, so the file that would be run is named with Run.
    return { ...action, target: source.name.split("/").at(-1), status: action.status.map((one, at) => at ? one : `${text.run.forFile(source.name)}${one}`) };
  }

  /**
   * Reads the file of a result again when a run was refused because it has changed, and says so: the check begins again,
   * and the next Run takes the new text. Tells whether that was the reason. Unsaved changes of the open model stay.
   */
  async function reread({ shown, visit }) {
    const source = sourceOf(shown?.record), open = source?.id === draft.id;
    if (!source?.id || open && draft.changed) return false;
    const { revision } = await visit.request("/input", { id: source.id });
    if (open) {
      if (revision === draft.revision) return false;
      await visit(draft.open(source, draft.file, visit));
    }
    say(text.run.reread(source.name));
    return true;
  }

  /** Runs an action of the page if it is possible at this moment. One that is off tells why, if it can. */
  function press(id) {
    const now = !switching && stage.usable && (id === "run" && resultAction() || current?.actions?.().find(one => one.id === id));
    if (now && !now.disabled) attempt(async () => {
      const owner = {};
      if (id === "run" && document.activeElement?.dataset.action === "run") focusStop = owner;
      try { await now.run(stage.visit); } catch (error) {
        if (id !== "run" || error.code !== "conflict" || !await reread(stage)) throw error;
      } finally { if (focusStop === owner) focusStop = null; }
    }); else if (now?.waits) say(now.waits);
  }

  function action({ id, label, icon, disabled, primary, about, target }) {
    const node = button(icon ?? label, () => press(id), {
      class: primary ? "primary" : icon ? "icon" : null, "data-action": id, disabled: disabled ? "" : null,
      ...icon ? { "aria-label": label, title: label } : {},
    });
    if (target) node.append(element("span", { class: "run-target" }, " ", target));
    return tip(node, about);
  }

  function fileButton(state, record) {
    const source = record?.source?.name ?? record?.study?.sources.map(one => one.name).join("\n");
    const name = record ? record.study?.name ?? source?.split("/").at(-1) ?? text.file.unknownModel : state.record ?? state.file ?? draft.file ?? text.file.none;
    const title = record ? [source, state.record].filter(Boolean).join("\n") : name;
    const node = button(name, () => fileMenu(), { class: "file", "data-action": "file", "aria-haspopup": "menu", title });
    node.append(element("span", { class: "caret", "aria-hidden": "true" }, "▾"));
    return node;
  }

  function sections(section) {
    const names = [...new Set(pages.map(one => one.section))];
    // A model that is still being read counts already, so that Results never lead to those of the one before.
    const opens = stage.opening && known.get(stage.page).section === "model", model = opens ? stage.state.file ?? null : draft.file;
    // On a page of Results the tab keeps to what is shown, whatever model the editor has.
    const back = name => last[name] && (name === section && !opens || name === "model" || last[name].models.includes(model));
    return element("nav", { class: "tabs" }, ...names.flatMap(name => {
      const source = sourceOf(stage.shown?.record);
      const file = name === "model" ? source?.id && source.name || files.project.record_model : model;
      const href = name === "model" && source?.id && draft.file !== file ? writeAddress("model", { file })
        : back(name) ? last[name].address : writeAddress(pages.find(one => one.section === name).id, file ? { file } : {});
      if (name === "model" && narrow.matches) {
        const state = readAddress(href).state, outline = ["yaml", "outline"].includes(stage.shown?.state.left);
        return [["model", "none"], ["outline", "outline"]].map(([tab, left]) => element("a", {
          href: writeAddress("model", { ...state, left }), "aria-current": section === "model" && outline === (tab === "outline") ? "page" : null,
        }, text.sections[tab]));
      }
      return element("a", {
        href, "aria-current": name === section ? "page" : null,
      }, text.sections[name]);
    }));
  }

  function themeMenu(event) {
    const close = openMenu(event.currentTarget, text.theme.title, themes.map(name => button(text.theme[name], () => {
      setTheme(name);
      close();
    }, { role: "menuitemradio", "aria-checked": String(name === theme()) })));
  }

  // Files ----------------------------------------------------------------------------------------------------

  /** Runs a step that asks the server, and tells why it did not go through. */
  async function attempt(step) {
    const { signal } = files;
    try { await step(); } catch (error) { if (!signal.aborted && error.name !== "AbortError") say(error.message); }
  }

  let closeFiles = null;
  /** The header may have been drawn again since the menu was opened, so the button is looked up each time. */
  function fileMenu(browse = false) {
    if (switching) return;
    const anchor = header.querySelector("[data-action=file]");
    const { files: list, examples } = files.project, open = createVisit(request);  // Until the menu closes.
    const item = (label, run, off = false, title = null) => button(label, run, { role: "menuitem", disabled: off ? "" : null, title });
    const heading = label => element("p", { class: "note" }, label);
    const record = stage.shown?.state.record, opened = stage.shown?.record;
    const models = element("div", { class: "file-menu-rows", role: "group", "aria-label": text.sections.model });
    const results = element("div", { class: "file-menu-rows", role: "group", "aria-label": text.sections.results, hidden: "" });
    const knownRecord = record && { name: record, model: opened?.source?.name, changed: opened?.changed };
    const close = closeFiles = openMenu(anchor, text.file.menu, [
      item(text.file.fresh, () => { close(); leaving(() => { draft.start(); go("model", {}, { again: true }); }); }),
      ...(stage.usable && current?.menu?.() || []).map(({ label, run, disabled }) => item(label, () => { close(); attempt(() => run(stage.visit)); }, disabled)),
      ...(stage.usable ? inputVersions.restoring() : []).map(([label, run]) => item(label, () => { close(); run(); })),
      element("hr"), models, results,
      ...files.project.launch_file ? [] : [element("hr"), item(browse ? text.file.models : text.file.browse, () => fileMenu(!browse))],
      item(text.file.refresh, () => attempt(async () => { await files.refresh(open); fileMenu(browse); })),
      element("hr"), heading(text.file.examples),
      ...examples.map(one => item(one.name, () => { close(); leaving(() => attempt(() => openExample(one.id))); })),
    ], { onClose: () => { closeFiles = null; open.end(); } });

    function fileRow(one, label = null) {
      return item(label ?? (one.kind === "folder" ? `${one.name}/` : one.name), () => {
        if (one.kind === "folder") attempt(async () => { await files.open(one.id, open); fileMenu(browse); });
        else { close(); openFile(one); }
      }, false, label === null ? null : one.path ?? files.pathOf(one));
    }
    function draw(modelFiles, saved, truncated = false) {
      const folderOf = path => path.slice(0, path.lastIndexOf("/") + 1);
      const listed = one => one.name === record ||
        (one.kind === "plan" && record.endsWith(".run.json") && folderOf(one.name) === folderOf(record));
      const current = knownRecord && !saved.some(listed) && !modelFiles.some(one => files.pathOf(one) === record) ? knownRecord : null;
      const labels = savedFileLabels(current ? [...saved, current] : saved);
      const modelLabels = savedFileLabels(modelFiles);
      models.replaceChildren(...modelFiles.map(one => fileRow(one, modelLabels.get(one.name) ?? null)));
      if (!modelFiles.length && !saved.length && !current) models.append(heading(text.file.empty));
      results.hidden = !saved.length && !current && !truncated;
      results.replaceChildren(element("hr"), heading(text.sections.results),
        ...saved.map(one => fileRow(one, labels.get(one.name) ?? one.name)),
        ...current ? [item(labels.get(record) ?? record, () => { close(); go("results", { record }); }, false, record)] : [],
        ...truncated ? [item(text.file.truncated, () => fileMenu(true))] : []);
    }

    const visible = list.filter(one => one.kind !== "input");
    if (browse || files.project.launch_file) draw(visible, []);
    else {
      models.append(heading(text.loading));
      open.request("/results", { menu: true }).then(answer => {
        if (!open.signal.aborted) draw(answer.models, answer.files, answer.truncated);
      }).catch(error => {
        if (!open.signal.aborted) { draw(visible, []); say(error.message); }
      });
    }
  }

  function openFile(file) {
    const target = fileAddress(file.kind, file.path ?? files.pathOf(file));
    // The open file is read again, as after another program has changed it.
    if (target.page === "model" && target.state.file === draft.file && stage.shown?.page === "model") leaving(() => go(target.page, target.state, { again: true, discard: true }));
    else if (target.state.record) go(target.page, { ...target.state, revision: null }, { again: true });
    else go(target.page, target.state);
  }

  async function openExample(id) {
    if (switching) return;
    switching = true;
    blockCovered();
    endDraftCheck();
    stage.end();
    refresh();
    let project, problem;
    try {
      project = await files.openExample(id, { request });
    } catch (error) {
      problem = error;
    } finally {
      switching = false;
      blockCovered();
      refresh();
    }
    if (project) return openProject(project);
    follow();
    if (problem.code !== "running") throw problem;
    if (!jobs.running) {
      const { job } = await files.checkProject({ request });
      if (active(job) && job.id !== jobs.id) {
        here = next = null;
        jobs.replace(job);
      }
    }
    if (jobs.running) {
      say(problem.message);
      refusal = jobs.id;
    }
  }

  /** Opens a project's files and run. A retained draft opens as a new model. */
  function openProject(project, carried = null) {
    closeFiles?.();
    endDraftCheck();
    files.replace(project);
    const first = project.launch_file ?? project.files.find(one => one.kind === "model" || one.kind === "recipe");
    const target = carried !== null ? { page: "model", state: { left: "yaml" } }
      : first ? fileAddress(first.kind, project.launch_file ? first.name : files.pathOf(first)) : { page: "model", state: {} };
    stage.clear();
    for (const node of host.children) node.hidden = true;
    recordProblem.replaceChildren();
    replacement.replaceChildren();
    clearNotice();
    for (const section of Object.keys(last)) delete last[section];
    here = next = null;
    settleEnds();
    jobs.replace(project.job);
    draft.start(carried ?? "", { unsaved: carried !== null });
    return go(target.page, target.state, { replace: true, again: true });
  }

  let projectPrompt, otherProject;
  files.onProjectChange(project => {
    if (switching) return;
    closeFiles?.();
    otherProject = project;
    if (!projectPrompt?.open) projectPrompt = leaving(() => openProject(otherProject), {
      explanation: tip(element("span", {}, text.file.changedElsewhere), text.file.changedElsewhereHelp),
      keep: () => openProject(otherProject, draft.text),
    });
  });

  /** Goes on at once, or asks first when that would lose changes of the draft. */
  function leaving(run, { explanation = null, keep = null } = {}) {
    if (!draft.changed) { run(); return; }
    model?.cancelQueuedRun?.();
    const stay = () => { sheet.close(); keep?.(); };
    const buttons = element("div", { class: "buttons" },
      button(text.leave.stay, stay, { class: "primary" }),
      button(text.leave.go, () => { sheet.close(); run(); }));
    const sheet = dialog(text.leave.title, explanation ? element("div", {}, element("p", {}, explanation), buttons) : buttons);
    if (keep) sheet.addEventListener("cancel", event => { event.preventDefault(); stay(); });
    return sheet;
  }

  function restoreRunModel(visit, saved) {
    if (visit !== stage.visit) return;
    leaving(() => attempt(async () => {
      if (visit !== stage.visit) return;
      const name = saved.source?.id && !/\.json$/i.test(saved.source.name) ? saved.source.name : null;
      if (name) {
        const inputs = chosenFileAddress(saved.source.read, files.beside(name));
        await go("model", { file: name, left: "yaml", ...inputs }, { again: true, discard: true });
        if (stage.page !== "model" || draft.file !== name) return;
      }
      if (!name || draft.size !== null) {
        if (saved.source?.folder_source && !files.project.launch_file) {
          await files.openFolder(saved.source.folder_source, visit);
          if (stage.visit !== visit) return;
        }
        draft.start();
        const inputs = chosenFileAddress(saved.source?.read, files.beside(null));
        await go("model", { left: "yaml", ...inputs }, { again: true, discard: true });
        if (stage.page !== "model" || draft.file !== null) return;
      }
      model.restoreRunText(saved.text);
      if (saved.changed_inputs.length) say(saved.changed_inputs.map(one => one.current === null
        ? `${one.name} · ${text.record.isUnavailable}` : `${one.name} · ${text.record.inputChanged}`).join(" · "));
    }));
  }

  // Keys -----------------------------------------------------------------------------------------------------
  narrow.addEventListener("change", refresh);
  phone.addEventListener("change", refresh);
  window.addEventListener("resize", fitStatusMore);

  const writes = node => node.closest?.("input:not([type=checkbox]), select, textarea, .cm-editor");
  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || document.querySelector("dialog[open], .menu")) return;
    const command = event.metaKey || event.ctrlKey, key = event.key.toLowerCase();
    if (command && key === "s") { event.preventDefault(); press("save"); }
    else if (command && key === "z" && !writes(event.target)) { event.preventDefault(); press(event.shiftKey ? "redo" : "undo"); }
    else if (key === "escape" && !writes(event.target)) {
      const up = stage.usable && current?.up?.(stage.state);
      if (up) {
        const back = leaveLevel(event.target);
        event.preventDefault();
        go(up.page ?? stage.page, up.state)?.then(back);
      }
    } else if ((key === "arrowleft" || key === "arrowright") && !command && !event.altKey && !event.shiftKey && !acts(event.target)) {
      const beside = stage.usable && current?.beside?.(key === "arrowleft" ? -1 : 1);
      if (beside) { event.preventDefault(); go(beside.page ?? stage.page, beside.state); }
    }
  });
  // A link and the Back button change the address. Anything else there is the key of another session.
  for (const name of ["popstate", "hashchange"]) {
    window.addEventListener(name, event => {
      if (location.hash && !location.hash.startsWith("#/")) location.reload();
      // Following a new fragment link also emits popstate, with no saved entry.
      else if (location.hash !== followed) follow({ again: event.type === "popstate" && event.state?.netlabPage === true && Boolean(readAddress(location.hash)?.state.record) });
    });
  }
  window.addEventListener("focus", async () => {
    if (!switching) await files.checkProject({ request }).catch(() => {});
    const { visit, shown, usable } = stage;
    if (usable && !switching) recordRun.check(sourceOf(shown?.record), stage.place, true);
    if (loading || !usable || !showsVersions.has(shown?.page)) return;
    try { await inputVersions.read(visit); } catch (error) {
      if (visit === stage.visit && isRecordChange(error)) follow({ again: true });
    }
  });
  window.addEventListener("beforeunload", event => { if (draft.changed) event.preventDefault(); });
  let was = "";
  let opening = draft.opening;
  draft.on(() => {
    // Results show the model that is open. When its file was read again, the check begins again too.
    if (draft.opening !== opening && stage.shown && stage.usable && !loading) {
      const source = sourceOf(stage.shown.record);
      if (!recordRun.checked(source, stage.place, draft.revision)) {
        if (draftRun(stage.shown)) model.watchRun(stage.place);
        else if (source?.id && source.id === draft.id) recordRun.check(source, stage.place, true);
      }
    }
    opening = draft.opening;
    const now = tupleKey([draft.file, draft.changed]);
    if (now !== was) refresh();
    was = now;
  });

  watchTips();
  root.append(skip, header, replacement, notice, host, footer);
  if (files.project.startup_notice) say(files.project.startup_notice);
  const launch = files.project.launch_file;
  if (!location.hash && launch) {
    const target = fileAddress(launch.kind, launch.name);
    history.replaceState(pageEntry, "", writeAddress(target.page, target.state));
  }
  await follow();
}
