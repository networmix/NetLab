import { button, choose, dialog, element } from "./controls.js";
import { tip } from "./tips.js";
import { text } from "./text.js";

// A link within the same record keeps the revision of the answer it came from.
export function recordAddress(state, from) {
  if (state.record && state.record === from.record && !Object.hasOwn(state, "revision")) {
    return { ...state, revision: from.revision };
  }
  return state;
}

/** Give a visit the checked record named by its address. */
export async function readRecord(files, state, visit, again) {
  const expected = state.revision;
  const record = await visit(files.openRecord(state.record, visit, { expected, again }));
  if (record && expected && expected !== record.revision) {
    throw Object.assign(new Error(), { code: "record_changed" });
  }
  visit.record = record;
  return record;
}

/** Goes to the current record. A case number only has meaning in the record it came from. */
export function currentRecord(page, state, comparison = false) {
  if (comparison) return { page, state: { ...state, versus_revision: null } };
  return { page: page === "case" ? "results" : page, state: { record: state.record, revision: null } };
}

export const isRecordChange = error => error.code === "record_changed" || error.code === "comparison_changed";

const unreadable = ["record-damaged", "record-version", "not-a-record"];
/** Whether the file of a record is there, but cannot be read. */
export const isUnreadable = error => unreadable.includes(error.code);
/** What to say of an error: for a damaged record first what to do, because its reason names only the file and a place in it. */
export const refusalOf = error => error.code === "record-damaged" ? [text.damaged, error.message] : [error.message];

const short = sha256 => sha256.slice("sha256:".length, "sha256:".length + 8);
const versions = ({ file, change, paired }) => [
  ...(paired ? [file.name] : []),
  change.name,
  `Recorded ${change.recorded.length ? change.recorded.map(short).join(", ") : "unavailable"}`,
  `${change.basis ?? "On disk"} ${change.current === null ? "unavailable" : short(change.current)}`,
].join(" · ");

/** The recorded and chosen input versions shown before an action on an answer. */
export function launchInputVersions(changes) {
  if (!changes.length) return "";
  const field = one => (one.count ? [`${one.count} ${one.kind}`, one.field]
    : [one.kind, one.address, one.field]).filter(Boolean).join(" / ");
  const value = one => one === null ? "unset" : typeof one === "string" ? one : JSON.stringify(one);
  const row = (name, shown, description) => tip(element("span", {}, name, " · ", shown), description);
  const describe = one => {
    if (one.status === "changed") {
      const remainder = one.count - (one.addresses?.length ?? 0);
      const members = one.addresses?.length ? ` · ${one.addresses.join(", ")}${remainder > 0 ? ` and ${remainder} more` : ""}` : "";
      return row(field(one), value(one.after), `Previous value: ${value(one.before)}${members}`);
    }
    const details = one.after && Object.entries(one.after).map(([name, item]) => `${name} ${value(item)}`).join(", ");
    return row(field(one), one.status, details);
  };
  const studyDetails = study => {
    const lines = [
      study.declaration ? `Study declaration ${study.declaration}` : "",
      study.rows ? row("Rows", study.rows.after, `Previous value: ${study.rows.before}`) : "",
      study.axes ? `Row definitions changed for ${study.axes.join(", ")}` : "",
      study.axis_order ? row("Axis order", study.axis_order.after.join(", "), `Previous order: ${study.axis_order.before.join(", ")}`) : "",
      study.vars ? `Variables changed for ${study.vars.join(", ")}` : "",
      ...(study.settings ?? []).map(one => row(one.field, value(one.after), `Previous value: ${value(one.before)}`)),
      study.definition_unavailable ? tip(element("span", {}, "Definitions not recorded"), "This record does not preserve the original row definitions or variables.") : "",
    ];
    return element("details", { open: true }, element("summary", {}, "Study changes"),
      element("ul", {}, ...lines.filter(Boolean).map(line => element("li", {}, line))));
  };
  const modelDetails = fields => {
    const shown = fields.changes.reduce((total, one) => total + (one.count ?? 1), 0);
    return element("details", { open: true },
      element("summary", {}, "Effective model changes"),
      element("p", {}, Object.entries(fields.counts ?? {}).map(([kind, count]) => `${kind} ${count}`).join(" · ")),
      element("ul", {}, ...fields.changes.map(one => element("li", {}, describe(one)))),
      shown < fields.total ? element("p", {}, `Showing ${shown} of ${fields.total} changes`) : "");
  };
  return element("section", { "aria-label": "Recorded input versions" },
    element("ul", { class: "input-versions-list" }, ...changes.map(change =>
      element("li", {}, element("span", {}, versions({ change })),
        change.comparison_too_large ? element("span", {}, "Too large to compare") : "",
        change.comparison_unavailable ? element("span", {}, "Effective model comparison unavailable") : "",
        change.study ? studyDetails(change.study) : "",
        change.fields ? modelDetails(change.fields) : ""))));
}

/** A record that is replaced while the server reads it is a conflict. Asked again, the server says what became of it. */
async function askInputs(visit, file, more) {
  const ask = () => visit.request("/screens/inputs", { id: file.id, revision: file.revision, ...more });
  try {
    return await ask().catch(error => {
      if (error.code !== "conflict") throw error;
      return ask();
    });
  } catch (error) {
    if (file === visit.compared && error.code === "record_changed") error.code = "comparison_changed";
    throw error;
  }
}

const ofModel = (file, change) => change.name === file.source?.name;

/**
 * The digest of the model file of a record as it is on disk now, or null if nobody knows it. `changes` are what the check
 * of its inputs found, and `saved` are the results of that model.
 */
function modelNow(file, changes, saved) {
  if (!file.source?.id && !file.source?.read) return null;
  const change = changes.find(one => ofModel(file, one));
  return change ? change.current : saved.find(one => one.name === file.name)?.model_sha256 ?? null;
}

/**
 * The versions of the inputs behind the answer, in the status line. Nothing is said of a run whose inputs are as they
 * were. A model that has changed since then is said in words, with the way to the newest run of the model as it is now,
 * `open(result)`, and to another run, `again()`.
 * Each check also tells the page of the visit, `visit.modelRead(now)`: `now(saved)` is the digest of the model on disk
 * among the results of that model, or null while nobody knows it. So the page and this notice say the same.
 */
export function createInputVersions(replaced, { open, again, restore, say }) {
  const status = element("span", { class: "input-versions-text", role: "status" });
  const actions = element("span", { class: "version-actions" });
  const root = element("div", { class: "input-versions", role: "region", "aria-label": "Recorded input versions", hidden: "" }, status, actions);
  let current = null, reading = null, shown = null, details = null, closeWays = null;

  /**
   * What is said, in parts, and what can be done about it: [name, what it does]. A long name of a file gives way to the
   * words around it. On a phone the actions are in one menu, and what is said besides is left to the list of versions.
   */
  function show({ name = "", said = "", more = "", about = "", reason = "" } = {}, ways = []) {
    const words = text.record;
    status.replaceChildren(...name ? [element("span", { class: "versions-name" }, name), " · "] : [],
      tip(element("span", {}, said), [reason, about].filter(Boolean).join(" ")),
      ...more ? [tip(element("span", { class: "versions-more" }, ` · ${more}`), words.affectedHelp)] : []);
    actions.replaceChildren(...ways.map(([label, run]) => button(label, event => run(event.currentTarget))),
      ...ways.length ? [button("⋯", event => { closeWays = choose(event.currentTarget, text.record.ways, ways); }, {
        class: "versions-menu", "aria-label": text.record.ways, title: text.record.ways, "aria-haspopup": "menu" })] : []);
    root.hidden = !said;
  }

  function clear() {
    current = reading = shown = null;
    details?.close();
    closeWays?.();
    show();
  }

  const closeButton = () => button(text.close, event => event.currentTarget.closest("dialog").close());

  // What is said here can outlive the visit that found it, so a button asks for the visit of the moment.
  function restoring() {
    const file = current?.record;
    return restore && file && (file.source || file.kind === "plan") ? [[text.record.restore, async control => {
      const visit = current;
      const use = async row => {
        if (control) control.disabled = true;
        try {
          const saved = await askInputs(visit, file, { restore: true, ...(row === undefined ? {} : { row }) });
          if (visit !== current) return;
          if (!saved.rows) { await restore(visit, saved); return; }
          details = dialog("Choose the model of a study row", element("div", {},
            element("div", { class: "menu-list" }, ...saved.rows.map(name => button(name, () => {
              details.close();
              void use(name);
            }))), closeButton()));
        } catch (error) {
          if (visit !== current || error.name === "AbortError") return;
          if (isRecordChange(error)) replaced(visit);
          else say(error.message);
        } finally { if (control) control.disabled = false; }
      };
      await use();
    }]] : [];
  }

  function difference({ file, change }) {
    return button("Compare versions", async event => {
      const control = event.currentTarget, visit = current;
      control.disabled = true;
      try {
        const { diff } = await askInputs(visit, file, { compare: { name: change.name, on_disk: change.current } });
        if (visit !== current) return;
        control.closest("dialog")?.close();
        if (diff === undefined) { await read(visit); return; }
        dialog(change.name, element("div", {}, element("pre", { class: "input-diff" }, diff), closeButton()));
      } catch (error) {
        if (visit !== current || error.name === "AbortError") return;
        if (isRecordChange(error)) replaced(visit);
        else dialog(change.name, element("div", {}, element("p", { role: "status" }, error.message), closeButton()));
      } finally { control.disabled = false; }
    });
  }

  function action(item) {
    if (item.change.comparison_too_large) return [element("span", {}, "Too large to compare")];
    return item.change.can_compare ? [difference(item)] : [];
  }

  /** What has been said of the same record stands until its inputs have been compared again. */
  function offer(visit) {
    const was = current?.record, now = visit.record;
    if (was && now && was.id === now.id && was.revision === now.revision) {
      details?.close();
      current = visit;
      return;
    }
    clear();
    if (now) current = visit;
  }

  async function read(visit) {
    const files = [visit.record, visit.compared].filter(Boolean), mine = {};
    if (visit.signal.aborted || !files.length) return;
    if (current !== visit) clear();
    current = visit;
    reading = mine;
    const [file] = files, paired = files.length > 1;
    try {
      const replies = await Promise.all(files.map(one => askInputs(visit, one)));
      if (reading !== mine) return;
      visit.modelRead?.(saved => modelNow(file, replies[0].changes, saved), replies[0].changes);
      const changes = replies.flatMap((reply, at) => reply.changes.map(change => ({ file: files[at], change, paired })));
      const key = JSON.stringify(changes);
      if (shown === key) return;
      shown = key;
      details?.close();
      if (!changes.length) { show(); return; }
      const words = text.record, last = name => name.split("/").at(-1);
      const about = [...new Set(changes.flatMap(item => [item.file.name, item.change.name]))].join("\n");
      function expand() {
        details = dialog("Recorded input versions", element("div", {},
          element("ul", { class: "input-versions-list" }, ...changes.map(item => element("li", {},
            element("span", {}, versions(item)), ...action(item)))),
          closeButton()));
      }
      const list = [words.versions, expand];
      const model = changes.find(item => item.file === file && ofModel(file, item.change));
      if (model?.change.current === null) {
        const others = changes.length - 1;
        show({ name: last(model.change.name), said: words.isUnavailable, reason: words.unavailableHelp, about,
          more: others ? words.inputsChanged(others, "other ") : "" }, [...restoring(), list]);
        return;
      }
      if (model) {
        const others = changes.length - 1;
        const said = { said: words.modelChanged, more: others ? words.inputsChanged(others, "other ") : "", about, reason: words.modelChangedHelp };
        const ways = alternatives => show(said, [...alternatives, [words.again, () => again()], ...restoring(), list]);
        ways([]);
        const { files: saved } = await visit.request("/results", { model: file.source.name });
        const same = saved.find(one => one.model_sha256 === model.change.current && one.name !== file.name);
        if (reading === mine && shown === key && same) ways([[words.sameModel, () => open(same)]]);
        return;
      }
      const missingBeside = changes.find(item => item.file !== file && item.change.current === null
        && (changes.length === 1 || ofModel(item.file, item.change)));
      if (missingBeside) {
        const { file: compared, change } = missingBeside, others = changes.length - 1;
        show({ name: last(change.name), said: words.isUnavailable, reason: words.comparedUnavailable, about,
          more: others ? words.inputsChanged(others, "other ") : "" },
          [[words.openCompared, () => open(compared)], list]);
        return;
      }
      const ways = [...changes.some(item => item.file === file) ? restoring() : [], list];
      if (changes.length > 1) { show({ said: words.inputsChanged(changes.length), about, reason: words.affectedHelp }, ways); return; }
      const [{ file: of, change }] = changes, other = of !== file;
      show({ name: last(change.name), said: change.current === null ? words.isUnavailable : words.inputChanged, about,
        reason: change.current === null ? words.unavailableHelp : words.changedSince(other) }, ways);
    } catch (error) {
      if (reading !== mine) return;
      // The next check says all of it again.
      if (error.name === "AbortError") { shown = null; return; }
      visit.modelRead?.(() => null);
      if (isRecordChange(error)) throw error;
      shown = null;
      show({ said: text.record.versionsUnavailable }, restoring());
    }
  }

  return { root, clear, offer, read, restoring };
}

/** The notice about the run itself, regardless of the kind of answer a page reads. */
export async function recordStatus(visit) {
  const file = visit.record;
  if (file?.kind !== "run") return null;
  const { notice } = await visit.request("/screens/record", { id: file.id, revision: file.revision, view: "record_status" });
  return notice;
}

export function recordReason(message) {
  const preview = 240;
  if (message.length <= preview) return message;
  return element("details", {}, element("summary", {}, `${message.slice(0, preview)}… ${text.record.fullReason}`),
    element("p", {}, message));
}

export function recordNotice(app, notice) {
  return notice ? noticeGroup(app, [notice]) : "";
}

function issueReason({ message, rule, names = [] }) {
  const inputs = [...new Set(names)].sort();
  const label = message ?? (rule === "missing_input" && inputs.length ? text.record.missingInputs : rule);
  return [label, inputs];
}

function noticeGroup(app, notices) {
  const [{ status, no_questions: noQuestions }] = notices, words = text.record;
  const model = (file, state, label) => element("a", { href: app.href("model", { file, ...state }) }, label);
  const reasons = new Map(), sources = new Set();
  for (const { issues, source } of notices) {
    if (source) sources.add(source);
    for (const issue of issues) {
      const reason = issueReason(issue), key = JSON.stringify(reason);
      const entry = reasons.get(key) ?? { reason, links: new Map() };
      for (const { file, line, column } of issue.places ?? []) {
        if (file) entry.links.set(JSON.stringify([file, line, column]), { file, line, column });
      }
      reasons.set(key, entry);
    }
  }
  const issues = [...reasons.values()].map(({ reason: [label, inputs], links }) => element("li", {},
    recordReason(inputs.length ? `${label}: ${inputs.map(name => JSON.stringify(name)).join(", ")}` : label),
    ...[...links.values()].map(({ file, line, column }) => element("span", {}, " ", ...line > 0
      ? [model(file, { left: "yaml", line, column }, words.line(file, line)), words.historicalLine]
      : [model(file, {}, file)]))));
  const sourceLinks = [...sources].map(file => element("p", {}, noQuestions
    ? model(file, { left: "outline", focus: "questions" }, sources.size === 1 ? words.addQuestion : `${words.addQuestion} · ${file}`)
    : model(file, {}, sources.size === 1 ? words.model : file)));
  const rows = notices.map(notice => notice.row).filter(Boolean);
  return element("section", { class: "run-status-notice" },
    rows.length ? element("h3", {}, rows.join(", ")) : "",
    element("p", { role: "status" }, noQuestions ? tip(element("span", {}, words.noQuestions), sources.size ? null : words.whereToAdd) : words.status[status] ?? status),
    issues.length ? element("ul", {}, ...issues) : "",
    ...sourceLinks);
}

export function recordNotices(app, notices, { reading = true } = {}) {
  if (!notices) return "";
  const groups = new Map();
  for (let notice of notices.rows) {
    if (!reading) {
      const issues = notice.issues.filter(issue => issue.rule !== "record-reading");
      if (!issues.length && notice.issues.length) continue;
      notice = { ...notice, issues };
    }
    const reasons = [...new Set(notice.issues.map(one => JSON.stringify(issueReason(one))))].sort();
    const key = JSON.stringify([notice.status, notice.no_questions, reasons]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(notice);
  }
  return element("div", {},
    ...[...groups.values()].map(group => noticeGroup(app, group)),
    notices.total > notices.rows.length ? element("p", {}, text.record.more(notices.rows.length, notices.total)) : "");
}
