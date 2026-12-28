import { button, dialog, element } from "./controls.js";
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
  const describe = one => {
    if (one.status === "changed") {
      const remainder = one.count - (one.addresses?.length ?? 0);
      const members = one.addresses?.length ? ` (${one.addresses.join(", ")}${remainder > 0 ? ` and ${remainder} more` : ""})` : "";
      return `${field(one)} changed from ${value(one.before)} to ${value(one.after)}${members}`;
    }
    const details = one.after && Object.entries(one.after).map(([name, item]) => `${name} ${value(item)}`).join(", ");
    return `${field(one)} ${one.status}${details ? ` (${details})` : ""}`;
  };
  const studyDetails = study => {
    const lines = [
      study.declaration ? `Study declaration ${study.declaration}` : "",
      study.rows ? `Rows changed from ${study.rows.before} to ${study.rows.after}` : "",
      study.axes ? `Row definitions changed for ${study.axes.join(", ")}` : "",
      study.axis_order ? `Axis order changed from ${study.axis_order.before.join(", ")} to ${study.axis_order.after.join(", ")}` : "",
      study.vars ? `Variables changed for ${study.vars.join(", ")}` : "",
      ...(study.settings ?? []).map(one => `${one.field} changed from ${value(one.before)} to ${value(one.after)}`),
      study.definition_unavailable ? "This record does not preserve the original row definitions or variables." : "",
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
    element("p", { class: "note" }, "Inputs differ from the recorded calculation. This run uses the versions shown here."),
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

const unchanged = JSON.stringify([]);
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
 * The versions of the inputs behind the answer in the frame. A model that has changed since then is said in words, with
 * the way to the newest run of the model as it is now, `open(result)`, and to another run, `again()`.
 * Each check also tells the page of the visit, `visit.modelRead(now)`: `now(saved)` is the digest of the model on disk
 * among the results of that model, or null while nobody knows it. So the page and this notice say the same.
 */
export function createInputVersions(replaced, { open, again, restore, say }) {
  const status = element("span", { class: "record-notice-text", role: "status" });
  const actions = element("span", { class: "version-actions" });
  const root = element("div", { class: "input-versions record-notice", role: "region", "aria-label": "Recorded input versions", hidden: "" }, status, actions);
  let current = null, reading = null, shown = null, details = null;

  function show(message, controls = [], expand, { beside = false } = {}) {
    root.className = `input-versions record-notice${beside ? " notice-beside" : ""}`;
    status.replaceChildren(expand ? button(message, expand, { class: "input-version-detail", title: message }) : message);
    actions.replaceChildren(...controls);
    root.hidden = !message && controls.length === 0;
  }

  function clear() {
    current = reading = shown = null;
    details?.close();
    show("");
  }

  const closeButton = () => button(text.close, event => event.currentTarget.closest("dialog").close());

  // What is said here can outlive the visit that found it, so a button asks for the visit of the moment.
  function restoreButton(file) {
    return button(text.record.restore, async event => {
      const control = event.currentTarget, visit = current;
      const use = async row => {
        control.disabled = true;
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
        } finally { control.disabled = false; }
      };
      await use();
    });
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

  const restoring = file => restore && (file.source || file.kind === "plan") ? [restoreButton(file)] : [];

  /**
   * What does not wait for the comparison of the inputs. It is there with the page, so that the answer moves nothing. What
   * has been said of the same record stands until the inputs have been compared again.
   */
  function offer(visit) {
    const was = current?.record, now = visit.record;
    if (was && now && was.id === now.id && was.revision === now.revision) {
      details?.close();
      current = visit;
      return;
    }
    clear();
    if (!now) return;
    current = visit;
    shown = unchanged;
    show("", restoring(now), null, { beside: true });
  }

  async function read(visit) {
    const files = [visit.record, visit.compared].filter(Boolean), mine = {};
    if (visit.signal.aborted || !files.length) return;
    if (current !== visit) clear();
    current = visit;
    reading = mine;
    const paired = files.length > 1;
    try {
      const replies = await Promise.all(files.map(file => askInputs(visit, file)));
      if (reading !== mine) return;
      visit.modelRead?.(saved => modelNow(files[0], replies[0].changes, saved), replies[0].changes);
      const changes = replies.flatMap(({ changes }, at) => changes.map(change => ({ file: files[at], change, paired })));
      const key = JSON.stringify(changes);
      if (shown === key) return;
      shown = key;
      details?.close();
      const [file] = files, use = restoring(file);
      if (!changes.length) { show("", use, null, { beside: true }); return; }
      const differ = (count, more) => `${count} ${more}${count === 1 ? "input" : "inputs"} changed or unavailable`;
      function expand() {
        details = dialog("Recorded input versions", element("div", {},
          element("ul", { class: "input-versions-list" }, ...changes.map(item => element("li", {},
            element("span", {}, versions(item)), ...action(item)))),
          closeButton()));
      }
      const model = changes.find(item => item.file === file && item.change.current !== null && ofModel(file, item.change));
      if (model) {
        // The run beside this one can be of an earlier text of the same model. The list of versions says so.
        const others = changes.filter(item => item !== model && !(ofModel(file, item.change) && item.change.current !== null));
        const message = [text.record.modelChanged, ...others.length ? [differ(others.length, "other ")] : []].join(" · ");
        const ways = alternatives => show(message, [...alternatives, button(text.record.again, again), ...use, button("Input versions", expand)], null, { beside: true });
        ways([]);
        const { files: saved } = await visit.request("/results", { model: file.source.name });
        const same = saved.find(one => one.model_sha256 === model.change.current && one.name !== file.name);
        if (reading === mine && shown === key && same) ways([button(text.record.sameModel, () => open(same))]);
        return;
      }
      if (changes.length === 1 && !paired) {
        show(versions(changes[0]), [...use, ...action(changes[0])], expand);
        return;
      }
      const names = [...new Set(changes.map(item => item.file.name))];
      show(`${differ(changes.length, "")}${paired ? ` · ${names.join(", ")}` : ""}`,
        [...use, button("Input versions", expand)]);
    } catch (error) {
      if (reading !== mine) return;
      // The next check says all of it again.
      if (error.name === "AbortError") { shown = null; return; }
      visit.modelRead?.(() => null);
      if (isRecordChange(error)) throw error;
      shown = null;
      show("Input versions unavailable", restoring(files[0]));
    }
  }

  return { root, clear, offer, read };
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
    element("p", { role: "status" }, noQuestions ? words.noQuestions : words.status[status] ?? status),
    issues.length ? element("ul", {}, ...issues) : "",
    ...sourceLinks,
    noQuestions && !sources.size ? element("p", {}, words.whereToAdd) : "");
}

export function recordNotices(app, notices) {
  if (!notices) return "";
  const groups = new Map();
  for (const notice of notices.rows) {
    const reasons = [...new Set(notice.issues.map(one => JSON.stringify(issueReason(one))))].sort();
    const key = JSON.stringify([notice.status, notice.no_questions, reasons]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(notice);
  }
  return element("div", {},
    ...[...groups.values()].map(group => noticeGroup(app, group)),
    notices.total > notices.rows.length ? element("p", {}, text.record.more(notices.rows.length, notices.total)) : "");
}
