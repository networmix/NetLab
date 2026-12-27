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
  const field = one => [one.kind, one.address, one.field].filter(Boolean).join(" / ");
  const value = one => one === null ? "unset" : typeof one === "string" ? one : JSON.stringify(one);
  const describe = one => {
    if (one.status === "changed") return `${field(one)} changed from ${value(one.before)} to ${value(one.after)}`;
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
  return element("section", { "aria-label": "Recorded input versions" },
    element("p", { class: "note" }, "Inputs differ from the recorded calculation. This run uses the versions shown here."),
    element("ul", { class: "input-versions-list" }, ...changes.map(change =>
      element("li", {}, element("span", {}, versions({ change })),
        change.comparison_too_large ? element("span", {}, "Too large to compare") : "",
        change.comparison_unavailable ? element("span", {}, "Effective model comparison unavailable") : "",
        change.study ? studyDetails(change.study) : "",
        change.fields ? element("details", { open: true },
          element("summary", {}, "Effective model changes"),
          element("p", {}, Object.entries(change.fields.counts ?? {}).map(([kind, count]) => `${kind} ${count}`).join(" · ")),
          element("ul", {}, ...change.fields.changes.map(one => element("li", {}, describe(one)))),
          change.fields.total > change.fields.changes.length
            ? element("p", {}, `Showing ${change.fields.changes.length} of ${change.fields.total} changes`) : "") : ""))));
}

async function askInputs(visit, file, more) {
  try {
    return await visit.request("/screens/inputs", { id: file.id, revision: file.revision, ...more });
  } catch (error) {
    if (file === visit.compared && error.code === "record_changed") error.code = "comparison_changed";
    throw error;
  }
}

/** The versions of the inputs behind the answer in the frame. */
export function createInputVersions(replaced) {
  const status = element("span", { class: "record-notice-text", role: "status" });
  const actions = element("span", { class: "version-actions" });
  const root = element("div", { class: "input-versions record-notice", role: "region", "aria-label": "Recorded input versions", hidden: "" }, status, actions);
  let current = null, reading = null, shown = null, details = null;

  function show(message, controls = [], expand) {
    status.replaceChildren(expand ? button(message, expand, { class: "input-version-detail", title: message }) : message);
    actions.replaceChildren(...controls);
    root.hidden = !message;
  }

  function clear() {
    current = reading = shown = null;
    details?.close();
    show("");
  }

  const closeButton = () => button(text.close, event => event.currentTarget.closest("dialog").close());

  function difference(visit, { file, change }) {
    return button("Compare versions", async event => {
      const control = event.currentTarget;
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

  function action(visit, item) {
    if (item.change.comparison_too_large) return [element("span", {}, "Too large to compare")];
    return item.change.can_compare ? [difference(visit, item)] : [];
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
      const changes = replies.flatMap(({ changes }, at) => changes.map(change => ({ file: files[at], change, paired })));
      const key = JSON.stringify(changes);
      if (shown === key) return;
      shown = key;
      details?.close();
      if (!changes.length) { show(""); return; }
      function expand() {
        details = dialog("Recorded input versions", element("div", {},
          element("ul", { class: "input-versions-list" }, ...changes.map(item => element("li", {},
            element("span", {}, versions(item)), ...action(visit, item)))),
          closeButton()));
      }
      if (changes.length === 1 && !paired) {
        show(versions(changes[0]), action(visit, changes[0]), expand);
        return;
      }
      const names = [...new Set(changes.map(item => item.file.name))];
      show(`${changes.length} ${changes.length === 1 ? "input" : "inputs"} changed or unavailable${paired ? ` · ${names.join(", ")}` : ""}`,
        [button("Input versions", expand)]);
    } catch (error) {
      if (reading !== mine || error.name === "AbortError") return;
      if (isRecordChange(error)) throw error;
      shown = null;
      show("Input versions unavailable");
    }
  }

  return { root, clear, read };
}

/** The notice about the run itself, regardless of the kind of answer a page reads. */
export async function recordStatus(visit) {
  const file = visit.record;
  if (file?.kind !== "run") return null;
  const { notice } = await visit.request("/screens/record", { id: file.id, revision: file.revision, view: "record_status" });
  return notice;
}

export function recordNotice(app, notice) {
  if (!notice) return "";
  const words = text.record;
  const model = (file, state, label) => element("a", { href: app.href("model", { file, ...state }) }, label);
  const issues = notice.issues.map(one => element("li", {}, one.message ?? one.rule,
    ...(one.places ?? []).filter(place => place.file).flatMap(({ file, line, column }) => [" ",
      line > 0 ? model(file, { left: "yaml", line, column }, words.line(file, line)) : model(file, {}, file),
    ])));
  const source = notice.no_questions
    ? notice.source ? model(notice.source, { left: "outline", focus: "questions" }, words.addQuestion) : words.whereToAdd
    : notice.source && model(notice.source, {}, words.model);
  return element("section", { class: "run-status-notice" },
    notice.row ? element("h3", {}, notice.row) : "",
    element("p", { role: "status" }, notice.no_questions ? words.noQuestions : words.status[notice.status] ?? notice.status),
    issues.length ? element("ul", {}, ...issues) : "",
    source ? element("p", {}, source) : "");
}

export function recordNotices(app, notices) {
  if (!notices) return "";
  return element("div", {},
    ...notices.rows.map(notice => recordNotice(app, notice)),
    notices.total > notices.rows.length ? element("p", {}, text.record.more(notices.rows.length, notices.total)) : "");
}
