// Runs the open model. It is saved first, so that the results belong to a file.
import { button, dialog, element, field, form, input } from "../../frame/controls.js";
import { inputsOf } from "./inputs.js";
import { save } from "./save.js";
import { amount } from "./parts.js";
import { text } from "./text.js";

const words = text.run;
/** Why the model cannot run now, or null. */
export const missing = ({ valid, questions }) => !valid ? words.mend : questions.length ? null : words.ask;

/** What a run computes and keeps when nobody has chosen: all questions, and only what they need. */
export const standard = { questions: null, solve: null, build: null, loads: false, delivery: false, timeLoads: false };

/** The chosen questions that the model still has, or null for all of them. */
export function chosen({ questions }, options) {
  const some = options.questions?.filter(one => questions.some(({ name }) => name === one)) ?? [];
  return some.length && some.length < questions.length ? some : null;
}

/** What the server gets for the options. A study has its questions and readings in the file, so only the limits are left to choose. */
export function settings(now, options) {
  const { solve, build, loads, delivery, timeLoads } = options, limits = { ...solve ? { timeout: solve } : {}, ...build ? { build_timeout: build } : {} };
  if (now.study) return limits;
  const time = delivery || timeLoads ? { time_outputs: { delivery, tables_at: [], ...timeLoads ? { loads: true } : {} } } : {};
  return { ...limits, questions: chosen(now, options) ?? [], settings: { ...loads ? { outputs: { loads: true } } : {}, ...time } };
}

/** `checked()` waits for NetLab and gives { valid, questions, study } of the present text. */
export async function run(app, checked, options, visit) {
  const { draft } = app, now = await visit(checked()), problem = missing(now);
  if (problem) { app.say(problem); return; }
  if (draft.changed || !draft.id) await save(app, visit, words.save);
  if (draft.changed || !draft.id) return;
  // A new file has an address of its own, and this visit ended with the old one. The person still wants the run, unless
  // they have opened another file.
  const { id, revision, opening } = draft, inputs = await inputsOf(app, draft.text, id, app);
  if (draft.opening !== opening) return;
  await app.run({ [now.study ? "study" : "model"]: { id, revision, ...inputs, ...settings(now, options) } });
}

/** Asks what a run computes, how long it may take and what it keeps. `set` gets the options. */
export function askOptions(app, { questions, study }, options, set) {
  const { solve_seconds: solve, build_seconds: build } = app.files.project.limits, timed = questions.some(one => one.type === "loss_over_time"), still = questions.some(one => one.type !== "loss_over_time");
  const box = (label, on) => { const node = element("input", { type: "checkbox", checked: on ? "" : null }); return { node, row: element("label", { class: "choice" }, node, label) }; };
  const limit = (value, most) => input({ value: value ?? "", inputmode: "decimal", placeholder: words.most(most) });
  const some = chosen({ questions }, options), asks = questions.map(({ name }) => [name, box(name, !some || some.includes(name))]), longest = limit(options.solve, solve), building = limit(options.build, build);
  const keep = { loads: still && box(words.loads, options.loads), delivery: timed && box(words.delivery, options.delivery), timeLoads: timed && box(words.timeLoads, options.timeLoads) };
  const group = (title, rows, more = "") => rows.length ? element("fieldset", {}, element("legend", {}, title), ...rows, more) : "";
  const sheet = dialog(words.options, form("model", [
    study ? "" : group(words.questions, asks.map(([, one]) => one.row)),
    field(words.solve, longest, null, element("span", {}, words.seconds)), field(words.build, building, null, element("span", {}, words.seconds)),
    study ? "" : group(words.keep, Object.values(keep).filter(Boolean).map(one => one.row), element("small", {}, words.keepTip)),
  ], text.use, [button(text.cancel, () => sheet.close())], () => {
    const read = (node, most) => { if (!node.value.trim()) return null; const typed = amount(node.value); return typed > 0 && typed <= most ? typed : undefined; };
    const times = [read(longest, solve), read(building, build)], picked = asks.filter(([, one]) => one.node.checked).map(([name]) => name);
    if (times.includes(undefined)) return words.needLimit(times[0] === undefined ? solve : build);
    if (!study && questions.length && !picked.length) return words.needQuestion;
    sheet.close();
    set({ questions: picked.length < asks.length ? picked : null, solve: times[0], build: times[1], ...Object.fromEntries(Object.entries(keep).map(([name, one]) => [name, Boolean(one && one.node.checked)])) });
    return null;
  }));
}
