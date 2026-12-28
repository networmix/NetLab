// Runs the open model. It is saved first, so that the results belong to a file.
import { button, dialog, element, field, form, input } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { save } from "./save.js";
import { amount } from "./parts.js";
import { text } from "./text.js";

const words = text.run;
/** Why the model cannot run now, or null. */
export const missing = ({ valid, questions }) => !valid ? words.mend : questions.length ? null : words.ask;

/** What a run computes and keeps when nobody has chosen: all questions, with the delivery and the recovery of those over time. */
export const standard = { questions: null, solve: null, build: null, loads: false, delivery: true, recovery: true, timeLoads: false };

/** The chosen questions that the model still has, or null for all of them. */
export function chosen({ questions }, options) {
  const some = options.questions?.filter(one => questions.some(({ name }) => name === one)) ?? [];
  return some.length && some.length < questions.length ? some : null;
}

/** What the server gets for the options. A study has its questions and readings in the file, so only the limits are left to choose. */
export function settings(now, options) {
  const { solve, build, loads, delivery, recovery, timeLoads } = options, limits = { ...solve ? { timeout: solve } : {}, ...build ? { build_timeout: build } : {} };
  if (now.study) return limits;
  const questions = chosen(now, options);
  const timed = now.questions.some(one => one.type === "loss_over_time" && (!questions || questions.includes(one.name)));
  const time = timed && (!delivery || !recovery || timeLoads) ? {
    time_outputs: { delivery, tables_at: [], ...recovery ? { recovery: true } : {}, ...timeLoads ? { loads: true } : {}, fullest: true },
  } : {};
  return { ...limits, questions: questions ?? [], settings: { ...loads ? { outputs: { loads: true } } : {}, ...time } };
}

/** Runs what the person sees: `mine` is what an action gets, with { text, read, questions, study } as its answer. */
export async function run(app, mine, options, visit) {
  const { draft } = app, { answer } = mine;
  let saved = null;
  if (draft.changed || !draft.id) {
    saved = await save(app, mine, visit, words.save);
    if (!saved) return;
  }
  try { await app.run(mine, { study: answer.study, settings: settings(answer, options) }); } catch (error) {
    // The person has gone away, and the page says what was done until then.
    throw saved && error.code === "left" ? new Error(`${words.saved(saved.file)}. ${error.message}`) : error;
  }
}

/** The most seconds that a run may take to build its network. The server gives a map from Census data more. */
export const mostToBuild = ({ census }, limits) => census ? limits.longest_build_seconds : limits.build_seconds;

/** Asks what a run computes, how long it may take and what it keeps. `set` gets the options. */
export function askOptions(app, answer, options, set) {
  const { questions, study } = answer, { limits } = app.files.project, { solve_seconds: solve } = limits, build = mostToBuild(answer, limits), timed = questions.some(one => one.type === "loss_over_time"), still = questions.some(one => one.type !== "loss_over_time");
  const box = (label, on) => { const node = element("input", { type: "checkbox", checked: on ? "" : null }); return { node, row: element("label", { class: "choice" }, node, label) }; };
  const limit = (value, most) => input({ value: value ?? "", inputmode: "decimal", placeholder: words.most(most) });
  const some = chosen({ questions }, options), asks = questions.map(({ name }) => [name, box(name, !some || some.includes(name))]), longest = limit(options.solve, solve), building = limit(options.build, build);
  const keep = { loads: still && box(words.loads, options.loads), delivery: timed && box(words.delivery, options.delivery),
    recovery: timed && box(words.recovery, options.recovery), timeLoads: timed && box(words.timeLoads, options.timeLoads) };
  const group = (title, rows, about) => rows.length ? element("fieldset", {}, element("legend", {}, tip(element("span", {}, title), about)), ...rows) : "";
  const sheet = dialog(words.options, form("model", [
    study ? "" : group(words.questions, asks.map(([, one]) => one.row)),
    field(words.solve, longest, null, element("span", {}, words.seconds)), field(words.build, building, null, element("span", {}, words.seconds)),
    study ? "" : group(words.keep, Object.values(keep).filter(Boolean).map(one => one.row), words.keepTip),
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
