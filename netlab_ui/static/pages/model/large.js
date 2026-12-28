// A model that is too large for the editor. The page says so, checks the file as it is and runs it.
import { button, element } from "../../frame/controls.js";
import { createSeen } from "../../frame/seen.js";
import { byFile } from "../../frame/send.js";
import { text as frameText } from "../../frame/text.js";
import { tip } from "../../frame/tips.js";
import { chooseFiles, chosenFiles, readWith } from "./inputs.js";
import { askOptions, chosen, missing, run, standard } from "./run.js";
import { text } from "./text.js";

const words = text.large;

export function createLarge(app) {
  const { draft, files } = app, said = element("p", { "aria-live": "polite" }), node = element("div", { class: "empty" });
  let state = {}, asked = null, read = null, problem = null, options = standard;
  let here = null;  // The place that the page was shown in last.
  const holds = () => ({ id: draft.id, revision: draft.revision, text: draft.text, opening: draft.opening, chosen: chosenFiles(state) });
  const seen = createSeen({ holds, changed: () => app.refresh(), place: () => app.place });

  function paint() {
    said.replaceChildren(problem ?? (seen.answer ? frameText.run.good : text.status.check));
    node.replaceChildren(element("p", {}, tip(element("span", {}, words.size(draft.size, files.project.limits.editor_bytes)), words.change)), said,
      problem ? element("p", {}, button(words.again, () => app.open("model", state, { again: true, replace: true }))) : "");
    app.refresh();
  }

  /** The files that the model is read with, in the versions that they have now. */
  const readNow = ({ id, chosen }, place) => readWith((path, body) => app.request(path, body, { signal: place }), { text: draft.text, files: files.beside(draft.file), id, chosen });

  function failed(mine, place, error) {
    if (asked !== mine) return;
    asked = null;  // The next visit checks again.
    if (place?.aborted) return;
    problem = error.issues?.[0]?.message ?? error.message;
    paint();
  }

  async function check() {
    const mine = asked = holds(), place = app.place, { id, revision } = mine;
    problem = null;
    seen.drop();
    paint();
    try {
      read = await readNow(mine, place);
      const answer = await app.request("/preview/file", { id, revision, ...read }, { signal: place });
      if (asked !== mine) return;
      seen.take(mine, { ...answer, text: mine.text, read, valid: true, proof: byFile(mine) });
      paint();
    } catch (error) { failed(mine, place, error); }
  }

  /** Another program can have changed the files. What NetLab said holds again only when all have the same versions. */
  async function look() {
    const mine = asked, place = app.place, { answer } = seen, before = problem;
    if (!answer && !before) return;
    problem = null;
    seen.drop();
    paint();
    try {
      const { revision } = await app.request("/input", { id: mine.id }, { signal: place }), now = await readNow(mine, place);
      if (asked !== mine) return;
      if (revision !== mine.revision) { app.open("model", state, { again: true, replace: true }); return; }
      if (JSON.stringify(now) !== JSON.stringify(read)) { check(); return; }
      if (answer) seen.take(mine, answer);
      problem = before;
      paint();
    } catch (error) { failed(mine, place, error); }
  }
  window.addEventListener("focus", () => { if (asked && here && !here.aborted) look(); });

  const onRun = seen.act(mine => run(app, mine, options).catch(error => app.say(error.message)));
  return {
    node,
    show(next) {
      const same = asked && asked.opening === draft.opening, back = here !== app.place;
      state = next;
      here = app.place;
      if (!same) options = standard;
      if (JSON.stringify(asked) !== JSON.stringify(holds())) check(); else if (back) look(); else paint();
    },
    menu: () => [{ label: text.inputs.menu, run: () => chooseFiles(app) }],
    actions() {
      const { answer } = seen, waits = answer ? null : text.held.check, stop = problem ? text.run.mend : answer ? missing(answer) : waits, some = answer && !answer.study && chosen(answer, options);
      return [
        {
          id: "run", label: text.run.label(answer?.rows), primary: true,
          about: stop ?? (some ? text.run.some(some.length, answer.questions.length) : null), disabled: app.running || stop !== null, waits: problem ? null : waits, run: onRun,
        },
        { id: "options", icon: "⋯", label: text.run.options, disabled: stop !== null, run: () => askOptions(app, answer, options, next => { options = next; app.refresh(); }) },
      ];
    },
    status: () => [],
  };
}
