// A model that is too large for the editor. The page says so, checks the file as it is and runs it.
import { button, element } from "../../frame/controls.js";
import { createSeen } from "../../frame/seen.js";
import { byFile } from "../../frame/send.js";
import { chooseFiles, chosenFiles, readWith } from "./inputs.js";
import { askOptions, chosen, missing, run, standard } from "./run.js";
import { text } from "./text.js";

const words = text.large;

export function createLarge(app) {
  const { draft, files } = app, said = element("p", { "aria-live": "polite" }), node = element("div", { class: "empty" });
  let state = {}, asked = null, problem = null, options = standard;
  const holds = () => ({ id: draft.id, revision: draft.revision, text: draft.text, opening: draft.opening, chosen: chosenFiles(state) });
  const seen = createSeen({ holds, changed: () => app.refresh(), place: () => app.place });

  function paint() {
    said.replaceChildren(problem ?? (seen.answer ? words.good : text.status.check));
    node.replaceChildren(element("p", {}, words.size(draft.size, files.project.limits.editor_bytes)), element("p", {}, words.change), said,
      problem ? element("p", {}, button(words.again, () => app.open("model", state, { again: true, replace: true }))) : "");
    app.refresh();
  }

  async function check() {
    const mine = asked = holds(), place = app.place, { id, revision } = mine;
    problem = null;
    seen.drop();
    paint();
    try {
      const read = await readWith((path, body) => app.request(path, body, { signal: place }), { text: draft.text, files: files.beside(draft.file), id, chosen: mine.chosen });
      const answer = await app.request("/preview/file", { id, revision, ...read }, { signal: place });
      if (asked !== mine) return;
      seen.take(mine, { ...answer, text: mine.text, read, valid: true, proof: byFile(mine) });
    } catch (error) {
      if (asked !== mine) return;
      asked = null;  // The next visit checks again.
      if (place?.aborted) return;
      problem = error.issues?.[0]?.message ?? error.message;
    }
    paint();
  }

  const onRun = seen.act(mine => run(app, mine, options).catch(error => app.say(error.message)));
  return {
    node,
    show(next) {
      const same = asked && asked.opening === draft.opening;
      state = next;
      if (!same) options = standard;
      if (JSON.stringify(asked) !== JSON.stringify(holds())) check(); else paint();
    },
    menu: () => [{ label: text.inputs.menu, run: () => chooseFiles(app) }],
    actions() {
      const { answer } = seen, waits = answer ? null : text.held.check, stop = problem ? text.run.mend : answer ? missing(answer) : waits, some = answer && !answer.study && chosen(answer, options);
      return [
        {
          id: "run", label: answer?.rows > 1 ? text.run.many(answer.rows) : text.run.one, primary: true,
          about: stop ?? (some ? text.run.some(some.length, answer.questions.length) : null), disabled: app.running || stop !== null, waits: problem ? null : waits, run: onRun,
        },
        { id: "options", icon: "⋯", label: text.run.options, disabled: stop !== null, run: () => askOptions(app, answer, options, next => { options = next; app.refresh(); }) },
      ];
    },
    status: () => [],
  };
}
