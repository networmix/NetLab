// The answer of the saved records beside the source, named by the version of the file that gave it.
import { element } from "./dom.js";

const short = digest => digest.replace("sha256:", "").slice(0, 8);

export function answerLabel(source, evidence) {
  if (!source) return "These records do not name a file.";
  const title = `Answer of ${source.name}, version ${short(source.sha256)}.`;
  if (!evidence) return title;
  const { saved, dirty } = evidence;
  if (saved.id !== source.id) return `${title} Another file is open.`;
  if (dirty) return `${title} The draft has unsaved changes.`;
  return saved.sha256 === source.sha256 ? `${title} The open file is the same.`
    : `${title} The open file is version ${short(saved.sha256)}.`;
}

export function createAnswer(context) {
  const label = element("p", { class: "project-answer-label", role: "status" });
  const outlet = element("div", { class: "screen" });
  const root = element("section", { class: "project-answer", "aria-label": "Previous answer", hidden: "" }, label, outlet);
  let source;
  let screen;

  function draw() {
    const text = source === undefined ? "" : answerLabel(source, context.draftEvidence);
    if (label.textContent !== text) label.textContent = text;
  }

  context.on("draft-evidence", draw);
  context.signal.addEventListener("abort", () => screen?.close(), { once: true });
  return {
    root,
    // The records stay the ones first shown, so a new run does not replace the answer being compared.
    show() {
      screen ??= context.embed(outlet, "study", answer => {
        source = answer.source;
        draw();
      });
    },
    reset() {
      screen?.close();
      screen = source = undefined;
      outlet.replaceChildren();
      draw();
    },
  };
}
