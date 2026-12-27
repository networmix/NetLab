// A project input can be opened from the command line and read in place.
import { element } from "../../frame/controls.js";
import { text as shared } from "../../frame/text.js";
import { text } from "./text.js";

export function mount(host, app) {
  async function show({ file }, visit) {
    host.replaceChildren();
    const found = file && await visit(app.files.find(file, visit));
    if (found?.kind !== "input") {
      host.replaceChildren(element("p", { class: "empty" }, file ? shared.missing.file(file) : text.none));
      return;
    }
    const answer = await visit.request("/source", { id: found.id });
    host.replaceChildren(element("h1", {}, file),
      answer.text === null ? element("p", {}, text.unavailable) :
        element("pre", { class: "input-source", tabindex: "0" }, answer.text));
  }

  return { show };
}
