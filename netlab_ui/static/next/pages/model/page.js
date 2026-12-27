// The model page: the open file.
import { element } from "../../frame/controls.js";
import { text } from "./text.js";
import { text as shared } from "../../frame/text.js";

export function mount(host, app) {
  const { draft, files } = app;
  const empty = said => host.replaceChildren(element("p", { class: "empty" }, said));

  async function show({ file }) {
    if (!file) {
      if (draft.file) app.move({ file: draft.file }, { replace: true }); else empty(text.none);
      return;
    }
    if (file !== draft.file) {
      host.replaceChildren();
      const found = await files.find(file);
      if (!found) { empty(shared.missing.file(file)); return; }
      const answer = await draft.open(found, file);
      if (answer.text === null) { empty(text.tooLarge); return; }
    }
    host.replaceChildren(element("pre", { class: "source", tabindex: "0" }, draft.text));
  }
  return { show };
}
