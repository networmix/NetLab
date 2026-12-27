// The record that an address names, for every page of the results.
import { button, dialog, element } from "./controls.js";
import { text } from "./text.js";

/** Opens the record, so that the server can answer about it. When the project has no such file, the page says so and gets false. */
export async function openRecord({ files }, host, path, visit) {
  if (!path || await visit(files.openRecord(path, visit))) return true;
  host.append(element("p", { class: "empty" }, text.missing.file(path)));
  return false;
}

const short = sha256 => sha256.slice("sha256:".length, "sha256:".length + 8);
const versions = one => [
  one.name,
  `Recorded ${one.recorded.map(short).join(", ")}`,
  one.current === null ? "Current version unavailable" : `Current ${short(one.current)}`,
].join(" · ");

/** One place in the frame for the versions of the inputs behind its numbers. */
export function createInputVersions() {
  const status = element("span", { role: "status" });
  const root = element("div", { class: "input-versions", role: "region", "aria-label": "Recorded input versions", hidden: "" }, status);
  const actions = element("span", { class: "version-actions" });
  root.append(actions);

  function show(message, action) {
    status.textContent = message;
    actions.replaceChildren(...action ? [action] : []);
    root.hidden = !message;
  }

  function closeButton() {
    return button(text.close, event => event.currentTarget.closest("dialog").close());
  }

  function difference(ask, name) {
    return button("Compare versions", async event => {
      const control = event.currentTarget;
      control.disabled = true;
      try {
        const { diff } = await ask({ compare: name });
        control.closest("dialog")?.close();
        dialog(name, element("div", {}, element("pre", { class: "input-diff" }, diff), closeButton()));
      } catch (error) {
        if (error.name !== "AbortError") {
          control.closest("dialog")?.close();
          dialog(name, element("div", {}, element("p", { role: "status" }, error.message), closeButton()));
        }
      } finally { control.disabled = false; }
    });
  }

  return {
    root,
    clear: () => show(""),
    async read(file, visit) {
      const ask = more => visit.request("/screens/inputs", { id: file.id, ...more });
      try {
        const { changes } = await ask();
        if (!changes.length) { show(""); return; }
        if (changes.length === 1) {
          const [one] = changes;
          show(versions(one), one.can_compare ? difference(ask, one.name) : null);
          return;
        }
        show(`${changes.length} inputs changed or unavailable`, button("Input versions", () => {
          dialog("Recorded input versions", element("div", {},
            element("ul", { class: "input-versions-list" }, ...changes.map(one => element("li", {},
              element("span", {}, versions(one)), ...one.can_compare ? [difference(ask, one.name)] : []))),
            closeButton()));
        }));
      } catch (error) {
        if (error.name !== "AbortError") show("Input versions unavailable");
      }
    },
  };
}
