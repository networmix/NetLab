import { element, select } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { text } from "./text.js";

/** Keep the full label in the menu and in the title of the closed field. */
export function savedRunSelect(options, chosen) {
  const control = select(options, chosen);
  control.className = "study-run-name";
  const title = options.find(([key]) => key === chosen)?.[1];
  if (title) control.title = title;
  return control;
}

export function comparePicker(options, chosen, change, reason = "", choices = [], { saved = false, explanation = text.versusTip } = {}) {
  const menu = [["", options.length ? text.chooseRun : text.noVersus], ...options];
  const versus = (saved ? savedRunSelect : select)(menu, chosen ?? "");
  versus.setAttribute("aria-label", text.versus);
  versus.addEventListener("change", () => change(versus.value || null));
  return element("div", { class: "study-runs study-versus" },
    element("div", { class: "picker" }, tip(element("span", { class: "compare-with-label" }, text.versus), explanation, { scroll: saved }), versus),
    ...choices,
    reason ? element("p", { class: "note", role: "status" }, reason) : "");
}
