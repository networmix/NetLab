import { element, select } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { text } from "./text.js";

/** Keep the distinguishing beginning and end of the label in the closed menu. */
export function savedRunSelect(options, chosen) {
  const shorten = label => label.length > 26 ? `${label.slice(0, 15).trimEnd()}…${label.slice(-10).trimStart()}` : label;
  const control = select(options.map(([key, label]) => [key, shorten(label)]), chosen);
  for (const [index, [, label]] of options.entries()) {
    control.children[index].setAttribute("title", label);
    control.children[index].setAttribute("aria-label", label);
  }
  const title = options.find(([key]) => key === chosen)?.[1];
  if (title) control.title = title;
  return control;
}

export function comparePicker(options, chosen, change, reason = "", choices = [], { compact = false } = {}) {
  const menu = [["", text.noVersus], ...options];
  const versus = (compact ? savedRunSelect : select)(menu, chosen ?? "");
  versus.addEventListener("change", () => change(versus.value || null));
  return element("div", { class: "study-runs study-versus" },
    element("label", { class: "picker" }, tip(element("span", {}, text.versus), text.versusTip), versus),
    ...choices,
    reason ? element("p", { class: "note", role: "status" }, reason) : "");
}
