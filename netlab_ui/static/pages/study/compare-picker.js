import { element, select } from "../../frame/controls.js";
import { tip } from "../../frame/tips.js";
import { text } from "./text.js";

export function comparePicker(options, chosen, change, reason = "", choices = []) {
  const versus = select([["", text.noVersus], ...options], chosen ?? "");
  versus.addEventListener("change", () => change(versus.value || null));
  return element("div", { class: "study-runs study-versus" },
    element("label", { class: "picker" }, tip(element("span", {}, text.versus), text.versusTip), versus),
    ...choices,
    reason ? element("p", { class: "note", role: "status" }, reason) : "");
}
