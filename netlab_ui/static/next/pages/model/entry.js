// What a person types into a field of the panel. It stays on the screen until the model has it: a value that cannot be
// used is marked with its reason, and only the person takes it back. While such a field is there, the text is not whole.
import { button, element } from "../../frame/controls.js";
import { text } from "./text.js";

const undone = new WeakMap();  // Why a field is marked and where that is written, by its node.
const told = node => node.dispatchEvent(new Event("entry", { bubbles: true }));

/** Shows why a value is not in the model, with the way back to the one that is. */
function mark(node, said, back) {
  clear(node);
  const line = element("p", { class: "problem entry", role: "alert" }, element("span", {}, said), back ? button(text.restore, back, { class: "quiet" }) : "");
  // The words of a label are the name of its field, so the reason stands behind the label.
  const host = node.closest(".prop, .may-vary, .variant, .variant-row, td"), beside = node.closest(".with-unit, .with-list, .field") ?? node;
  if (host) host.append(line); else (beside.closest(".field") ?? beside).after(line);
  undone.set(node, { said, line });
}
function clear(node) {
  undone.get(node)?.line.remove();
  undone.delete(node);
  node.setCustomValidity("");
  node.removeAttribute("aria-invalid");
}

/**
 * Makes a control an entry of the model. `take()` uses its value, and says what became of it, at once or later: a text
 * when it cannot be used, false when the person has taken it back, and anything else when the model has it.
 */
export function entry(node, take) {
  const typed = node.tagName !== "SELECT";
  let held = node.value, refused = null;  // The value that the model has, and the one that it does not take.
  const back = () => { node.value = held; refused = null; clear(node); told(node); };
  const refuse = said => {
    refused = { value: node.value, said };
    if (typed) { mark(node, said, () => { back(); node.focus(); }); node.setCustomValidity(said); node.setAttribute("aria-invalid", "true"); }
    else { node.value = held; mark(node, said); }
    told(node);
  };
  function done(said) {
    if (said === false) back();
    else if (typeof said === "string") refuse(said);
    else { held = node.value; refused = null; clear(node); told(node); }
  }
  function use() {
    const said = take();
    if (!said?.then) { done(said); return; }
    node.setCustomValidity(text.wait);
    node.dataset.asking = "";
    told(node);
    const asked = node.value;
    said.catch(error => error.message).then(answer => {
      delete node.dataset.asking;
      if (node.value === asked) { done(answer); return; }
      // The person types the next value already, which is taken when they leave the field.
      if (answer !== false && typeof answer !== "string") held = asked;
      told(node);
    });
  }
  node.addEventListener("input", () => { if (typed) clear(node); });
  node.addEventListener("change", use);
  // A refused value that a person types once more is no change for the browser.
  node.addEventListener("blur", () => { if (typed && refused?.value === node.value && node.validity.valid) refuse(refused.said); });
  node.addEventListener("keydown", event => {
    if (!typed || node.validity.valid || "asking" in node.dataset) return;
    if (event.key === "Escape") { event.stopPropagation(); back(); }
    if (event.key === "Enter" && node.tagName === "INPUT") { event.preventDefault(); use(); }
  });
  node.addEventListener("keep", event => { node.value = event.detail.value; refuse(event.detail.said); });
  return node;
}

/** Whether the panel waits for an answer about a value, so that it cannot be drawn again. */
export const asking = host => host.querySelector("[data-asking]") !== null;

/** Draws a panel again, and puts back what a person typed and the model does not have. */
export function keepEntries(host, draw) {
  const named = () => {
    const counts = new Map();
    return new Map([...host.querySelectorAll("input, textarea")].map(node => {
      const name = [node.closest("fieldset")?.querySelector("legend")?.textContent, node.closest("[data-field]")?.dataset.field, node.getAttribute("aria-label")].join("|"), n = counts.get(name) ?? 0;
      counts.set(name, n + 1);
      return [`${name}|${n}`, node];
    }));
  };
  const kept = [...named()].filter(([, node]) => node.getAttribute("aria-invalid")).map(([name, node]) => [name, { value: node.value, said: undone.get(node).said }]);
  draw();
  const now = kept.length ? named() : new Map();
  for (const [name, detail] of kept) now.get(name)?.dispatchEvent(new CustomEvent("keep", { detail }));
}
