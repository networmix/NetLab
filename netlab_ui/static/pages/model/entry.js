// What a person types into a field of the panel. It stays on the screen until the model has it: a value that cannot be
// used is marked with its reason, and only the person takes it back. While such a field is there, the text is not whole.
import { tupleKey } from "../../identity.js";
import { button, element } from "../../frame/controls.js";
import { text } from "./text.js";

const entries = new WeakSet(), undone = new WeakMap();  // Why a field is marked and where that is written, by its node.
const refusedIn = node => node.hasAttribute("aria-invalid");
const nameOf = node => node.getAttribute("aria-label") ?? node.closest(".field").querySelector("span").textContent;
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
 * when it cannot be used, false when the person has taken it back, and anything else when the model has it. A promise that
 * can still be called off has `drop()`.
 */
export function entry(node, take) {
  const typed = node.tagName !== "SELECT";
  entries.add(node);
  // The value that the model has, the one that it does not take, and whether another one follows that is being asked about.
  let held = node.value, refused = null, next = false, turn = 0, waits = null;  // An answer about a value that was taken back changes nothing.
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
    // A choice that still waits gives way to the new one.
    if ("asking" in node.dataset) { next = true; waits?.drop?.(); node.setCustomValidity(text.wait); told(node); return; }
    const said = take();
    if (said?.then) wait(said); else done(said);
  }
  function wait(said) {
    const asked = node.value, mine = turn;
    waits = said;
    if (said.drop) { said.shown = asked; node.dataset.early = ""; }
    node.setCustomValidity(text.wait);
    node.dataset.asking = "";
    told(node);
    said.catch(error => error.message).then(answer => {
      if (turn !== mine) return;
      delete node.dataset.asking;
      delete node.dataset.early;
      if (node.value === asked) { next = false; done(answer); return; }
      if (answer !== false && typeof answer !== "string") held = asked;
      if (next) { next = false; use(); } else told(node);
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
  node.addEventListener("again", use);
  node.addEventListener("back", event => {
    if (!("asking" in node.dataset) && !refusedIn(node) && node.value === held) return;
    event.preventDefault();
    turn += 1;
    next = false;
    waits?.drop?.();
    delete node.dataset.asking;
    delete node.dataset.early;
    back();
  });
  node.addEventListener("early", event => {
    node.value = event.detail.shown;
    // The choice may not be among those that are offered now.
    if (node.value === event.detail.shown) wait(event.detail); else node.value = held;
  });
  return node;
}

/** Whether the panel waits for an answer about a value, so that it cannot be drawn again. */
export const asking = host => host.querySelector("[data-asking]") !== null;

/** Shows in a new control the choice for its field that waits for NetLab, as the promise that the field had for it. */
export const keepWaiting = (node, said) => node.dispatchEvent(new CustomEvent("early", { detail: said }));

/**
 * Gives back the model's value to every field that shows another one, also while it is asked about. A choice that waits for
 * its turn stays without `early`. Returns the names of the fields.
 */
export const takeBack = (host, early = true) => [...host.querySelectorAll("input, textarea, select")]
  .filter(node => entries.has(node) && (early || !("early" in node.dataset)) && !node.dispatchEvent(new Event("back", { cancelable: true }))).map(nameOf);

/** Uses the values once more that had to wait for the network. */
export function takeWaiting(host) {
  for (const node of host.querySelectorAll("[aria-invalid]")) if (undone.get(node).said === text.wait) node.dispatchEvent(new Event("again"));
}

/**
 * Draws a panel again, and puts back what a person typed and the model does not have. A field is found by its record and
 * name. With `moved` only names have changed and the fields stand in the same order, without those inside `gone`.
 * Returns the names of the fields that are not there any more.
 */
export function keepEntries(host, draw, { moved = false, gone = null } = {}) {
  const all = () => [...host.querySelectorAll("input, textarea")].filter(node => entries.has(node) && !gone?.contains(node));
  const named = () => {
    const counts = new Map();
    return new Map(all().map((node, i) => {
      const name = tupleKey([node.closest("[data-record]")?.dataset.record ?? node.closest("fieldset")?.querySelector("legend")?.textContent, node.closest("[data-field]")?.dataset.field, node.getAttribute("aria-label")]), n = counts.get(name) ?? 0;
      counts.set(name, n + 1);
      return [moved ? i : tupleKey([name, n]), node];
    }));
  };
  const kept = [...named()].filter(([, node]) => node.getAttribute("aria-invalid")).map(([name, node]) => [name, nameOf(node), { value: node.value, said: undone.get(node).said }]);
  draw();
  const now = kept.length ? named() : new Map();
  for (const [name, , detail] of kept) now.get(name)?.dispatchEvent(new CustomEvent("keep", { detail }));
  return kept.filter(([name]) => !now.has(name)).map(([, label]) => label);
}
