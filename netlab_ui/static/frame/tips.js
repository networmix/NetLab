// Explanations that open over a name: on hover, on a tap, and with the keyboard. The page itself shows only names and
// values. The explanation of a button belongs to the button and not to a part of it, because a tooltip takes the focus.
import { button, element, isRestoringFocus } from "./controls.js";
import { text } from "./text.js";

const notes = new WeakMap(), own = "button, a, input, select, textarea, summary";
/** The tooltip that the mouse has opened, and that of the node with the focus: { node, box, closed }. */
let pointed = null, focused = null;
let timer = null, resting = null, frame = null, openTopic = () => {};
/** Help calls this to open its topics from tooltips. */
export const onHelp = action => { openTopic = action; };

/** Gives a node an explanation. `lines` are pairs of a name and a value below it, `topic` is the page of Help, and `scroll` allows a long list. */
export function tip(node, said, { lines = [], topic, scroll = false } = {}) {
  if (!said && !lines.length) return node;
  notes.set(node, { said, lines, topic, scroll });
  node.dataset.tip = "";
  if (!node.matches(own)) node.tabIndex = 0;
  return node;
}

/** Makes the explanations of the values in a row one Tab stop. The arrows go from one to the next. */
export function tipRow(row) {
  const stops = [...row.querySelectorAll("[data-tip]")].filter(node => !node.matches(own));
  for (const node of stops.slice(1)) node.tabIndex = -1;
  row.addEventListener("keydown", event => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key], at = stops.indexOf(event.target);
    if (!step || at < 0) return;
    event.preventDefault();
    const next = stops[at + step];
    if (!next) return;
    stops[at].tabIndex = -1;
    next.tabIndex = 0;
    next.focus();
  });
  return row;
}

/**
 * A row that does the same as the first link or button in it, wherever it is pressed. A touch has no other way to an
 * explanation in the row, so there it opens the explanation, while the mouse opens the row.
 */
export function opensRow(row) {
  let touched = false;
  row.addEventListener("pointerdown", event => { touched = event.pointerType === "touch"; });
  row.addEventListener("click", event => {
    if (event.target.closest(own) || touched && held(event)) return;
    row.querySelector("a, button")?.click();
  });
  return row;
}

/** Shows `code` between backticks as code. */
export const rich = said => String(said).split(/(`[^`]+`)/).map(part => part[0] === "`" ? element("code", {}, part.slice(1, -1)) : part);

function drop(tooltip) {
  tooltip?.node.removeAttribute("aria-describedby");
  tooltip?.box.remove();
  return null;
}

/** The mouse has moved on before anything was shown for it. */
function moved() {
  clearTimeout(timer);
  resting = null;
}

/** Shows the tooltip of the node where the mouse comes to rest, or closes the open one when there is none. */
function rest(node) {
  moved();
  resting = node;
  timer = setTimeout(() => node?.matches(":hover") ? point(node) : leave(), node ? 350 : 200);
}

export function hideTip() {
  moved();
  pointed = drop(pointed);
  focused = drop(focused);
}

/** Closes tips whose controls were replaced or hidden by a page update. */
export function dropDetachedTips() {
  const gone = node => !node.isConnected || node.closest("[hidden]") !== null;
  if (pointed && gone(pointed.node)) pointed = drop(pointed);
  if (focused && gone(focused.node)) focused = drop(focused);
  follow();
}

function open(node, id) {
  const { said, lines, topic, scroll } = notes.get(node), host = node.closest("dialog") ?? document.body;
  const box = element("div", { class: scroll ? "tip tip-scroll" : "tip", role: "tooltip", id },
    said ? element("p", {}, ...rich(said)) : "",
    ...lines.map(([name, value]) => element("p", { class: "tip-line" }, element("span", {}, name), " ", ...rich(value))),
    topic ? button(text.help.more, () => { hideTip(); openTopic(topic, node); }, { class: "quiet" }) : "");
  host.append(box);
  box.addEventListener("pointerleave", () => rest(null));
  node.setAttribute("aria-describedby", id);
  place(node, box);
  return { node, box, closed: false };
}

function place(node, box) {
  const at = node.getBoundingClientRect(), w = box.offsetWidth, h = box.offsetHeight;
  const above = at.bottom + h + 10 > innerHeight && at.top > h + 10;
  box.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, at.left))}px`;
  const top = above ? at.top - h - 6 : at.bottom + 6;
  box.style.top = `${notes.get(node).scroll ? Math.max(8, Math.min(top, innerHeight - h - 8)) : top}px`;
}

/** Whether a part of a node is in the window and in everything around it that scrolls. */
function inView(node) {
  const { left, right, top, bottom } = node.getBoundingClientRect();
  const meets = room => right > room.left && left < room.right && bottom > room.top && top < room.bottom;
  if (!meets({ left: 0, top: 0, right: innerWidth, bottom: innerHeight })) return false;
  for (let host = node.parentElement; host; host = host.parentElement) {
    if (getComputedStyle(host).overflow !== "visible" && !meets(host.getBoundingClientRect())) return false;
  }
  return true;
}

/**
 * Keeps the tooltip of the focus beside its node for as long as the node has the focus. It is not seen while the node is
 * out of sight, while the mouse shows another one, and after Escape, but it still describes the node.
 */
function follow() {
  if (!focused) return;
  const { node, box, closed } = focused, active = document.activeElement;
  if (active !== node && !box.contains(active)) { focused = drop(focused); return; }
  const seen = !pointed && !closed && inView(node);
  box.style.visibility = seen ? "" : "hidden";
  if (seen) place(node, box);
}

/**
 * Goes with the node that has the focus, until Escape closes its tooltip. A scroll moves the node, and so does what is
 * drawn above it.
 */
function watch(was = null) {
  cancelAnimationFrame(frame);
  if (!focused || focused.closed) return;
  const { left, top } = focused.node.getBoundingClientRect(), at = `${left} ${top}`;
  if (at !== was) follow();
  frame = requestAnimationFrame(() => watch(at));
}

/** Closes the tooltip of the mouse. */
function leave() {
  moved();
  pointed = drop(pointed);
  follow();
}

function point(node) {
  moved();
  if (pointed?.node === node || !node.isConnected || node.closest("[hidden]")) return;
  leave();
  if (focused?.node === node) {
    focused.closed = false;
    watch();
  } else pointed = open(node, "tip");
  follow();
}

const inBox = node => Boolean(pointed?.box.contains(node) || focused?.box.contains(node));
const held = event => {
  const node = event.target.closest?.("[data-tip]");
  return node && notes.has(node) ? node : null;
};

/** Shows the tooltips of this page. The frame calls it once. */
export function watchTips() {
  document.addEventListener("pointerover", event => {
    if (event.pointerType === "touch") return;
    moved();
    if (inBox(event.target)) return;
    const node = held(event);
    if (node && node === pointed?.node) return;
    rest(node);
  });
  document.addEventListener("click", event => {
    const node = held(event);
    if (node && !node.matches(own)) { point(node); return; }
    if (inBox(event.target)) return;
    if (focused) focused.closed = true;
    leave();
  });
  document.addEventListener("focusin", event => {
    const node = held(event);
    if (inBox(event.target)) return;
    const show = node === event.target && node.matches(":focus-visible");
    if (isRestoringFocus()) dropDetachedTips();
    // Restoring focus during a redraw leaves the tooltip under the resting mouse alone.
    if (isRestoringFocus() && (!show || pointed?.node !== node)) focused = drop(focused);
    else if (pointed || focused) hideTip();
    if (!show) return;
    focused = open(node, "tip-focus");
    watch();
  });
  document.addEventListener("keydown", event => {
    const step = { ArrowDown: 32, ArrowUp: -32 }[event.key];
    if (step && focused?.node === event.target && !focused.closed && !pointed
      && focused.box.scrollHeight > focused.box.clientHeight && notes.get(focused.node).scroll) {
      focused.box.scrollTop += step;
      event.preventDefault();
      return;
    }
    if (event.key !== "Escape" || !pointed && (!focused || focused.box.style.visibility === "hidden")) return;
    if (focused) focused.closed = true;
    leave();
    event.preventDefault();
    event.stopPropagation();
  }, true);
  // The mouse may rest over a name already when the last event of a scroll comes, also with its tooltip open, and it does
  // not move again. A name that the scroll has taken from under it stays closed.
  document.addEventListener("scroll", event => {
    if (inBox(event.target)) return;
    const node = resting ?? pointed?.node;
    leave();
    if (node) rest(node);
  }, true);
}
