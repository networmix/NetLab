// Explanations that open over a name: on hover, on a tap, and with the keyboard. The page itself shows only names and
// values. The explanation of a button belongs to the button and not to a part of it, because a tooltip takes the focus.
import { button, element } from "./controls.js";
import { text } from "./text.js";

const notes = new WeakMap(), own = "button, a, input, select, textarea, summary";
let shown = null, timer = null, openTopic = () => {};
/** Help calls this to open its topics from tooltips. */
export const onHelp = action => { openTopic = action; };

/** Gives a node an explanation. `lines` are pairs of a name and a value below it, and `topic` is the page of Help that says more. */
export function tip(node, said, { lines = [], topic } = {}) {
  if (!said && !lines.length) return node;
  notes.set(node, { said, lines, topic });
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

/** Shows `code` between backticks as code. */
export const rich = said => String(said).split(/(`[^`]+`)/).map(part => part[0] === "`" ? element("code", {}, part.slice(1, -1)) : part);

export function hideTip() {
  clearTimeout(timer);
  shown?.node.removeAttribute("aria-describedby");
  shown?.box.remove();
  shown = null;
}

function show(node) {
  if (shown?.node === node || !node.isConnected) return;
  hideTip();
  const { said, lines, topic } = notes.get(node), host = node.closest("dialog") ?? document.body;
  const box = element("div", { class: "tip", role: "tooltip", id: "tip" },
    said ? element("p", {}, ...rich(said)) : "",
    ...lines.map(([name, value]) => element("p", { class: "tip-line" }, element("span", {}, name), " ", ...rich(value))),
    topic ? button(text.help.more, () => { hideTip(); openTopic(topic, node); }, { class: "quiet" }) : "");
  host.append(box);
  const at = node.getBoundingClientRect(), w = box.offsetWidth, h = box.offsetHeight;
  const above = at.bottom + h + 10 > innerHeight && at.top > h + 10;
  box.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, at.left))}px`;
  box.style.top = `${above ? at.top - h - 6 : at.bottom + 6}px`;
  box.addEventListener("pointerleave", () => { timer = setTimeout(hideTip, 200); });
  node.setAttribute("aria-describedby", "tip");
  shown = { node, box };
}

const held = event => {
  const node = event.target.closest?.("[data-tip]");
  return node && notes.has(node) ? node : null;
};

/** Shows the tooltips of this page. The frame calls it once. */
export function watchTips() {
  document.addEventListener("pointerover", event => {
    if (event.pointerType === "touch") return;
    clearTimeout(timer);
    if (shown?.box.contains(event.target)) return;
    const node = held(event);
    if (node && node === shown?.node) return;
    timer = setTimeout(() => node ? show(node) : hideTip(), node ? 350 : 200);
  });
  document.addEventListener("click", event => {
    const node = held(event);
    if (node && !node.matches(own)) show(node);
    else if (!shown?.box.contains(event.target)) hideTip();
  });
  document.addEventListener("focusin", event => {
    const node = held(event);
    if (node === event.target && node?.matches(":focus-visible")) show(node);
    else if (shown && !shown.box.contains(event.target)) hideTip();
  });
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape" || !shown) return;
    hideTip();
    event.preventDefault();
    event.stopPropagation();
  }, true);
  document.addEventListener("scroll", hideTip, true);
}
