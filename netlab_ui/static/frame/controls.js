// The controls that every page uses.
import { element } from "../dom.js";
import { text } from "./text.js";

export { element };

export function button(label, action, options = {}) {
  const node = element("button", { type: "button", ...options }, label);
  node.addEventListener("click", action);
  return node;
}

/**
 * Tells whether something in `hosts` is being pressed, with the mouse, a finger or Space, and calls `released` after the
 * end of the press and its click. A button that is drawn again before the release gets no click. Space also ends where its
 * release cannot come, and after `longest`, so that a key which stays down does not hold the page.
 */
export function watchPress(hosts, released, longest = 3000) {
  let press = null, timer = null;
  const begin = key => {
    clearTimeout(timer);
    press = { key };
    if (key) timer = setTimeout(() => end(true), longest);
  };
  const end = (...kinds) => {
    const ended = press;
    if (ended && kinds.includes(ended.key !== null)) setTimeout(() => {
      if (press !== ended) return;
      press = null;
      released();
    });
  };
  for (const host of hosts) {
    host.addEventListener("pointerdown", () => begin(null));
    host.addEventListener("keydown", event => { if (event.key === " " && !event.repeat) begin(event.target); });
    host.addEventListener("focusout", event => { if (press?.key === event.target) end(true); });
  }
  for (const name of ["pointerup", "pointercancel"]) window.addEventListener(name, () => end(false));
  window.addEventListener("keyup", event => { if (event.key === " ") end(true); });
  for (const name of ["blur", "visibilitychange"]) window.addEventListener(name, () => end(true, false));
  return () => press !== null;
}

const said = node => node.dataset.action ?? node.getAttribute("aria-label") ?? node.textContent;
const alike = (old, host) => [...host.querySelectorAll("button, a, input, select, summary, [tabindex]")]
  .filter(node => node.tagName === old.tagName && said(node) === said(old));

/**
 * Gives the focus to a control, or to the one that stands in its place when its part of the page was drawn again: the
 * one with the same place `among` those that read alike, such as the cells of a table.
 */
export function focusOn(old, host = document, among = 0) {
  const found = old.isConnected ? [old] : alike(old, host);
  const node = found[among] ?? found[0] ?? (old.dataset.focus && [...host.querySelectorAll("[data-focus]")]
    .find(one => one.tagName === old.tagName && one.dataset.focus === old.dataset.focus));
  node?.focus({ preventScroll: true });
  return node;
}

const inSight = node => { const { top, bottom } = node.getBoundingClientRect(); return top >= 0 && bottom <= innerHeight; };

let restoringFocus = false;
/** A redraw can give the same control its focus again without any action by the person. */
export const isRestoringFocus = () => restoringFocus;

/**
 * Changes a part of the page without taking the focus away from the control that a person just used, and without moving
 * the page: a page that scrolls loses its place when its content is replaced. With the keyboard the control also stays in
 * sight when more is drawn above it.
 */
export function keepFocus(host, change) {
  const old = host.contains(document.activeElement) ? document.activeElement : null, place = host.scrollTop;
  const shown = old?.matches(":focus-visible") && inSight(old), among = old ? alike(old, host).indexOf(old) : 0;
  change();
  if (place > 0 && host.scrollTop !== place) host.scrollTop = place;
  if (!old || document.activeElement === old) return;
  const wasRestoring = restoringFocus;
  restoringFocus = true;
  try {
    // A control that the change has moved lost the focus on the way.
    if (old.isConnected) { if (document.activeElement === document.body) old.focus({ preventScroll: true }); return; }
    const node = focusOn(old, host, among);
    if (node && shown) node.scrollIntoView({ block: "nearest" });
  } finally { restoringFocus = wasRestoring; }
}

/** Holds the height and remembers focus while the previous answer is off the page. */
export function readingPlace(host, signal) {
  const { scrollHeight: height } = host;
  let top = host.scrollTop;
  const old = host.contains(document.activeElement) ? document.activeElement : null;
  const among = old ? alike(old, host).indexOf(old) : 0;
  const label = element("p", { class: "reading-here" }, text.waits.reading);
  const space = element("div", { "aria-hidden": "true" }, label);
  const position = () => { if (host.scrollTop !== top) host.scrollTop = top; };
  const remember = () => {
    top = host.scrollTop;
    label.hidden = !top;
  };
  const clear = () => {
    host.removeEventListener("scroll", remember);
    signal?.removeEventListener("abort", clear);
    if (space.parentNode === host) {
      remember();
      space.remove();
    }
  };
  return {
    wait() {
      if (height <= host.clientHeight || signal?.aborted) return;
      space.style.height = `${height}px`;
      host.append(space);
      space.style.height = `${Math.max(0, 2 * height - host.scrollHeight)}px`;
      position();
      label.hidden = !host.scrollTop;
      host.addEventListener("scroll", remember);
      signal?.addEventListener("abort", clear, { once: true });
    },
    clear,
    restore() {
      position();
      if (old && document.activeElement === document.body) focusOn(old, host, among);
    },
  };
}

/** The nodes of `selector` with their names. Those of one name are counted. */
function named(roots, selector, nameOf) {
  const times = new Map(), nodes = roots.flatMap(root => [...root?.matches?.(selector) ? [root] : [], ...root?.querySelectorAll?.(selector) ?? []]);
  return nodes.map(node => {
    const name = nameOf(node), time = times.get(name) ?? 0;
    times.set(name, time + 1);
    return [`${name} ${time}`, node];
  });
}
const folds = roots => named(roots, "details, [data-fold]", node => node.dataset.fold ?? (node.className || node.querySelector("summary")?.textContent));
const scrolls = roots => named(roots, ".scroll, .run-scroll", node => node.getAttribute("aria-label")
  ?? node.querySelector("table")?.getAttribute("aria-label") ?? node.querySelector("thead")?.textContent);

/** What a person has opened and how far each table is scrolled, for the parts that take the place of those of `host`. */
export function placesOf(host) {
  const open = new Map(), left = new Map();
  return {
    read() {
      for (const [name, node] of folds([host])) open.set(name, node.open);
      for (const [name, node] of scrolls([host])) left.set(name, node.scrollLeft);
    },
    /** Opens what was open in `parts`, which can still stand outside the page. */
    unfold(parts) { for (const [name, node] of folds(parts)) if (open.has(name)) node.open = open.get(name); },
    /** Only a table on the page can scroll. The focus can move it, so this comes after the focus. */
    scroll() { for (const [name, node] of scrolls([host])) if (left.has(name) && node.scrollLeft !== left.get(name)) node.scrollLeft = left.get(name); },
    clear() { open.clear(); left.clear(); },
  };
}

const markups = new WeakMap();
const markupOf = part => part.outerHTML ?? part.textContent;

/**
 * Puts `parts`, elements or "", in the place of the content of `host`. With `keep`, a part that was drawn with the same
 * markup stays, with everything that a person or the page has changed in it since, and `holders` names the elements
 * that only hold other parts. The parts that stay keep their listeners, so what these read must be the same too.
 */
export function replaceParts(host, parts, { keep = false, holders } = {}) {
  const old = keep ? [...host.childNodes] : [], holds = node => node.matches?.(holders) ?? false;
  const shell = node => node.cloneNode(false).outerHTML;
  function record(node) {
    markups.set(node, markupOf(node));
    if (holds(node)) node.childNodes.forEach(record);
  }
  const drawn = parts.filter(part => part !== "").map(node => {
    const markup = markupOf(node);
    const equal = old.findIndex(one => markups.get(one) === markup);
    if (equal >= 0) return old.splice(equal, 1)[0];
    const holder = holds(node) ? old.findIndex(one => holds(one) && shell(one) === shell(node)) : -1;
    if (holder < 0) { record(node); return node; }
    const [stays] = old.splice(holder, 1);
    replaceParts(stays, [...node.childNodes], { keep, holders });
    markups.set(stays, markup);
    return stays;
  });
  const stay = new Set(drawn);
  for (const node of [...host.childNodes]) if (!stay.has(node)) host.removeChild(node);
  drawn.forEach((node, i) => { if (host.childNodes[i] !== node) host.insertBefore(node, host.childNodes[i] ?? null); });
}

export function field(label, control, help, after) {
  const line = after ? element("span", { class: "with-unit" }, control, after) : control;
  return element("label", { class: "field" }, element("span", {}, label), line, help ? element("small", {}, help) : "");
}

export function input(options = {}) {
  return element("input", { type: "text", autocomplete: "off", spellcheck: "false", ...options });
}

/** Options are [value, label], or [name of a group, its options]. */
export function select(options, chosen) {
  const item = ([value, label]) => element("option", { value, selected: value === chosen ? "" : null }, label);
  const made = one => Array.isArray(one[1]) ? element("optgroup", { label: one[0] }, ...one[1].map(item)) : item(one);
  return element("select", {}, ...options.map(made));
}

/** A row of choices of which one holds: [{ id, label }]. */
export function segmented(label, choices, chosen, choose) {
  return element("div", { class: "segmented", role: "group", "aria-label": label }, ...choices.map(one =>
    button(one.label, () => choose(one.id), { "aria-pressed": String(one.id === chosen) })));
}

/**
 * A form whose problems appear above the buttons. The action returns a message when it cannot go on, and until then
 * the form cannot be sent again. With `ready` it can be sent only while that is true. The form asks at every change of its
 * fields, and `update()` of the node asks again after anything else.
 */
export function form(className, children, submit, buttons, action, ready = () => true) {
  const problem = element("p", { class: "problem", role: "alert", hidden: "" }), send = element("button", { type: "submit", class: "primary" }, submit);
  const node = element("form", { class: className, novalidate: "" }, ...children, problem,
    element("div", { class: "buttons" }, send, ...buttons));
  let sending = false;
  node.update = () => { send.disabled = sending || !ready(); };
  node.addEventListener("input", () => { problem.hidden = true; node.update(); });
  node.addEventListener("change", node.update);
  node.update();
  node.addEventListener("submit", async event => {
    event.preventDefault();
    if (sending || !ready()) return;
    sending = true;
    node.update();
    let said;
    try { said = await action(); } finally { sending = false; node.update(); }
    problem.textContent = said ?? "";
    problem.hidden = !said;
  });
  return node;
}

export function dialog(title, body, { onClose } = {}) {
  const node = element("dialog", { class: "sheet", "aria-label": title }, element("h2", {}, title), body);
  document.body.append(node);
  node.addEventListener("close", () => { node.remove(); onClose?.(); });
  node.showModal();
  return node;
}

let panel = null;
/** A form beside the page, which stays in sight and in use. Another one takes its place, and Escape closes it. */
export function sidePanel(title, body, { onClose, close = "Close" } = {}) {
  panel?.close();
  const over = new AbortController();
  // The button comes last, so that it does not take the first focus.
  const node = panel = element("dialog", { class: "sheet side", "aria-label": title }, element("h2", {}, title), body,
    button("×", () => node.close(), { class: "close", title: close, "aria-label": close }));
  document.body.append(node);
  node.addEventListener("close", () => { over.abort(); if (panel === node) panel = null; node.remove(); onClose?.(); });
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape" || event.defaultPrevented || document.querySelector(".menu, dialog:modal")) return;
    event.preventDefault();
    node.close();
  }, { signal: over.signal });
  // An explained name can stand before the first field, and with the focus its tooltip would open.
  [...node.querySelectorAll("input")].find(one => !one.disabled)?.setAttribute("autofocus", "");
  node.show();
  return node;
}

/** The lines to add or replace before a form changes a model. `rows` names the changes that the person did not ask for. */
export function changePreview(label, lines, rows = []) {
  const content = ({ text, ranges = [] }) => {
    const parts = [];
    let at = 0;
    for (const [start, end] of ranges) {
      parts.push(text.slice(at, start), element("mark", {}, text.slice(start, end)));
      at = end;
    }
    return [...parts, text.slice(at)];
  };
  return lines.length ? [element("h3", {}, label), ...rows,
    element("pre", { class: "yaml-changes", tabindex: 0, "aria-label": label }, ...lines.map(one =>
      element("div", { class: one.added ? "new" : "old" }, element("span", { class: "line" }, `${one.added ? "+" : "−"} ${one.number}`), ...content(one))))
  ] : [];
}

let closeMenu = null;
/**
 * Opens a menu below a control, in place of an open one. Arrows walk through its buttons and choose among its radio
 * buttons. Escape or a click elsewhere closes it, and the focus goes back to the control. Tab past its last field, or
 * from any button, closes it too and goes on from the control.
 */
export function openMenu(anchor, label, items, { onClose } = {}) {
  const menu = element("div", { class: "menu", role: "menu", "aria-label": label }, ...items);
  const choices = () => [...menu.querySelectorAll("button:not(:disabled)")];
  const away = event => { if (!menu.contains(event.target) && !anchor.contains(event.target)) close(); };
  /** Whether Tab leaves the menu. A group of radio buttons is one stop. */
  const leaves = back => {
    const stops = [...menu.querySelectorAll("input")].filter(node => node.type !== "radio" || node.checked);
    return !stops.length || document.activeElement === stops.at(back ? 0 : -1);
  };
  const keys = event => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (event.key === "Escape") { event.preventDefault(); close(); }
    if (event.key === "Tab" && leaves(event.shiftKey)) close();
    if (!step || document.activeElement?.type === "radio") return;
    event.preventDefault();
    const all = choices(), at = all.indexOf(document.activeElement);
    all[(at + step + all.length) % all.length]?.focus();
  };
  function close() {
    if (closeMenu === close) closeMenu = null;
    const inside = menu.contains(document.activeElement);
    menu.remove();
    if (inside) focusOn(anchor);
    onClose?.();
    document.removeEventListener("pointerdown", away);
    document.removeEventListener("keydown", keys, true);
  }
  closeMenu?.();
  closeMenu = close;
  document.body.append(menu);
  positionMenu(anchor, menu);
  document.addEventListener("pointerdown", away);
  document.addEventListener("keydown", keys, true);
  choices()[0]?.focus();
  return close;
}

export function positionMenu(anchor, menu) {
  const at = anchor.getBoundingClientRect();
  // From the line at the bottom a menu opens upwards.
  const above = at.top - 4 - menu.offsetHeight, below = at.bottom + 4;
  menu.style.top = `${below + menu.offsetHeight > innerHeight && above >= 0 ? above : below}px`;
  menu.style.left = `${Math.max(8, Math.min(at.left, innerWidth - menu.offsetWidth - 8))}px`;
}

/** A menu of [label, what it does, what gives the button its tooltip if it needs one]. Returns what closes it. */
export function choose(anchor, label, choices) {
  const close = openMenu(anchor, label, choices.map(([name, run, explain]) => {
    const node = button(name, () => { close(); run(); }, { role: "menuitem" });
    explain?.(node);
    return node;
  }));
  return close;
}
