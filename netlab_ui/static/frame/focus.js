// Where the focus goes for a person who works with the keyboard. A part of the page that is drawn again, closed or
// switched off takes its control with it, and the browser then leaves the focus nowhere. `watchFocus` sees that for the
// whole page and gives the focus to the nearest thing of the same place, or to the heading of the page. The mouse moves
// no focus.
const controls = "a[href], button, input, select, textarea, summary, [tabindex='0']";
const places = "header, footer, nav, aside, dialog, section:not(.page), form, table, ul, [role=group], .menu, .popup, .finder, .canvas";
/** What lies over the page or beside it, and leads back to what opened it. */
const layers = "dialog, .menu, .popup, .help, .side";

const moves = new Set(["Tab", "Enter", " ", "Escape", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]);

let byKeys = false;  // Whether a person works with the keyboard: a key of `moves` was pressed on what has the focus, or gave it.
let mark = null, page = () => null, ready = () => true, keeping = false;
let tabbed = false;  // Tab was pressed and nothing has got the focus since: the person has left the page at its end.
const left = new WeakMap();  // The mark of each page when a person went on to another one.
let titles = 0;  // How many headings have an id by which their card is named.
const origins = new WeakMap();  // What each card beside the page was opened from with the keyboard.

const seen = node => node.isConnected && node.checkVisibility() && !node.closest("[inert]");
const usable = node => seen(node) && !node.disabled;
const said = node => node.dataset.key ?? node.dataset.action ?? node.dataset.address ?? node.getAttribute("aria-label") ?? node.textContent;
const twinOf = (node, host) => node.isConnected ? node : [...host.querySelectorAll(node.tagName)].find(one => one.className === node.className && one.getAttribute("aria-label") === node.getAttribute("aria-label"));

function remember(node) {
  const above = [];
  for (let place = node.parentElement?.closest(places); place; place = place.parentElement?.closest(places)) above.push(place);
  const layer = node.closest(layers), from = !layer ? null : layer.matches(".side") ? origins.get(layer) ?? null : mark?.layer === layer ? mark.from : mark;
  return { node, tag: node.tagName, said: said(node), href: node.getAttribute("href"), above, layer, from, page: page(), keys: byKeys };
}

/** Lets a node that is no control have the focus until it leaves. */
function stand(node) {
  if (node.hasAttribute("tabindex")) return node;
  node.tabIndex = -1;
  node.addEventListener("blur", () => node.removeAttribute("tabindex"), { once: true });
  return node;
}

/** The same control in what is drawn now, or null. */
function same({ node, tag, said: name, href, above }, host) {
  if (usable(node)) return node;
  for (const place of [...above, host]) {
    if (!place || !seen(place)) continue;
    const found = [...place.querySelectorAll(controls)].filter(one => one.tagName === tag && seen(one) && said(one) === name);
    const one = found.find(each => each.getAttribute("href") === href) ?? found[0];
    // Another press of the same key must do nothing else, so the focus goes to what is around the control.
    if (one) return one.disabled ? stand(one.parentElement) : one;
  }
  return null;
}

function nearest(old) {
  const now = page();
  const layer = old.layer && twinOf(old.layer, now);
  if (old.from && !(layer && seen(layer))) return nearest(old.from);
  const found = same(old, old.page === now ? now : null);
  if (found || old.page !== now) return found;
  for (const place of old.above) {
    const twin = twinOf(place, now);
    const next = twin && seen(twin) && (twin.matches(layers) ? stand(twin) : [...twin.querySelectorAll(controls)].find(usable));
    if (next) return next;
  }
  return old.from ? nearest(old.from) : null;
}

const heading = () => { const now = page(); return now && stand([...now.querySelectorAll("h1, h2")].find(seen) ?? now); };

function settle() {
  const active = document.activeElement;
  if (!byKeys || !mark || active && active !== document.body && usable(active)) return;
  if (tabbed && usable(mark.node) || document.querySelector("dialog[open]")) return;
  const now = page();
  if (!now || !ready()) return;
  let target;
  if (mark.page !== now) {
    const { href, node, page: before } = mark, onward = href === location.hash && !node.matches(".up"), back = onward ? null : left.get(now);
    if (before) left.set(before, mark);
    target = nearest(mark) ?? (back?.href && [...now.querySelectorAll("a[href]")].find(one => one.getAttribute("href") === back.href && usable(one)));
  } else if (!mark.heading) target = nearest(mark);
  const kept = target?.tabIndex === -1 ? { ...mark, page: now } : null;
  if (!target) { target = heading(); mark = { heading: true, node: target, href: null, page: now, above: [], from: null }; } else if (kept) mark = kept;
  keeping = target.tabIndex === -1;
  target.focus();
  keeping = false;
}

/** Keeps the focus in the page. `shown` gives the page on the screen, and `whole` whether it has been read. */
export function watchFocus(root, { shown, whole }) {
  [page, ready] = [shown, whole];
  document.addEventListener("keydown", event => {
    const on = document.activeElement;
    if (tabbed) mark = null;
    tabbed = event.key === "Tab";
    if (!moves.has(event.key) || !on || on === document.body) return;
    byKeys = true;
    mark ??= remember(on);
  }, true);
  // A press of the mouse ends what the keyboard did: a control that loses the focus to it does not get it back.
  document.addEventListener("pointerdown", () => {
    byKeys = tabbed = false;
    mark = null;
  }, true);
  document.addEventListener("focusin", event => {
    if (tabbed) byKeys = true;
    tabbed = false;
    if (!keeping) mark = remember(event.target);
  });
  new MutationObserver(settle).observe(root, { childList: true, subtree: true, attributes: true, attributeFilter: ["disabled", "hidden", "inert", "open"] });
  return settle;
}

/** Names a card by the heading that a person sees, which can be a field with the name of the thing. */
function entitle(card) {
  const title = [...card.querySelectorAll("h1, h2, h3, input.title")].find(seen), field = title?.value;
  card.setAttribute("role", "group");
  if (field) card.setAttribute("aria-label", field); else card.removeAttribute("aria-label");
  if (title && !field) card.setAttribute("aria-labelledby", title.id ||= `card-title-${++titles}`); else card.removeAttribute("aria-labelledby");
}

/** Moves the focus into a card that a person has opened with the keyboard, when `opened` resolves. */
export async function enterCard(card, opened) {
  const side = card.closest(".side"), keys = byKeys;
  if (!keys) origins.delete(side); else if (mark && mark.layer !== side) origins.set(side, mark);
  await opened;
  if (!seen(card)) return;
  entitle(card);
  if (keys && !card.contains(document.activeElement)) stand(card).focus();
}

/** Gives the focus back to what a closed card was opened from, if it was opened with the keyboard. */
export function leaveCard(card) {
  if (!byKeys || mark?.layer !== card || !mark.from) return false;
  const target = nearest(mark.from);
  target?.focus();
  return Boolean(target);
}

/**
 * Whether a key pressed on a node is for that node, or for the switched off control that it stands for. A link or a
 * button that was pressed with the mouse keeps the focus, but a person is not working with it.
 */
export function acts(node) {
  if (node === document.body || mark?.node === node && !mark.keys && node.matches("a, button")) return false;
  const stands = node === document.activeElement && node.tabIndex === -1 && mark && !mark.heading && mark.node !== node;
  return stands || Boolean(node.closest("a[href], button, input, select, textarea, summary, .cm-editor")) || node.matches("[role]:not([role=group])");
}
