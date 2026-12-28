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
let led = null;  // The mark of the link that a person followed to a deeper level of the same page. The way back leads to it.
let titles = 0;  // How many cards are named by a heading.
const origins = new WeakMap();  // What each card beside the page was opened from with the keyboard.

const seen = node => node.isConnected && node.checkVisibility() && !node.closest("[inert]");
const usable = node => seen(node) && !node.disabled;
const said = node => node.dataset.key ?? node.dataset.focus ?? node.dataset.action ?? node.dataset.address ?? node.getAttribute("aria-label") ?? node.textContent;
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

const cardTitle = "h1, h2, h3, input.title";
function cardTarget(card) {
  if (!card.matches(".model-card")) return stand(card);
  const target = [...card.querySelectorAll(cardTitle)].find(usable) ?? [...card.querySelectorAll(controls)].find(usable) ?? card;
  return target.tabIndex >= 0 ? target : stand(target);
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
    const next = twin && seen(twin) && (twin.matches(layers) ? cardTarget(twin) : [...twin.querySelectorAll(controls)].find(usable));
    if (next) return next;
  }
  return old.from ? nearest(old.from) : null;
}

/** The link that led to the level below, once its own level is shown again. */
const wayBack = () => led && led.page === page() ? same(led, led.page) : null;

const heading = () => { const now = page(); return now && stand([...now.querySelectorAll("h1, h2")].find(seen) ?? now); };

function settle() {
  const active = document.activeElement;
  if (!byKeys || !mark || active && active !== document.body && usable(active)) return;
  if (tabbed && usable(mark.node) || document.querySelector("dialog[open]")) return;
  const now = page();
  if (!now) return;
  const back = wayBack();
  if (back) { led = null; back.focus(); return; }
  if (!ready()) {
    // A control that is there already does not wait for the rest of the page.
    const found = mark.page === now && !mark.heading ? same(mark, now) : null;
    if (found?.tabIndex === 0) found.focus();
    return;
  }
  let target;
  if (mark.page !== now) {
    const { href, node, page: before } = mark, onward = href === location.hash && !node.matches(".up"), back = onward ? null : left.get(now);
    if (before) left.set(before, mark);
    target = nearest(mark) ?? (back?.href && [...now.querySelectorAll("a[href]")].find(one => one.getAttribute("href") === back.href && usable(one)));
  } else if (!mark.heading) {
    if (mark.href === location.hash && !mark.node.matches(".up") && !same(mark, now)) led = mark;
    target = nearest(mark);
  }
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
    mark = led = null;
  }, true);
  document.addEventListener("focusin", event => {
    if (tabbed) byKeys = true;
    tabbed = false;
    if (keeping) return;
    mark = remember(event.target);
    if (wayBack()) led = null;
  });
  new MutationObserver(settle).observe(root, { childList: true, subtree: true, attributes: true, attributeFilter: ["disabled", "hidden", "inert", "open"] });
  return settle;
}

/** Names a card, each time that it is drawn, by its heading or by the field that has the name of the thing. */
export function nameCard(card) {
  const title = card.querySelector(cardTitle), field = title?.value;
  card.setAttribute("role", "group");
  if (field) card.setAttribute("aria-label", field); else card.removeAttribute("aria-label");
  if (!title || field) { card.removeAttribute("aria-labelledby"); return; }
  title.id ||= card.dataset.title ??= `card-title-${++titles}`;
  card.setAttribute("aria-labelledby", title.id);
}

/** Moves the focus into a card that a person has opened with the keyboard, when `opened` resolves. */
export async function enterCard(card, opened) {
  const side = card.closest(".side"), keys = byKeys;
  if (!keys) origins.delete(side); else if (mark && mark.layer !== side) origins.set(side, mark);
  await opened;
  if (seen(card) && keys && !card.contains(document.activeElement)) cardTarget(card).focus();
}

/** Gives the focus back to what a closed card was opened from, if it was opened with the keyboard. */
export function leaveCard(card) {
  if (!byKeys || mark?.layer !== card || !mark.from) return false;
  const target = nearest(mark.from);
  target?.focus();
  return Boolean(target);
}

/** Before Escape goes one level up from a node: what then gives the focus to the place that led there. */
export function leaveLevel(node) {
  const card = node.closest?.(".side"), link = led;
  return () => {
    if (card && leaveCard(card) || !byKeys || link?.page !== page()) return;
    same(link, link.page)?.focus();
  };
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
