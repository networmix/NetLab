import { button, element, openMenu, positionMenu } from "./controls.js";
import { text } from "./text.js";

/** Gives each item its full width or puts it in the menu beside the saved status. */
export function createStatusMore(footer, phone) {
  let hidden = [], closeMenu = null, menu = null, entries = [];
  const label = text.moreModelStatus;
  const more = button("⋯", () => {
    close();
    entries = menuEntries();
    more.setAttribute("aria-expanded", "true");
    closeMenu = openMenu(more, label, entries.map(entry => entry.node), { onClose: () => {
      closeMenu = menu = null;
      entries = [];
      more.setAttribute("aria-expanded", "false");
    } });
    menu = entries[0].node.parentElement;
  }, { class: "model-status-more", "data-action": "model-status-more", "aria-label": label, title: label, "aria-haspopup": "menu", "aria-expanded": "false", hidden: "" });

  function close() { closeMenu?.(); }

  function menuEntries() {
    const available = [...entries];
    return hidden.map(item => {
      const name = item.getAttribute("aria-label") ?? item.textContent;
      const key = item.dataset.status ?? item.dataset.action ?? name;
      const at = available.findIndex(one => one.key === key && one.item.tagName === item.tagName);
      const entry = at < 0 ? { key } : available.splice(at, 1)[0];
      entry.item = item;
      if (!entry.node) {
        entry.node = item.tagName === "BUTTON"
          ? button(name, () => { close(); entry.item.click(); }, { role: "menuitem" })
          : element("button", { type: "button", role: "menuitem", "aria-disabled": "true" }, name);
      }
      if (entry.node.textContent !== name) entry.node.textContent = name;
      entry.node.title = item.title;
      return entry;
    });
  }

  function updateMenu() {
    const focused = menu.contains(document.activeElement) ? document.activeElement : null;
    const previous = entries;
    entries = menuEntries();
    for (const entry of previous) if (!entries.includes(entry)) entry.node.remove();
    entries.forEach(({ node }, index) => {
      const here = menu.children[index];
      if (here !== node) menu.insertBefore(node, here ?? null);
    });
    if (focused && document.activeElement !== focused) {
      (focused.isConnected ? focused : menu.firstElementChild)?.focus({ preventScroll: true });
    }
    positionMenu(more, menu);
  }

  function fit() {
    for (const item of hidden) item.hidden = false;
    hidden = [];
    const state = footer.querySelector(".model-status-state");
    if (!phone.matches || !state) { close(); more.remove(); return; }
    if (more.parentElement !== state) state.append(more);
    more.hidden = true;

    const fitItems = (items, clips) => {
      if (!clips()) return;
      for (const item of items) item.hidden = true;
      for (const item of items) {
        item.hidden = false;
        if (clips()) { item.hidden = true; hidden.push(item); }
      }
    };

    const summary = footer.querySelector(".model-edit-summary");
    if (summary) {
      const totals = [...summary.children];
      fitItems(totals, () => summary.scrollWidth > summary.clientWidth || totals.some(item => !item.hidden &&
        [item, ...item.querySelectorAll(".edit-total-pair > span")].some(node => node.scrollWidth > node.clientWidth)));
    }
    const words = [...state.children].filter(item => item !== more)
      .sort((a, b) => getComputedStyle(a).order - getComputedStyle(b).order);
    more.hidden = !hidden.length && state.scrollWidth <= state.clientWidth;
    fitItems(words, () => state.scrollWidth > state.clientWidth);
    more.hidden = !hidden.length;
    if (more.hidden) close();
    else if (menu) updateMenu();
  }

  return fit;
}
