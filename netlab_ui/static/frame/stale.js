// After a choice, the numbers of the choice before leave the screen until the new ones are there. A page says which of
// its numbers depend on what: pairs of a selector and the names in the address. What it draws anew has no mark, so only
// nodes that stay need `settle` when the page is done.

/** Marks a part of the page. A control with the focus stays, because it can be the one that made the choice. */
function leave(node, focus) {
  if (node === focus) return;
  if (focus && node.contains(focus)) for (const one of node.children) leave(one, focus);
  else node.dataset.old = "";
}

/** Marks what another choice made. It keeps its place, so that nothing moves. */
export function leaveNow(node, selector) {
  for (const one of node.querySelectorAll(selector)) leave(one, document.activeElement);
}

/** Marks what depends on a name that has another value now. */
export function leaveNumbers(node, numbers, before, now) {
  for (const [selector, names] of numbers) {
    if (names.every(name => (before[name] ?? null) === (now[name] ?? null))) continue;
    leaveNow(node, selector);
  }
}

/** The page shows the choice of its address. */
export function settle(node) {
  for (const one of node.querySelectorAll("[data-old]")) delete one.dataset.old;
}
