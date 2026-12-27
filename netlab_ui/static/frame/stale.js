// After a choice, the numbers of the choice before leave the screen until the new ones are there. A page says which of
// its numbers depend on what: pairs of a selector and the names in the address. What it draws anew has no mark, so only
// nodes that stay need `settle` when the page is done.

/** Marks the numbers that another choice made. They keep their place, so that nothing moves. */
export function leaveNumbers(node, numbers, before, now) {
  for (const [selector, names] of numbers) {
    if (names.every(name => (before[name] ?? null) === (now[name] ?? null))) continue;
    for (const one of node.querySelectorAll(selector)) one.dataset.old = "";
  }
}

/** The page shows the choice of its address. */
export function settle(node) {
  for (const one of node.querySelectorAll("[data-old]")) delete one.dataset.old;
}
