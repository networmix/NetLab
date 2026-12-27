// Light and dark. The style sheet has both, and without a choice the page follows the system.
const key = "netlab-ui-theme";
export const themes = ["system", "light", "dark"];

/** The chosen theme. */
export function theme() {
  try {
    const kept = localStorage.getItem(key);
    return themes.includes(kept) ? kept : "system";
  } catch { return "system"; }
}

function apply(name) {
  if (name === "system") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = name;
}

export function setTheme(name) {
  try { localStorage.setItem(key, name); } catch { /* The choice then lasts until the page is closed. */ }
  apply(name);
}

/** Applies the kept choice, also when another tab changes it. */
export function keepTheme() {
  apply(theme());
  window.addEventListener("storage", event => { if (event.key === key) apply(theme()); });
}
