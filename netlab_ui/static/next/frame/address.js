// The address of what is on the screen: "#/case?record=a.run.json&case=12". The part after "#" never reaches the
// server. A session key in the same place has no slash, so neither is taken for the other.

/** The address of a page. The state is texts by name, and a name without a value is left out. */
export function writeAddress(page, state = {}) {
  const said = Object.entries(state).filter(([, value]) => value != null && value !== "").map(([key, value]) => [key, String(value)]);
  const query = new URLSearchParams(said).toString().replaceAll("%2F", "/");
  return `#/${page}${query && `?${query}`}`;
}

/** The page and the state of an address, or null when it is not one. */
export function readAddress(fragment) {
  const match = /^#\/([a-z]+)(?:\?(.*))?$/s.exec(fragment);
  return match && { page: match[1], state: Object.fromEntries(new URLSearchParams(match[2] ?? "")) };
}
