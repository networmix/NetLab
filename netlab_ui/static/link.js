// A link to a screen: "#/<screen>?<state>", with the state as URL-encoded JSON. The fragment never reaches
// the server, and a session key in the same place has no slash, so neither is taken for the other.

export function writeLink(screen, state = {}) {
  const text = JSON.stringify(state);
  return `#/${screen}${text === "{}" ? "" : `?${encodeURIComponent(text)}`}`;
}

export function readLink(fragment) {
  const match = /^#\/([a-z]+)(?:\?(.*))?$/s.exec(fragment);
  if (!match) return null;
  try {
    const state = match[2] ? JSON.parse(decodeURIComponent(match[2])) : {};
    return state && typeof state === "object" && !Array.isArray(state) ? { screen: match[1], state } : null;
  } catch {
    return null;
  }
}
