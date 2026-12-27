// What an edit did besides what it was asked for: to the model, as NetLab-Model compares the two, and to the text.
import assert from "node:assert/strict";
import { Draft } from "../../../netlab_ui/static/next/editing/draft.js";
import { compare } from "./netlab.mjs";

const words = text => new Set(text.match(/[\p{L}\p{N}_.$-]+/gu) ?? []);

/** The places where a change writes again what the file already says, or loses a comment. */
export function rewritten(draft, before, { removes = false } = {}) {
  const found = [];
  draft.changes?.iterChanges((from, to, start, end, added) => {
    const old = before.slice(from, to), kept = words(added.toString());
    const name = /^(['"]?)[^\s'"{},:]+\1$/.test(old.trim());  // One name, of which a step can change.
    if (!name && [...words(old)].some(word => kept.has(word)) || !removes && old.includes("#")) found.push([old, added.toString()]);
  });
  return found;
}

const norm = value => value && typeof value === "object"
  ? Array.isArray(value) ? value.map(norm).sort() : Object.fromEntries(Object.entries(value).map(([key, one]) => [key, norm(one)])) : value;
// A value without the names of the meant objects. A selection that is left empty is the same as none.
const without = (value, meant) => {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    return Object.fromEntries(Object.entries(value).filter(([key]) => !meant(null, key)).map(([key, one]) => [key, without(one, meant)]));
  }
  if (!Array.isArray(value)) return typeof value === "string" && meant(null, value) ? null : value;
  const left = value.filter(one => !(typeof one === "string" && meant(null, one))).map(one => without(one, meant));
  return left.length ? left : null;
};

/**
 * The changes of a model besides those of the objects that `meant(kind, address, field)` accepts. A selection of the
 * file can gain and lose such objects. `back` gives a new name its old one, for an edit that changes names.
 */
export function strays(found, meant, back = null) {
  if (!back) {
    return found.filter(({ kind, address, field, before, after }) => !meant(kind, address, field)
      && JSON.stringify(norm(without(before, meant))) !== JSON.stringify(norm(without(after, meant))));
  }
  // The rows of a link are sorted by the names of its ends, so a new name can turn it round.
  const plain = value => typeof value === "string" ? back(value).replace(/\(([^()]+), ([^()]+)\)/g, (_, a, b) => `(${[a, b].sort()})`)
    : Array.isArray(value) ? value.map(plain).sort() : value && typeof value === "object"
      ? Object.fromEntries(Object.entries(value).map(([key, one]) => [plain(key), plain(one)]).sort()) : value;
  const sides = new Map();
  for (const { kind, address, status, field, before, after } of found) {
    const key = JSON.stringify([kind, plain(address), (field ?? "").replace(/^end_[ab]/, "end").replace(/\.(a|b|from_a|from_b)$/, "")]);
    const [old, now] = sides.get(key) ?? sides.set(key, [[], []]).get(key);
    const said = /^attrs(\.|$)/.test(field ?? "") ? value => value : plain;  // What a person says of a record names nothing.
    if (status !== "added") old.push(status === "changed" ? said(before) : "row");
    if (status !== "removed") now.push(status === "changed" ? said(after) : "row");
  }
  const text = all => JSON.stringify(all.map(one => JSON.stringify(one)).sort());
  return [...sides].filter(([, [old, now]]) => text(old) !== text(now));
}

/**
 * Makes an edit of a text and asserts that it changes only what it is meant to. The edit gets a draft and returns
 * `meant`, or { meant, back, removes, refused }. Returns the text after it.
 */
export async function only(text, edit, label) {
  const draft = new Draft(text), said = edit(draft) ?? {}, { meant = said, back, removes, refused } = said;
  const wide = new Draft(text.replaceAll("\n", "\r\n"));
  edit(wide);
  assert.equal(wide.file, draft.file.replaceAll("\n", "\r\n"), `${label}: line breaks`);
  assert.deepEqual(rewritten(draft, text, { removes }), [], `${label}: text`);
  const found = await compare(text, draft.text);
  if (refused && found.refused) { assert.match(found.refused.join("\n"), refused, label); return draft.text; }
  assert.equal(found.refused, undefined, `${label}: ${found.refused}\n${draft.text.slice(0, 3000)}`);
  assert.deepEqual(strays(found, typeof meant === "function" ? meant : () => false, back), [], label);
  return draft.text;
}
