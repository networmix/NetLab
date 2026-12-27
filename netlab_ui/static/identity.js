/** A reversible key for ordered identity fields, including names with punctuation. */
export const tupleKey = parts => JSON.stringify(parts);

export function readTupleKey(key) {
  try {
    const parts = JSON.parse(key);
    return Array.isArray(parts) ? parts : null;
  } catch {
    return null;
  }
}
