// A link within the same record keeps the revision of the answer it came from.
export function recordAddress(state, from) {
  if (state.record && state.record === from.record && !Object.hasOwn(state, "revision")) {
    return { ...state, revision: from.revision };
  }
  return state;
}

/** Give a visit the checked record named by its address. */
export async function readRecord(files, state, visit, again) {
  const expected = state.revision;
  const record = await visit(files.openRecord(state.record, visit, { expected, again }));
  if (record && expected && expected !== record.revision) {
    throw Object.assign(new Error(), { code: "record_changed" });
  }
  visit.record = record;
  return record;
}

/** Goes to the current record. A case number only has meaning in the record it came from. */
export function currentRecord(page, state, comparison = false) {
  if (comparison) return { page, state: { ...state, versus_revision: null } };
  return { page: page === "case" ? "results" : page, state: { record: state.record, revision: null } };
}
