// The records that a file writes in a section, with those inside its groups. A family, as `pod: {count: 2}` with
// `'pod[$p]'`, has several, and NetLab gives its members the names pod[1] and pod[2].

/** The names along an address. A step can have "/" only between its brackets. */
export const steps = address => address.replace(/^\//, "").match(/(?:[^/[]|\[[^\]]*\])+/g) ?? [];
/** The address of all members of the families that an address goes through. */
export const familyOf = address => address.replace(/\[[^\]]*\]/g, "");
/** The path of the record that says something about one element alone. */
export const recordAt = (section, address) => steps(address).flatMap(name => [section, name]);

/** Each record as { path, value, name }. `name` is null for a group, and for a record that stands for members of a family. */
export function recordsOf(draft, section) {
  const inside = (records, home, above) => Object.entries(records ?? {}).flatMap(([key, value]) => {
    const path = [...home, section, key], one = above !== null && !key.includes("[") && value?.count == null && value?.expand == null;
    const address = one ? [...above, key] : null, held = value?.[section];
    const own = { path, value, name: held ? null : address?.join("/") ?? null };
    return [own, ...held ? inside(held, path, address) : []];
  });
  return inside(draft.section(section), [], []);
}
