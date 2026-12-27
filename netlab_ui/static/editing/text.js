// What the controls that change a model say.

const words = {
  nodes: ["node", "nodes"], links: ["link", "links"], cables: ["cable", "cables"], places: ["place", "places"],
  domains: ["domain", "domains"], meshes: ["mesh", "meshes"], demands: ["demand", "demands"], failures: ["failure", "failures"],
  questions: ["question", "questions"], maintenance: ["maintenance plan", "maintenance plans"],
  campaigns: ["campaign", "campaigns"], health: ["health policy", "health policies"], rules: ["rule", "rules"],
};

/**
 * The button that deletes the selected things, with everything else that goes: "Delete node, 3 links, 1 demand".
 * `kind` is what is selected, and `count` how many of them.
 */
export function deleteLabel(kind, found, count = 1, carried = 0) {
  const parts = Object.entries(words).flatMap(([name, [one, many]]) => {
    if (kind === "cables" && name === "cables") {
      const routes = found.cables.length - count;
      return routes > 0 ? [`${routes.toLocaleString("en-US")} ${routes === 1 ? "route" : "routes"}`] : [];
    }
    const n = (Array.isArray(found[name]) ? found[name].length : found[name] ?? 0) - (name === kind ? count : 0);
    return n > 0 ? [`${n.toLocaleString("en-US")} ${n === 1 ? one : many}`] : [];
  });
  const own = count === 1 ? words[kind][0] : `${count.toLocaleString("en-US")} ${words[kind][1]}`;
  const kept = carried ? `keep ${carried.toLocaleString("en-US")} ${carried === 1 ? "link" : "links"}` : null;
  return ["Delete", [own, kept, ...parts].filter(Boolean).join(", ")].join(" ");
}

/** The button that changes a record, with everything that the record describes: "Change 512 links". */
export function changeLabel(found) {
  const parts = Object.entries(found).filter(([, all]) => all.length)
    .map(([kind, all]) => `${all.length.toLocaleString("en-US")} ${words[kind][all.length === 1 ? 0 : 1]}`);
  return `Change ${parts.join(", ")}`;
}
