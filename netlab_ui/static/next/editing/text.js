// What the controls that change a model say.

const words = {
  nodes: ["node", "nodes"], links: ["link", "links"], cables: ["cable", "cables"], places: ["place", "places"],
  domains: ["domain", "domains"], demands: ["demand", "demands"], failures: ["failure", "failures"],
  questions: ["question", "questions"], maintenance: ["maintenance plan", "maintenance plans"],
  campaigns: ["campaign", "campaigns"], health: ["health policy", "health policies"], rules: ["rule", "rules"],
};

/**
 * The button that deletes the selected things, with everything else that goes: "Delete node, 3 links, 1 demand".
 * `kind` is what is selected, and `count` how many of them.
 */
export function deleteLabel(kind, found, count = 1) {
  const parts = Object.entries(words).flatMap(([name, [one, many]]) => {
    const n = (Array.isArray(found[name]) ? found[name].length : found[name] ?? 0) - (name === kind ? count : 0);
    return n > 0 ? [`${n.toLocaleString("en-US")} ${n === 1 ? one : many}`] : [];
  });
  const own = count === 1 ? words[kind][0] : `${count.toLocaleString("en-US")} ${words[kind][1]}`;
  return ["Delete", [own, ...parts].join(", ")].join(" ");
}
