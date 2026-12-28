// The explanations that a page attaches. frame/tips.js keeps them away from the drawing until one is opened.
const kept = new WeakMap(), { set } = WeakMap.prototype;
WeakMap.prototype.set = function (node, value) {
  if (value && typeof value === "object" && "said" in value && "lines" in value) set.call(kept, node, value);
  return set.call(this, node, value);
};
const under = node => [node, ...(node?.children ?? []).flatMap(under)];
const written = ({ said, lines }) => [said, ...lines.map(([name, value]) => `${name}: ${value}`)].filter(Boolean).join("\n");

/** Pairs of a shown text and the explanation that it opens, in the order of the page. */
export const tipsIn = (...nodes) => nodes.flatMap(under).filter(node => node && typeof node === "object" && kept.has(node)).map(node => [node.textContent, written(kept.get(node))]);
