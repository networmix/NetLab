// The field that finds a node, a place, a link, a cable or a demand of a case. The network is known to the page. The
// demands are asked for, because a page only has those that lose traffic.
import { button, element, input } from "../../frame/controls.js";
import { isCable, linkName, nodesAt, wireAddress } from "./objects.js";
import { demandAddress } from "./demand.js";
import { addresses, tipOf } from "./names.js";
import { flowName } from "./panels.js";
import { text } from "./text.js";

const few = 4, words = typed => typed.toLowerCase().split(/\s+/).filter(Boolean);

/** The objects of a network with all the words in their names, as [label, kind, change of the address, tooltip]. */
export function objectsWith(typed, network, names = addresses) {
  const asked = words(typed), start = asked.join(" ");
  if (!asked.length) return [];
  const hits = (list, names, make) => list.map(one => [one, names(one).filter(Boolean)]).filter(([, found]) => { const all = found.join(" ").toLowerCase(); return asked.every(word => all.includes(word)); })
    // A name that begins with what was typed comes first.
    .sort(([, a], [, b]) => b.some(name => name.toLowerCase().startsWith(start)) - a.some(name => name.toLowerCase().startsWith(start))).slice(0, few).map(([one]) => make(one));
  const stones = network.physical, places = stones.filter(one => !isCable(one) && nodesAt(network, one.address).length);
  return [
    ...hits(network.nodes.filter(one => one.is_leaf), one => [one.site, ...names.words(one.address)], one => [names.node(one.address), text.finder.node, { tab: "nodes", node: one.address }, tipOf(one.address, names.node(one.address))]),
    ...hits(places, one => names.placeWords(one.address), one => [names.place(one.address), text.finder.place, { tab: "nodes", place: one.address }, tipOf(one.address, names.place(one.address))]),
    ...hits(network.wires, one => [one.identity[0], ...one.identity.slice(1).flatMap(names.words)], one => [linkName(one.identity, names), one.label ?? one.identity[0], { tab: "links", ...wireAddress(one.identity) }, tipOf(linkName(one.identity), linkName(one.identity, names))]),
    ...hits(stones.filter(isCable), one => [one.address, ...one.ends ?? []], one => [one.address, text.finder.cable, { tab: "links", cable: one.address }]),
  ];
}

/** `demands(words)` finds the demands of the case, and `choose(change)` moves to what is chosen. */
export function createFinder({ network, names, demands, choose }) {
  const box = input({ type: "search", placeholder: text.finder.label, "aria-label": text.finder.label }), listed = element("ul", { class: "found", hidden: "" }), node = element("div", { class: "case-finder" }, box, listed);
  let waiting = null, asked = 0;

  const close = () => { clearTimeout(waiting); asked += 1; listed.hidden = true; };
  function list(all, more) {
    listed.hidden = false;
    listed.replaceChildren(...all.map(([label, about, change, title]) => {
      const choice = button(label, () => { close(); box.value = ""; choose(change); }, { title });
      choice.append(element("small", {}, about));
      return element("li", {}, choice);
    }), ...more ? [element("li", { class: "note", role: "status" }, more)] : []);
  }
  function suggest() {
    const typed = box.value.trim(), own = asked += 1;
    clearTimeout(waiting);
    if (!typed) { listed.hidden = true; return; }
    const near = objectsWith(typed, network, names);
    list(near, text.finder.asking);
    waiting = setTimeout(async () => {
      let found;
      try { found = await demands(typed, few); } catch (error) { if (own === asked && error.name !== "AbortError") list(near, error.message); return; }
      if (own !== asked) return;
      const all = [...near, ...found.rows.map(one => [flowName(one, names), text.finder.demand(one.leaf[0]), { tab: null, ...demandAddress(one.leaf) }, tipOf(flowName(one), flowName(one, names))])];
      list(all, all.length ? found.found > found.rows.length ? text.finder.more(found.found - found.rows.length) : "" : text.nothing);
    }, 200);
  }
  box.addEventListener("input", suggest);
  node.addEventListener("keydown", event => {
    const choices = [...listed.querySelectorAll("button")], here = choices.indexOf(document.activeElement);
    const run = { Enter: here < 0 ? () => choices[0]?.click() : null, ArrowDown: () => choices[Math.min(choices.length - 1, here + 1)]?.focus(),
      ArrowUp: () => (choices[here - 1] ?? box).focus(), Escape: box.value ? () => { box.value = ""; close(); box.focus(); } : null }[event.key];
    if (run) { event.preventDefault(); event.stopPropagation(); run(); }
  });
  return { node, close };
}
