// What one frame of the logical layer draws (VIS-SPEC С1, С3, С3а, С5): which groups are folded into signs, which
// wires stand inside a sign, on a summary line or alone, and what each sign, line and band says. Every wire of the
// frame has exactly one place. Counts come from the reply's summaries; the wires give only identities. No DOM.
//
// Ids are the JSON keys of topology.js: ["group", holder, family, site] for a group and its sign, ["node", address]
// for a node, ["wire", ...] for a wire. A line is named by the sorted pair of the items it joins.
import { pairKey } from "./topology-rows.js";

// A frame with more shown wires than this opens as an overview (Р2).
export const overviewLimit = 48;

const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const kindOf = id => JSON.parse(id)[0];
export const isGroup = id => kindOf(id) === "group";

// One end of a list request: a group key or a node reference.
export function endOf(id) {
  const [kind, ...parts] = JSON.parse(id);
  if (kind !== "group") return { kind, id: parts[0] };
  const [holder, family, site] = parts;
  return { holder, family, site };
}

// The nodes that hold their groups open: a node, both ends of a wire, the shown ends of a demand. A physical object
// holds none (С1).
export function heldNodes(index, refs) {
  const held = new Set();
  const add = address => held.add(JSON.stringify(["node", address]));
  for (const ref of refs) {
    if (ref?.kind === "node") add(ref.id);
    if (ref?.kind === "wire") ref.id.slice(1).forEach(add);
    if (ref?.kind === "demand") {
      const demand = index.objects.get(JSON.stringify(["demand", ref.id]))?.value;
      for (const address of [...demand?.sources ?? [], ...demand?.destinations ?? []]) add(address);
    }
  }
  return held;
}

// The composition of a logical graph. `choices` maps a group to true (folded) or false (open) where the person
// decided; `overview` is the state of every other group that may fold; `held` nodes keep their groups open.
export function compose(graph, { overview = false, choices = new Map(), held = new Set() } = {}) {
  const members = new Map();
  for (const node of graph.nodes) {
    if (!node.group) continue;
    if (!members.has(node.group)) members.set(node.group, []);
    members.get(node.group).push(node);
  }
  const foldable = new Set(), locked = new Set(), folded = new Set();
  for (const [key, nodes] of members) {
    if (nodes.length < 2 || graph.groups.get(key).components !== 1) continue;
    foldable.add(key);
    if (nodes.some(node => held.has(node.id))) locked.add(key);
    else if (choices.get(key) ?? overview) folded.add(key);
  }
  const itemOf = new Map(graph.nodes.map(node => [node.id, folded.has(node.group) ? node.group : node.id]));
  const nodes = new Map(graph.nodes.map(node => [node.id, node]));
  const signs = new Map([...folded].map(key => [key, { id: key, group: graph.groups.get(key), members: members.get(key), wires: [] }]));
  const lines = new Map(), edges = [];
  for (const edge of graph.edges) {
    const a = itemOf.get(edge.from), b = itemOf.get(edge.to);
    if (!folded.has(a) && !folded.has(b)) {
      edges.push(edge);
    } else if (a === b) {
      signs.get(a).wires.push(edge);
    } else {
      const id = pairKey(a, b);
      if (!lines.has(id)) {
        const [own, other] = folded.has(a) ? [b, a] : [a, b];
        // Two signs share one summary; a node has its own towards the sign.
        const counts = (folded.has(own) ? graph.groups.get(own) : nodes.get(own)).between.get(other);
        lines.set(id, { id, ends: [a, b], wires: [], counts });
      }
      lines.get(id).wires.push(edge);
    }
  }
  // Keep the maximum on the representative of its wire, including over a closed band.
  if (graph.peak?.id) {
    const { id, direction, percent } = graph.peak;
    const sender = itemOf.get(JSON.stringify(["node", direction[1]]));
    const receiver = itemOf.get(JSON.stringify(["node", direction[2]]));
    if (sender === receiver && signs.has(sender)) signs.get(sender).peak = `${percent} ↻`;
    const line = lines.get(pairKey(sender, receiver));
    if (line?.wires.some(wire => wire.id === id)) line.peak = { sender, percent };
  }
  return { foldable, locked, folded, members, itemOf, signs, lines, edges, nodes: graph.nodes.filter(node => !folded.has(node.group)) };
}

// Links with an effect that takes no direction down: circuit loss, drop or drain.
const otherLinks = ({ affected, down, partial }) => affected === null ? 0 : affected - down - partial;

function effectText({ down, partial, ...counts }, noun) {
  const other = otherLinks({ down, partial, ...counts });
  return [down && (noun ? `${count(down, noun)} down` : `${down} down`), partial && `${partial} partial`, other && `${other} other`]
    .filter(Boolean).join(", ");
}

// How the selection touches a set of wires: the number of those it is, ends or uses.
export const relatedCount = (wires, selection) => wires.filter(({ id }) => id === selection.id || selection.related.has(id)).length;

// The caption of a summary line: its links, their effects and causes.
export function lineText({ counts }) {
  const effects = effectText(counts);
  return `${count(counts.wires, "link")}${effects ? `, ${effects}` : ""}${counts.causes ? ` · cause ${counts.causes}` : ""}`;
}

// What a sign says whatever is selected: its name with the shown count, then its rows with a tone each.
export function signText({ group, members, peak }) {
  const { inside } = group, links = effectText(inside, "link");
  const otherNodes = members.filter(node => node.tone !== "failed" && node.effects.length).length;
  const nodes = [group.members.down && `${count(group.members.down, "node")} down`,
    otherNodes && `${count(otherNodes, "node")} with other effects`].filter(Boolean).join(", ");
  return { name: group.heading, rows: [...peak ? [{ text: peak }] : [], { text: `${count(inside.wires, "link")} inside` }, ...links ? [{ text: links, tone: "danger" }] : [],
    ...nodes ? [{ text: nodes, tone: "danger" }] : []] };
}

// The marks of a sign: the demand ends and causes among its members, the neighbours of the selection and its links
// inside. `widestMarks` are the most the row may hold, so the choice of a demand or an object never changes the plate:
// a selected node has neighbours but no links inside a folded group, a physical object the reverse.
export function signMarks({ group, members, wires }, { sources, destinations, selection, neighbours }) {
  const has = ends => members.some(node => ends.has(node.id));
  const near = members.filter(node => neighbours.has(node.id)).length, related = relatedCount(wires, selection);
  return [has(sources) && "S", has(destinations) && "D", causeMark(group), near && `neighbors ${near}`, related && `◆ ${related}`]
    .filter(Boolean).join("  ");
}
const causeMark = ({ members, inside }) => {
  const causes = (members.causes ?? 0) + (inside.causes ?? 0);
  return causes ? `cause ${causes}` : null;
};
export const widestMarks = ({ group, members, wires }) =>
  [`neighbors ${members.length}`, `◆ ${wires.length}`].map(last => ["S", "D", causeMark(group), last].filter(Boolean).join("  "));

// The members of a sign by role and by tier, for its title; members of several tiers also give their range (С6).
export function memberText({ members }) {
  const roles = new Map();
  for (const { role } of members) roles.set(role, (roles.get(role) ?? 0) + 1);
  const tiers = new Map();
  for (const { tier } of members) if (tier != null) tiers.set(String(tier), (tiers.get(String(tier)) ?? 0) + 1);
  const order = [...tiers.keys()].sort((a, b) => BigInt(a) < BigInt(b) ? -1 : 1), without = members.length - [...tiers.values()].reduce((sum, n) => sum + n, 0);
  const counted = [...order.map(tier => `tier ${tier}: ${tiers.get(tier)}`), ...order.length && without ? [`no tier: ${without}`] : []].join(", ");
  return [[...roles].map(([role, n]) => `${role ?? "no role"} ${n}`).join(", "),
    order.length > 1 ? `tiers ${order[0]}–${order.at(-1)}` : "", counted].filter(Boolean).join(" · ");
}

// The opposite ends of the selected node's shown wires; no other selection has neighbours.
export function selectionNeighbours(graph, selection) {
  const found = new Set();
  if (!selection.id || kindOf(selection.id) !== "node") return found;
  for (const { from, to } of graph.edges) {
    if (from === selection.id) found.add(to);
    else if (to === selection.id) found.add(from);
  }
  return found;
}

// С3а between two neighbouring rows of items: every item is a sign, two or more on each side, six pairs or more, and
// each pair joined by the same number of shown links. The band stands for its summary lines, except those with an
// effect, a cause, the selection or a load other than the usual one: the most frequent count, the smaller on a tie.
// Its counts cover the whole block. Null where the rule does not hold.
export function groupBand(composition, left, right, selection, load) {
  const { signs, lines } = composition;
  if (left.length < 2 || right.length < 2 || left.length * right.length < 6) return null;
  if (![...left, ...right].every(id => signs.has(id))) return null;
  const pairs = left.flatMap(a => right.map(b => lines.get(pairKey(a, b))));
  if (pairs.some(line => !line || line.counts.wires !== pairs[0].counts.wires)) return null;
  const tally = new Map();
  for (const { counts } of pairs) tally.set(counts.loaded, (tally.get(counts.loaded) ?? 0) + 1);
  const [[base]] = [...tally].sort(([a, m], [b, n]) => n - m || a - b);
  const over = new Map();
  for (const line of pairs) {
    const { counts, wires } = line;
    const why = [line.peak && "peak", counts.down && "down", counts.partial && "partial", otherLinks(counts) && "other effects", counts.causes && "cause",
      relatedCount(wires, selection) && "selection", counts.loaded !== base && "load"].filter(Boolean);
    if (why.length) over.set(line.id, why);
  }
  const sum = field => pairs[0].counts[field] === null ? null : pairs.reduce((total, { counts }) => total + counts[field], 0);
  const total = Object.fromEntries(["wires", "down", "partial", "affected", "causes", "loaded"].map(field => [field, sum(field)]));
  const effects = effectText(total), each = pairs[0].counts.wires;
  const loadedPairs = pairs.filter(({ counts }) => counts.loaded).length;
  return {
    key: JSON.stringify([left[0], right[0]]), left, right, pairs, over, base,
    lines: [
      { text: `${left.length} × ${right.length} groups, all ${pairs.length} pairs, ${count(each, "link")} each` },
      { text: lineText({ counts: total }), tone: effects ? "danger" : undefined },
      ...load ? [{ text: load.status ? `load ${load.status}` : `load on ${loadedPairs} of ${pairs.length} pairs` }] : [],
    ],
  };
}
