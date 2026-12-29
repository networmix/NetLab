// What a case or a moment of a run adds to a network: what failed, how full the links are, what each node receives,
// and the way of one demand. Everything is named by the addresses of `topology_view`:
//   down:  { nodes: [address], wires: [identity], physical: [address], either: [[address], [address]] }, where `either` has
//          alternatives: the elements of one of its lists failed, and it is not known of which. `drained` has the
//          { nodes, wires } that planned work or automation took out of service, which work and are marked all the same
//   loads: [{ wire: identity, directions: [[load, capacity], [load, capacity]], utilization: [{ share }, { share }] }]
//   nodes: [{ node: address, offered, delivered, loss_share }]
//   path:  { steps: [{ wire: identity, from: node, to: node, kind: "now" | "old" | "blackhole" | "loop" }], ends: [node], title: the name of its demand }
// What a state leaves out is unknown, and the map does not show it as zero.
import { tupleKey } from "../identity.js";
import { wireKey } from "./network.js";
import { text } from "./text.js";

/** The fuller direction decides. A direction without capacity has no share. */
function share(utilization) {
  const known = utilization.map(one => one.share).filter(one => one !== null);
  return known.length ? Math.max(...known) : undefined;
}

export function readState(state, network, shortFailureCounts = false) {
  const down = { nodes: new Set(state?.down?.nodes), wires: new Set((state?.down?.wires ?? []).map(wireKey)), physical: new Set(state?.down?.physical), either: new Set(state?.down?.either?.flat()) };
  const loads = new Map((state?.loads ?? []).map(({ wire, directions, utilization }) => [wireKey(wire), { directions, share: share(utilization) }]));
  const received = new Map((state?.nodes ?? []).map(one => [one.node, one])), { rate } = network.units;
  const failedLink = link => down.wires.has(link.key);
  const drained = { nodes: new Set(state?.down?.drained?.nodes.filter(node => !down.nodes.has(node))), wires: new Set(state?.down?.drained?.wires.map(wireKey)) };
  // The links of a drained node are out of service with it, as those of a failed one are.
  const drainedLink = link => !failedLink(link) && (drained.wires.has(link.key) || drained.nodes.has(link.a) || drained.nodes.has(link.b));
  const stateName = (gone, out) => !out ? text.failed : gone ? text.failedOrDrained : text.drained;
  const failedLinks = shortFailureCounts && down.wires.size ? network.links.filter(failedLink) : [];

  /** What a mark of the drawing shows: whether all or some of it failed, the share of traffic that it does not receive, and its tooltip. */
  function item({ name, nodes, placeId }) {
    const broken = nodes.filter(node => down.nodes.has(node.id)).length, out = nodes.filter(node => drained.nodes.has(node.id)).length, gone = broken + out, called = stateName(broken, out), known = nodes.map(node => received.get(node.id)).filter(Boolean);
    const [offered, delivered] = ["offered", "delivered"].map(key => known.reduce((sum, one) => sum + one[key], 0));
    const failed = down.physical.has(placeId) || nodes.length > 0 && gone === nodes.length, some = failed ? null : gone ? text.someFailed(gone, nodes.length, called) : down.either.has(placeId) ? text.either : null;
    const lines = [nodes.length === 1 && nodes[0].id === name ? name : `${name}, ${text.nodes(nodes.length)}`, failed ? down.physical.has(placeId) ? text.failed : called : some, known.length ? text.received(delivered, offered, rate) : null];
    const missing = known.length === 1 ? known[0].loss_share ?? 0 : offered > 0 ? 1 - delivered / offered : 0;
    const members = failedLinks.length ? new Set(nodes.map(one => one.id)) : null;
    const internal = members ? failedLinks.filter(link => members.has(link.a) && members.has(link.b)).length : 0;
    const mark = shortFailureCounts && !failed && (gone || internal) ? text.downCount(gone || internal) : some;
    if (internal && !some && !failed) lines.push(text.downLinks(internal));
    return { failed, some: mark, missing: Math.max(0, missing), said: lines.filter(Boolean).join("\n") };
  }

  function bundle({ a, b, links }) {
    const broken = links.filter(failedLink), gone = [...broken, ...drained.nodes.size || drained.wires.size ? links.filter(drainedLink) : []], failed = gone.length === links.length;
    const called = stateName(broken.length, gone.length - broken.length), some = failed || !gone.length ? null : text.someFailed(gone.length, links.length, called);
    // At a down node, equal failure counts on its adjoining bundles need one map label.
    let countGroup;
    if (shortFailureCounts && some && down.nodes.size) {
      for (const end of [a, b]) {
        const nodes = new Set(end.nodes.filter(node => down.nodes.has(node.id)).map(node => node.id));
        const affected = gone.map(link => [link.a, link.b].find(node => nodes.has(node)));
        if (affected.every(Boolean)) {
          countGroup = tupleKey([end.key, some, ...new Set(affected.sort())]);
          break;
        }
      }
    }
    const ends = link => tupleKey([link.a, link.b].sort()), pairs = Map.groupBy(links, ends);
    const each = links.slice(0, 6).flatMap(link => {
      const load = loads.get(link.key);
      const ways = [[link.a, link.b], [link.b, link.a]];
      const name = label => pairs.get(ends(link)).length > 1 ? `${link.id} · ${label}` : label;
      return [...links.length > 1 && gone.includes(link) && (!failed || pairs.get(ends(link)).length > 1) ? [`${name(text.between(link.a, link.b))}: ${failedLink(link) ? text.failed : text.drained}`] : [],
        ...(load?.directions ?? []).flatMap((one, i) => one && one[0] !== null ? [text.load(name(text.along(...ways[i])), ...one, rate)] : [])];
    });
    const title = text.between(a.name, b.name);
    return { failed, some, countGroup, title, said: [links.length > 1 ? `${title}, ${text.links(links.length)}` : title, failed ? called : some, ...each, links.length > 6 ? text.more(links.length - 6) : null].filter(Boolean).join("\n") };
  }

  function cable({ a, b, cables }) {
    const failed = cables.every(one => down.physical.has(one.id)), either = !failed && cables.some(one => down.either.has(one.id));
    const missing = [...new Set(cables.flatMap(one => one.missing ?? []))];
    return { failed, either, gap: missing.length > 0, said: [`${text.between(a.name, b.name)}, ${text.cables(cables.length)}`,
      ...missing.length ? [text.unplaced(missing.join(", "))] : [],
      ...cables.slice(0, 6).map(one => down.physical.has(one.id) ? `${one.id}: ${text.failed}` : down.either.has(one.id) ? `${one.id}: ${text.either}` : one.id)].join("\n") };
  }
  /** The cables between two places in groups of their own: those that work, those that may have failed and those that failed. */
  const parted = groups => groups.flatMap(group => {
    const kinds = Map.groupBy(group.cables, one => down.physical.has(one.id) ? "failed" : down.either.has(one.id) ? "either" : "working");
    return kinds.size < 2 ? [group] : ["working", "either", "failed"].filter(kind => kinds.has(kind))
      .map((kind, beside) => ({ ...group, key: tupleKey([group.key, kind]), cables: kinds.get(kind), beside }));
  });
  /** Whether a cable of this group failed, or may have failed. */
  const cut = ({ cables }) => cables.some(one => down.physical.has(one.id) || down.either.has(one.id));
  return { item, bundle, cable, cut, parted, loads, path: state?.path ?? null, shows: {
    down: [down.nodes, down.wires, down.physical, drained.nodes, drained.wires].some(set => set.size),
    downName: stateName([down.nodes, down.wires, down.physical].some(set => set.size), drained.nodes.size || drained.wires.size),
    either: down.either.size > 0,
    missing: (state?.nodes ?? []).some(node => node.loss_share > 0),
  } };
}
