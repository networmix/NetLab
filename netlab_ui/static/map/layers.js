// What the map shows on top of a network. Color has one meaning at a time, so one coloring is on. Overlays do not share
// anything and turn on and off by themselves. A new coloring is one more entry here: the menu and the legend follow.
import { text } from "./text.js";

const shades = 5;  // Of a sequence of colors, from --step-1 to --step-5 and from --load-1 to --load-5.
const systemsWithColor = 5;  // People tell so many colors apart. The largest systems get them, the others share one.
const most = value => Array.isArray(value) ? Math.max(...value) : value;

/** The systems of a network with the number of their nodes, by number. Nodes without one come last. */
export function systems(network) {
  const found = new Map();
  for (const { asn } of network.nodes) found.set(asn, (found.get(asn) ?? 0) + 1);
  if ([...found.keys()].every(asn => asn === null)) return [];
  const list = [...found].map(([asn, nodes]) => ({ asn, nodes })).sort((a, b) => (a.asn ?? Infinity) - (b.asn ?? Infinity));
  const looks = network.systemLooks ?? looksOf(list);
  return list.map(one => ({ ...one, look: one.asn === null ? "as-none" : looks.get(one.asn) }));
}

/** The look of each system. One that had a look keeps it, and the largest of the others take those that are free. */
function looksOf(list, before = new Map()) {
  const numbered = list.filter(one => one.asn !== null), looks = new Map(numbered.filter(one => before.has(one.asn)).map(one => [one.asn, before.get(one.asn)]));
  for (const { asn } of numbered.sort((a, b) => b.nodes - a.nodes)) if (!looks.has(asn)) looks.set(asn, freeLook(looks));
  return looks;
}
const freeLook = looks => { const used = new Set(looks.values()); return Array.from({ length: systemsWithColor }, (_, i) => `as-${i + 1}`).find(one => !used.has(one)) ?? "as-rest"; };

/** Lets the systems of a network that a person changes keep the looks that they had before the change. */
export function keepLooks(network, before) { network.systemLooks = looksOf(systems(network), before?.systemLooks); }

/** The entry of the legend for a system that has no node yet. */
export const emptySystem = (network, asn) => ({ id: asn, label: text.as.name(asn), look: freeLook(network.systemLooks ?? new Map()), count: 0, shape: "dot" });

const as = {
  id: "as",
  offered: network => systems(network).length > 0,
  legend(network) {
    const asn = new Map(network.nodes.map(node => [node.id, node.asn]));
    const across = network.links.filter(link => asn.get(link.a) !== asn.get(link.b)).length;
    return [...systems(network).map(one => ({ id: one.asn, label: one.asn === null ? text.as.none : text.as.name(one.asn), look: one.look, count: one.nodes, shape: "dot" })),
      ...across ? [{ id: "between", label: text.as.between, look: "between", count: across, shape: "line" }] : []];
  },
  paint(network, chosen) {
    const asn = new Map(network.nodes.map(node => [node.id, node.asn])), looks = new Map(systems(network).map(one => [one.asn, one.look]));
    const pale = one => chosen !== undefined && chosen !== one;
    return {
      item({ nodes }) {
        const count = Map.groupBy(nodes, node => node.asn);
        return [...count].map(([one, held]) => ({ look: looks.get(one), pale: pale(one), share: held.length / nodes.length }));
      },
      bundle({ links }) {
        const kinds = new Set(links.map(link => asn.get(link.a) === asn.get(link.b) ? asn.get(link.a) : "between")), [kind] = kinds;
        if (kinds.size > 1 || kind === null) return null;
        return { look: kind === "between" ? "between" : looks.get(kind), pale: pale(kind) };
      },
    };
  },
};

/** A number of each link in at most five steps. Two directions with different values count with the larger one. */
function byNumber(id, unit) {
  const steps = network => {
    const values = [...new Set(network.links.map(link => most(link[id])).filter(value => value !== null))].sort((a, b) => a - b), many = Math.min(values.length, shades);
    return Array.from({ length: many }, (_, i) => {
      const part = values.slice(Math.round(i * values.length / many), Math.round((i + 1) * values.length / many));
      return { from: part[0], to: part.at(-1), look: `step-${many === 1 ? 3 : 1 + Math.round(i * (shades - 1) / (many - 1))}` };
    });
  };
  return {
    id, offered: network => steps(network).length > 1,
    legend: network => steps(network).map(({ from, to, look }) => ({ id: from, label: text.steps(from, to, network.units[unit]), look, shape: "line",
      count: network.links.filter(link => most(link[id]) >= from && most(link[id]) <= to && link[id] !== null).length })),
    paint(network, chosen) {
      const all = steps(network);
      return { item: () => null, bundle({ links }) {
        const values = links.map(link => most(link[id])).filter(value => value !== null), step = values.length ? all.findLast(one => Math.max(...values) >= one.from) : null;
        return step ? { look: step.look, pale: chosen !== undefined && chosen !== step.from } : { look: "unknown" };
      } };
    },
  };
}

/** The step of a load: quarters of the capacity, and the full link apart. */
export const loadStep = share => share >= 1 - 1e-9 ? shades : 1 + Math.min(shades - 2, Math.floor(share * (shades - 1)));

const utilization = {
  id: "utilization", offered: (_, state) => state?.loads?.some(row => row.utilization.some(({ share }) => share !== null)) ?? false,
  legend: () => text.loads.map((label, i) => ({ label, look: `load-${i + 1}`, shape: "line" })),
  paint: (_, chosen, loads) => ({ item: () => null, bundle({ links }) {
    const shares = links.map(link => loads.get(link.key)?.share).filter(share => share !== undefined);
    return { look: shares.length ? `load-${loadStep(Math.max(...shares))}` : "unknown" };
  } }),
};

const path = {
  id: "path", offered: (_, state) => Boolean(state?.path), title: state => state.path.title,
  legend: (_, state) => ["now", "old", "blackhole", "loop"].filter(kind => state.path.steps.some(one => one.kind === kind)).map(kind => ({ label: text.ways[kind], look: `way-${kind}`, shape: "line" })),
  paint: () => ({ item: () => null, bundle: () => ({ look: "quiet" }) }),
};

/** In the order in which one is taken when nobody has chosen: what a state shows comes before what the model has. */
const colorings = [path, utilization, as, byNumber("capacity", "rate"), byNumber("delay", "time")];
const overlays = [{ id: "cables", offered: network => network.cables.length > 0 }];

export const colorsOf = (network, state) => colorings.filter(one => one.offered(network, state));
export const overlaysOf = network => overlays.filter(one => one.offered(network));

/**
 * What lies over the network on the maps of results: only what a person has chosen in Layers. `show` and `stacked` are
 * the parts of an address that keep this choice, and `chosenOverlays` writes them.
 */
export const resultOverlays = ({ show, stacked } = {}) => {
  const chosen = show?.split(",") ?? [];
  return { hidden: overlays.map(one => one.id).filter(id => !chosen.includes(id)), stacked: stacked === "1" };
};
export const chosenOverlays = ({ hidden, stacked }) => ({ show: overlays.map(one => one.id).filter(id => !hidden.includes(id)).join() || null, stacked: stacked ? "1" : null });

/** Tells whether the AS numbers say something about a network: it has several, or BGP routes it. */
const bySystems = network => systems(network).filter(one => one.asn !== null).length > 1 || Boolean(network.domains?.some(one => one.routing === "bgp"));

/** The coloring for the id that a person chose, null for none. Without a choice, that of the state, or AS where the numbers say something. */
export function coloring(network, state, chosen, defaultColor) {
  if (chosen === null) return null;
  const offered = colorsOf(network, state), own = ["path", "utilization"];
  return offered.find(one => one.id === chosen)
    ?? offered.find(one => defaultColor === undefined
      ? own.includes(one.id) || one.id === "as" && bySystems(network)
      : one.id === defaultColor) ?? null;
}
