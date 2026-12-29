// The network that an edit starts from: what NetLab answered about a text, joined with the places of that text. An
// object that no line of the text states, as one that a step of a recipe made, has no path and cannot be edited.
import { networkOf } from "../map/network.js";

const step = one => one !== null && typeof one === "object" ? one.position ?? one.value : one;
/** A path without the step of a recipe that adds this part of the model, as a Draft wants it. */
const inner = path => path[0] === "recipe" && path[2] === "add" ? path.slice(3) : path;
/** The path of a place that NetLab names in a file, with the step of a recipe around it. */
export const pathInFile = ({ key_path: keys }) => keys.map(step);
/** The same as a Draft wants it. */
export const pathOfPlace = place => inner(pathInFile(place));

/** Tells whether a record describes one object by its name, and not a family or the copies of a blueprint. */
function alone({ id, path, others }) {
  if (!path || others) return false;
  if (path[0] === "network") return path.filter((_, n) => n > 0 && n % 2 === 0).join("/") === id;
  return path[0] === "physical" && path.slice(1).filter((one, n) => n % 2 === 0 || one !== "physical").join("/") === id;
}

/** Reads the answer of `/preview/drawing` about the text of `draft`. */
export function modelView(answer, draft) {
  const network = networkOf(answer);
  const placed = item => {
    const path = item.path && item.source === answer.source ? inner(item.path) : null;
    // What a step makes and what the file adds have one source, and in a row of a study no place has a line.
    const pair = path && (draft.stepped || !item.line) ? draft.pair(path) : null, known = pair || path && item.line && !draft.stepped ? path : null;
    const one = { ...item, path: known, line: pair ? draft.lineOf(pair.key.range[0]) : known && item.line };
    return { ...one, own: alone(one) };
  };
  const kinds = Object.fromEntries(["places", "cables", "nodes", "holders", "links"].map(kind => [kind, network[kind].map(placed)]));
  const ours = ({ stated, without }) => ({
    stated: stated.map(({ places, ...one }) => ({ ...one, paths: places.filter(place => place.source === answer.source).map(pathOfPlace), files: places.map(place => place.source).filter(source => source !== answer.source) })),
    without,
  });
  return {
    ...network, ...kinds,
    demands: answer.demands.map(one => ({ name: one.address, from: one.sources, to: one.destinations, rate: one.rate })),
    domains: answer.domains.map(({ address, ...one }) => ({ name: address, ...one })),
    questions: answer.questions, failures: answer.failures, modeShares: new Map(Object.entries(answer.mode_shares ?? {})), warnings: answer.warnings,
    selections: answer.selections ?? {}, attributes: answer.attributes ?? {},
    fabric: answer.fabric_optics,
    times: Object.fromEntries(Object.entries(answer.times).map(([field, one]) => [field, ours(one)])),
    source: answer.source, study: Boolean(answer.rows), rows: answer.rows ?? [], row: answer.row ?? 0,
    /** The units that the file states. Those of the network, in `units`, include what NetLab takes without them. */
    stated: Object.fromEntries(Object.entries(answer.units).map(([name, one]) => [name, one.stated])),
  };
}

/** What NetLab would answer about a model without a network. */
export const emptyAnswer = () => ({
  physical: [], nodes: [], wires: [], demands: [], domains: [], questions: [], failures: [], warnings: [], times: {}, rows: null, row: 0, source: null,
  totals: { nodes: 0, links: 0, capacity: 0, traffic: 0 },
  fabric_optics: { pairs: {}, components: {} },
  units: { rate: { effective: "Gb/s", stated: null }, time: { effective: "s", stated: null }, length: { effective: "km", stated: null } },
  omitted: { nodes: 0, wires: 0, physical: 0, demands: 0, domains: 0 }, data_sources: [],
});
