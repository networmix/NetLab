// The parts beside the map: where traffic is lost, the demands, the path of one, the nodes with their FIBs, the links.
import { button, element } from "../../frame/controls.js";
import { metricName } from "../../metrics/metric.js";
import { amount, exactNumber, percent, time } from "../../metrics/values.js";
import { causeLook, causeName, lookOf, swatch } from "./timeline.js";
import { text } from "./text.js";

const most = 300;
/** A demand in the address: its name and its number among those of the same name. */
export const leafKey = ([name, number]) => `${name}:${number}`;
/** The demand that an address names. A name without a number is the first demand of that name. */
export function readLeaf(key, rows) {
  const first = rows.find(one => one.leaf[0] === key), at = key.lastIndexOf(":"), number = Number(key.slice(at + 1));
  return first ? first.leaf : at > 0 && Number.isInteger(number) ? [key.slice(0, at), number] : [key, 0];
}
const list = names => names.join(", ");
export const flowName = one => text.flow(list(one.from), list(one.to));
const note = said => element("p", { class: "note" }, said);
const heads = (...names) => element("thead", {}, element("tr", {}, ...names.map(one => typeof one === "string" ? element("th", {}, one) : one)));
const number = (tag, ...inside) => element(tag, { class: "number" }, ...inside);
const table = (label, head, rows) => element("table", { class: "facts", "aria-label": label }, head, element("tbody", {}, ...rows));
/** A row that does the same as the link or the button in it. */
function opens(on, ...cells) {
  const node = element("tr", { class: on ? "opens chosen" : "opens" }, ...cells);
  node.addEventListener("click", event => { if (!event.target.closest("a, button")) node.querySelector("a, button")?.click(); });
  return node;
}

/** Whether some texts together hold all the words that are looked for. */
const has = (words, ...texts) => { const all = texts.join(" ").toLowerCase(); return words.every(one => all.includes(one)); };

export function lossPanel({ moment, units, course, link, chosen, find }) {
  const { places, demands } = moment, name = one => one.node ?? text.flow(one.from, one.to);
  if (!demands) return [note(text.loss.notRecorded)];
  if (!demands.total) return [note(text.loss.none)];
  // An answer can be without the reasons, and a record without the network that has no failures.
  const { rows } = demands, known = rows.some(one => Object.keys(one.loss).length), whole = rows.some(one => one.healthy !== null), tab = course?.routes ? "path" : "loss";
  return [
    element("h3", {}, text.loss.places),
    places === null ? note(text.loss.unknown) : table(text.loss.places, heads(text.loss.place, text.loss.cause, number("th", `${text.loss.lost}, ${units.rate ?? ""}`)), places.map(one =>
      opens(false, element("td", {}, element("a", { href: link(one.node ? { tab: "nodes", node: one.node } : { tab: "links", link: one.link }) }, name(one))),
        element("td", {}, swatch(causeLook(one.cause)), causeName(one.cause)), number("td", amount(one.lost))))),
    element("h3", {}, text.loss.demands, units.rate ? `, ${units.rate}` : ""), find(demands.found, demands.total),
    rows.length ? table(text.loss.demands, heads(text.loss.demand, ...whole ? [number("th", text.loss.healthy)] : [], number("th", text.loss.delivered), number("th", text.loss.lost), ...known ? [text.loss.cause] : []), rows.map(one => opens(chosen === leafKey(one.leaf) || chosen === one.leaf[0],
      element("td", {}, element("a", { href: link({ tab, demand: leafKey(one.leaf) }), title: one.leaf[0] }, flowName(one))), ...whole ? [number("td", one.healthy === null ? "" : amount(one.healthy))] : [], number("td", amount(one.delivered)),
      number("td", amount(one.offered - one.delivered)), ...known ? [element("td", {}, list(Object.keys(one.loss).map(causeName)))] : []))) : "",
    demands.found > rows.length ? element("p", { class: "note" }, `${text.loss.more(demands.found - rows.length)} `, element("a", { href: link({ all: 1 }) }, text.all)) : "",
  ];
}

const shades = 5;
/** When each demand had its route again: a cell for each pair of nodes, or a row for each demand when some have several nodes. */
export function demandsPanel({ course, units, link, chosen, find, words }) {
  if (!course) return [note(text.demands.noTimes)];
  if (!course.flows) return [note(text.demands.notRecorded)];
  const { rows, total, losing } = course.flows, value = exactNumber, late = Math.max(0, ...rows.filter(one => one.recovered !== null).map(one => value(one.recovered) - course.start));
  const said = one => one.lasting ? text.demands.lasting : one.recovered === null ? one.volume > 0 ? text.demands.full : text.demands.none : time(value(one.recovered) - course.start, units.time);
  const look = one => one.lasting ? "lasting" : one.recovered === null ? one.volume > 0 ? "full" : "" : `late-${Math.max(1, Math.ceil((value(one.recovered) - course.start) / late * shades))}`;
  const cell = one => element("a", { class: `cell ${look(one)}`, href: link({ tab: "path", demand: leafKey(one.leaf) }), "aria-current": leafKey(one.leaf) === chosen ? "true" : null, title: `${flowName(one)}: ${said(one)}`, "aria-label": `${flowName(one)}: ${said(one)}` });
  const single = rows.every(one => one.from.length === 1 && one.to.length === 1), pairs = new Map(rows.map(one => [`${one.from[0]}|${one.to[0]}`, one]));
  const sorted = key => [...new Set(rows.map(one => one[key][0]))].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  const head = element("h3", {}, metricName("recovery"), units.time ? `, ${units.time}` : "");
  const legend = element("p", { class: "key" }, element("span", {}, swatch("cell"), text.demands.none), late ? element("span", {}, swatch(`late-${shades}`), text.demands.upTo(time(late, units.time))) : "", rows.some(one => one.lasting) ? element("span", {}, swatch("lasting"), text.demands.lasting) : "", rows.some(one => look(one) === "full") ? element("span", {}, swatch("full"), text.demands.full) : "",
    // Of a great many demands only those that lose traffic are listed.
    total > rows.length ? `${text.demands.other(total - losing)}${losing > rows.length ? `, ${text.loss.more(losing - rows.length)}` : ""}` : "");
  if (!words.length && single && pairs.size === rows.length && total === rows.length && sorted("to").length <= 40 && rows.length > 3) {
    const to = sorted("to");
    return [head, find(rows.length, rows.length), element("div", { class: "matrix-room" }, element("table", { class: "matrix" }, element("thead", {}, element("tr", {}, element("th", {}, text.demands.corner), ...to.map(name => element("th", { scope: "col" }, element("span", {}, name))))),
      element("tbody", {}, ...sorted("from").map(from => element("tr", {}, element("th", { scope: "row" }, from), ...to.map(name => { const one = pairs.get(`${from}|${name}`); return element("td", {}, one ? cell(one) : ""); })))))), legend];
  }
  const ordered = rows.filter(one => has(words, one.leaf[0], ...one.from, ...one.to)).sort((a, b) => b.lasting - a.lasting || value(b.recovered ?? "0") - value(a.recovered ?? "0") || b.volume - a.volume);
  return [head, find(ordered.length, rows.length), table(text.tabs.demands, heads(text.demands.from, text.demands.to, number("th", metricName("recovery"))), ordered.slice(0, most).map(one => opens(leafKey(one.leaf) === chosen,
    element("td", {}, element("a", { href: link({ tab: "path", demand: leafKey(one.leaf) }) }, list(one.from))), element("td", {}, list(one.to)), number("td", said(one))))), ordered.length > most ? note(text.loss.more(ordered.length - most)) : "", legend];
}

const way = (nodes, outcome) => `${nodes.join(" ")}${text.path.ends[outcome] ? `, ${text.path.ends[outcome]}` : ""}`;

export function pathPanel({ course, moment, units, link, now }) {
  if (!course?.routes) return [note(text.path.none)];
  if (!moment.path) return [note(text.path.choose)];
  const { path, paths } = moment, update = course.last_updates.find(one => leafKey(one.leaf) === leafKey(path.leaf));
  const flow = course.flows.rows.find(one => leafKey(one.leaf) === leafKey(path.leaf));
  return [
    element("h3", {}, text.flow(path.from, path.to)),
    flow?.recovered ? element("p", {}, metricName("recovery"), ` ${time(exactNumber(flow.recovered) - course.start, units.time)}`) : flow?.lasting ? element("p", {}, text.demands.lasting) : "",
    table(text.path.ways, heads(text.path.ways, number("th", text.path.share)), path.ways.map(one => element("tr", {}, element("td", {}, way(one.nodes, one.outcome)), number("td", percent(one.share))))),
    path.ways_total > path.ways.length ? note(text.path.more(path.ways_total - path.ways.length)) : "",
    paths ? table(text.path.changes, heads(text.when.title, text.path.changes), paths.map(one => opens(one.at === now, element("td", { class: "number" }, element("a", { href: link({ at: one.at }) }, time(exactNumber(one.at)))),
      element("td", {}, way(one.nodes, one.outcome), one.ways > 1 ? element("small", {}, ` ${text.path.more(one.ways - 1)}`) : "")))) : "",
    update?.steps.length ? table(text.path.step, heads(text.path.step, text.path.node, number("th", units.time ?? "")), update.steps.map(step => element("tr", {}, element("td", {}, swatch(lookOf[step.kind]), text.steps[step.kind] ?? step.kind),
      element("td", {}, [step.node ?? text.looks.controller, step.to].filter(Boolean).join(" → ")), number("td", time(step.end - step.start))))) : "",
  ];
}

export function nodesPanel({ moment, network, units, link, node, course, leaves, find, words }) {
  const { fib, updates } = moment;
  if (!node) {
    // Every node is here for its forwarding table, also when no traffic ends at it.
    const received = new Map((moment.nodes ?? []).map(one => [one.node, one])), lost = one => received.has(one) ? received.get(one).offered - received.get(one).delivered : -1;
    const names = network.nodes.map(one => one.address), nodes = names.filter(one => has(words, one)).sort((a, b) => lost(b) - lost(a) || a.localeCompare(b, "en", { numeric: true })), counted = received.size > 0;
    return [moment.nodes === null ? note(text.nodes.notRecorded) : counted ? "" : note(text.nodes.several), find(nodes.length, names.length),
      table(text.tabs.nodes, heads(text.nodes.node, ...counted ? [number("th", `${text.nodes.received}, ${units.rate ?? ""}`), number("th", text.nodes.offered), number("th", text.loss.lost)] : []), nodes.slice(0, most).map(name => {
        const one = received.get(name), cells = one ? [amount(one.delivered), amount(one.offered), one.offered > 0 ? percent(1 - one.delivered / one.offered) : ""] : ["", "", ""];
        return opens(false, element("td", {}, element("a", { href: link({ node: name }) }, name)), ...counted ? cells.map(said => number("td", said)) : []);
      })), nodes.length > most ? note(text.nodes.more(nodes.length - most)) : "",
      ...course?.routes ? updated(updates, link, true) : []];
  }
  const back = element("a", { class: "up", href: link({ node: null }) }, `‹ ${text.nodes.all}`);
  const own = loadsOf(moment).filter(one => one.from === node || one.to === node), links = own.length ? [element("h3", {}, text.nodes.of(node)), loadsTable(text.nodes.of(node), own, units, link)] : [];
  if (!fib) return [back, element("h3", {}, node), note(text.nodes.unknown), ...links];
  const hop = one => element("a", { href: link({ node: one.to }) }, one.to), join = parts => parts.flatMap((one, i) => i ? [", ", one] : [one]);
  const plain = ({ hops, tunnels }) => list([...hops.map(one => one.to), ...tunnels.map(one => `${text.fib.tunnel} ${list(one.links)}`)]) || text.fib.noRoute;
  const ways = row => row.tunnels.length ? row.tunnels.map(one => element("div", {}, `${text.fib.tunnel} `, element("small", {}, list(one.links)))) : row.hops.length ? join(row.hops.map(hop)) : [element("strong", {}, text.fib.noRoute)];
  return [back, element("h3", {}, node), note(fib.changed ? text.fib.changed(fib.changed, fib.total) : text.nodes.routes(fib.total)),
    table(text.fib.title, heads(text.fib.destination, text.fib.next, text.fib.protocol, number("th", text.fib.update)), fib.rows.map(row => {
      const leaf = leaves(node, row.to);
      return element("tr", { class: row.was ? "changed" : null }, element("td", {}, leaf ? element("a", { href: link({ demand: leaf, tab: "path" }) }, row.to) : row.to, row.mesh ? element("small", {}, ` ${row.mesh}`) : ""),
        element("td", {}, ...ways(row), row.was ? element("small", { class: "was" }, text.fib.was(plain(row.was))) : ""), element("td", {}, text.fib.protocols[row.protocol] ?? row.protocol ?? ""),
        number("td", row.next ? element("a", { href: link({ at: row.next }) }, time(exactNumber(row.next))) : ""));
    })),
    fib.total > fib.rows.length ? note(text.fib.first(fib.rows.length)) : "", ...updated(updates, link, false), ...links];
}

function updated(updates, link, all) {
  if (!updates?.total) return [note(text.nodes.none)];
  return [element("h3", {}, text.nodes.updates), table(text.nodes.updates, heads(text.when.title, ...all ? [text.nodes.node] : [], text.fib.destination), updates.rows.map(one => opens(false,
    element("td", { class: "number" }, element("a", { href: link({ at: one.at }) }, time(exactNumber(one.at)))), ...all ? [element("td", {}, element("a", { href: link({ node: one.node, at: one.at }) }, one.node))] : [],
    element("td", {}, one.routes > one.to.length ? text.nodes.routes(one.routes) : list(one.to))))), updates.total > updates.rows.length ? note(text.fib.first(updates.rows.length)) : ""];
}

/** The directions of the links that carry traffic or could, the fullest first. */
const loadsOf = moment => (moment.loads ?? []).flatMap(({ wire: [name, a, b], directions }) => directions.flatMap((one, i) => one && one[0] !== null ? [{ name, from: i ? b : a, to: i ? a : b, load: one[0], capacity: one[1], share: one[1] > 0 ? one[0] / one[1] : null }] : []))
  .filter(one => one.capacity > 0 || one.load > 0).sort((a, b) => (b.share ?? Infinity) - (a.share ?? Infinity) || a.name.localeCompare(b.name));
const loadsTable = (label, rows, units, link, chosen) => table(label, heads(text.links.link, number("th", `${text.links.load}, ${units.rate ?? ""}`), number("th", text.links.capacity), number("th", text.links.utilization)), rows.map(one => opens(one.name === chosen,
  element("td", {}, element("a", { href: link({ tab: "links", node: null, link: one.name === chosen ? null : one.name }), title: one.name }, text.flow(one.from, one.to))), number("td", amount(one.load)), number("td", amount(one.capacity)), number("td", one.share === null ? "" : percent(one.share)))));

export function linksPanel({ moment, units, link, chosen, compute, find, words }) {
  const { wires } = moment.down, failed = wires.filter(one => has(words, ...one)), { placement_loads: placed } = moment, all = loadsOf(placed ?? moment), known = all.filter(one => has(words, one.name, one.from, one.to));
  const rows = [...known.filter(one => one.name === chosen), ...known.filter(one => one.name !== chosen)];
  const loads = label => [loadsTable(label, rows.slice(0, most), units, link, chosen), rows.length > most ? note(text.links.more(rows.length - most)) : ""];
  return [
    find(failed.length + rows.length, wires.length + all.length),
    ...failed.length ? [element("h3", {}, text.links.failed(failed.length)), table(text.links.failed(failed.length), "", failed.slice(0, most).map(([name, a, b]) => opens(name === chosen,
      element("td", {}, element("a", { href: link({ link: name === chosen ? null : name }) }, text.between(a, b))), element("td", {}, name)))), failed.length > most ? note(text.links.others(failed.length - most)) : "", element("h3", {}, text.links.load)] : [],
    ...moment.loads ? loads(text.tabs.links)
      : [note(text.links.unknown), ...moment.can_compute_loads ? [button(text.links.compute, compute)] : [],
        ...placed ? [element("h3", {}, text.links.settled), note(text.links.source(placed.question)), ...placed.loads ? loads(text.links.settled) : [button(text.links.show, compute)]] : []],
  ];
}
