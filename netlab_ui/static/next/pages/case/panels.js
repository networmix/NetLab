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

export function lossPanel({ moment, units, link, chosen }) {
  const { places, demands } = moment, name = one => one.node ?? text.flow(one.from, one.to);
  if (!demands.total) return [note(text.loss.none)];
  // A static answer can be without the reasons.
  const known = demands.rows.some(one => Object.keys(one.loss).length);
  return [
    element("h3", {}, text.loss.places),
    places === null ? note(text.loss.unknown) : table(text.loss.places, heads(text.loss.place, text.loss.cause, number("th", `${text.loss.lost}, ${units.rate ?? ""}`)), places.map(one =>
      opens(false, element("td", {}, element("a", { href: link(one.node ? { tab: "nodes", node: one.node } : { tab: "links", link: one.link }) }, name(one))),
        element("td", {}, swatch(causeLook(one.cause)), causeName(one.cause)), number("td", amount(one.lost))))),
    element("h3", {}, text.loss.demands),
    table(text.loss.demands, heads(text.demands.from, text.demands.to, number("th", `${text.loss.lost}, ${units.rate ?? ""}`), ...known ? [text.loss.cause] : []), demands.rows.map(one => opens(chosen === leafKey(one.leaf) || chosen === one.leaf[0],
      element("td", {}, element("a", { href: link({ tab: "path", demand: leafKey(one.leaf) }) }, list(one.from))), element("td", {}, list(one.to)),
      number("td", amount(one.offered - one.delivered)), ...known ? [element("td", {}, list(Object.keys(one.loss).map(causeName)))] : []))),
    demands.total > demands.rows.length ? note(text.loss.more(demands.total - demands.rows.length)) : "",
  ];
}

const shades = 5;
/** When each demand had its route again: a cell for each pair of nodes, or a row for each demand when some have several nodes. */
export function demandsPanel({ course, units, link, chosen }) {
  if (!course) return [note(text.demands.noTimes)];
  const { rows, total } = course.flows, value = exactNumber, late = Math.max(0, ...rows.filter(one => one.recovered !== null).map(one => value(one.recovered) - course.start));
  const said = one => one.lasting ? text.demands.lasting : one.recovered === null ? text.demands.none : time(value(one.recovered) - course.start, units.time);
  const look = one => one.lasting ? "lasting" : one.recovered === null ? "" : `late-${Math.max(1, Math.ceil((value(one.recovered) - course.start) / late * shades))}`;
  const cell = one => element("a", { class: `cell ${look(one)}`, href: link({ tab: "path", demand: leafKey(one.leaf) }), "aria-current": leafKey(one.leaf) === chosen ? "true" : null, title: `${flowName(one)}: ${said(one)}`, "aria-label": `${flowName(one)}: ${said(one)}` });
  const single = rows.every(one => one.from.length === 1 && one.to.length === 1), pairs = new Map(rows.map(one => [`${one.from[0]}|${one.to[0]}`, one]));
  const sorted = key => [...new Set(rows.map(one => one[key][0]))].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  const head = element("h3", {}, metricName("recovery"), units.time ? `, ${units.time}` : "");
  const legend = element("p", { class: "key" }, element("span", {}, swatch("cell"), text.demands.none), late ? element("span", {}, swatch(`late-${shades}`), text.demands.upTo(time(late, units.time))) : "", rows.some(one => one.lasting) ? element("span", {}, swatch("lasting"), text.demands.lasting) : "",
    total > rows.length ? text.demands.other(total - rows.length) : "");
  if (single && pairs.size === rows.length && total === rows.length && sorted("to").length <= 40 && rows.length > 3) {
    const to = sorted("to");
    return [head, element("div", { class: "matrix-room" }, element("table", { class: "matrix" }, element("thead", {}, element("tr", {}, element("th", {}, text.demands.corner), ...to.map(name => element("th", { scope: "col" }, element("span", {}, name))))),
      element("tbody", {}, ...sorted("from").map(from => element("tr", {}, element("th", { scope: "row" }, from), ...to.map(name => { const one = pairs.get(`${from}|${name}`); return element("td", {}, one ? cell(one) : ""); })))))), legend];
  }
  const ordered = [...rows].sort((a, b) => b.lasting - a.lasting || value(b.recovered ?? "0") - value(a.recovered ?? "0") || b.volume - a.volume);
  return [head, table(text.tabs.demands, heads(text.demands.from, text.demands.to, number("th", metricName("recovery"))), ordered.slice(0, most).map(one => opens(leafKey(one.leaf) === chosen,
    element("td", {}, element("a", { href: link({ tab: "path", demand: leafKey(one.leaf) }) }, list(one.from))), element("td", {}, list(one.to)), number("td", said(one))))), legend];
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

export function nodesPanel({ moment, units, link, node, course, leaves }) {
  const { fib, updates } = moment;
  if (!node) {
    const nodes = [...moment.nodes].sort((a, b) => (a.delivered - a.offered) - (b.delivered - b.offered) || a.node.localeCompare(b.node, "en", { numeric: true }));
    return [table(text.tabs.nodes, heads(text.nodes.node, number("th", `${text.nodes.received}, ${units.rate ?? ""}`), number("th", text.nodes.offered), number("th", text.loss.lost)), nodes.slice(0, most).map(one => opens(false,
      element("td", {}, element("a", { href: link({ node: one.node }) }, one.node)), number("td", amount(one.delivered)), number("td", amount(one.offered)), number("td", one.offered > 0 ? percent(1 - one.delivered / one.offered) : "")))),
    ...course?.routes ? updated(updates, link, true) : []];
  }
  const back = element("a", { class: "up", href: link({ node: null }) }, `‹ ${text.nodes.all}`);
  if (!fib) return [back, element("h3", {}, node), note(text.nodes.unknown)];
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
    fib.total > fib.rows.length ? note(text.fib.first(fib.rows.length)) : "", ...updated(updates, link, false)];
}

function updated(updates, link, all) {
  if (!updates?.total) return [note(text.nodes.none)];
  return [element("h3", {}, text.nodes.updates), table(text.nodes.updates, heads(text.when.title, ...all ? [text.nodes.node] : [], text.fib.destination), updates.rows.map(one => opens(false,
    element("td", { class: "number" }, element("a", { href: link({ at: one.at }) }, time(exactNumber(one.at)))), ...all ? [element("td", {}, element("a", { href: link({ node: one.node, at: one.at }) }, one.node))] : [],
    element("td", {}, one.routes > one.to.length ? text.nodes.routes(one.routes) : list(one.to))))), updates.total > updates.rows.length ? note(text.fib.first(updates.rows.length)) : ""];
}

export function linksPanel({ moment, units, link, chosen, compute }) {
  if (!moment.loads) return [note(text.links.unknown), ...moment.loads_recorded ? [] : [button(text.links.compute, compute)]];
  const rows = moment.loads.flatMap(({ wire: [name, a, b], directions }) => directions.flatMap((one, i) => one && one[0] !== null ? [{ name, from: i ? b : a, to: i ? a : b, load: one[0], capacity: one[1], share: one[1] > 0 ? one[0] / one[1] : null }] : []))
    .filter(one => one.capacity > 0 || one.load > 0).sort((a, b) => (b.name === chosen) - (a.name === chosen) || (b.share ?? Infinity) - (a.share ?? Infinity) || a.name.localeCompare(b.name));
  return [table(text.tabs.links, heads(text.links.link, number("th", `${text.links.load}, ${units.rate ?? ""}`), number("th", text.links.capacity), number("th", text.links.utilization)), rows.slice(0, most).map(one => opens(one.name === chosen,
    element("td", {}, element("a", { href: link({ link: one.name === chosen ? null : one.name }), title: one.name }, text.flow(one.from, one.to))), number("td", amount(one.load)), number("td", amount(one.capacity)), number("td", one.share === null ? "" : percent(one.share))))),
  rows.length > most ? note(text.links.more(rows.length - most)) : ""];
}
