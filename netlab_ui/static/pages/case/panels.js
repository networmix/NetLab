// The parts beside the map: where traffic is lost, the demands, the path of one, the nodes with their FIBs, the links.
import { exactText } from "../../dom.js";
import { tupleKey } from "../../identity.js";
import { button, element } from "../../frame/controls.js";
import { opensRow, tip } from "../../frame/tips.js";
import { wireKey } from "../../map/network.js";
import { text as mapText } from "../../map/text.js";
import { metricName } from "../../metrics/metric.js";
import { greatest } from "../../metrics/reading.js";
import { percent, quantityText } from "../../quantity.js";
import { amount, time } from "../../metrics/values.js";
import { demandAddress, sameDemand } from "./demand.js";
import { causeLook, causeName, lookOf, swatch } from "./timeline.js";
import { addresses, tipOf } from "./names.js";
import { cableCard, linkCard, placeHead, wireAddress } from "./objects.js";
import { text } from "./text.js";

const most = 300;
const list = names => names.join(", ");
const join = parts => parts.flatMap((one, i) => i ? [", ", one] : [one]);
/** A demand by its ends, and by what tells it from the others between them. */
export const flowName = (one, names = addresses) => text.flow(list(one.from.map(names.node)), list(one.to.map(names.node)), one.label);
/** The demand of a path. It has one node at each end. */
export const flowOf = ({ from, to, label }) => ({ from: [from], to: [to], label });
const flowTip = (one, names, more) => tipOf(flowName(one), flowName(one, names), more);
const pairKey = ({ from, to }) => tupleKey([from, to]);
const demandLabel = ([name, part], sameName) => sameName || part !== 0 ? text.expansion(name, part) : name;
/** A short state or a count, with the reason of the state in its tooltip. */
export const note = (said, why = null) => element("p", { class: "note" }, why ? tip(element("span", {}, said), why) : said);
/** What an answer does not have: the short state, and in its tooltip why, as NetLab says it. */
export const missing = why => note(why.state, why.message);
const heads = (...names) => element("thead", {}, element("tr", {}, ...names.map(one => typeof one === "string" ? element("th", {}, one) : one)));
const number = (tag, ...inside) => element(tag, { class: "number" }, ...inside);
const table = (label, head, rows) => element("table", { class: "facts", "aria-label": label }, head, element("tbody", {}, ...rows));
/** A row that does the same as the link or the button in it. */
const opens = (on, ...cells) => opensRow(element("tr", { class: on ? "opens chosen" : "opens" }, ...cells));

/** Why a demand loses traffic. A reason without an amount is one of those that its record gives for all its parts. */
const whyOf = loss => Object.keys(loss).map(causeName).join(Object.values(loss).includes(null) ? text.loss.or : ", ");
/** The demand that a person has chosen, when it is not in the list of those that lose traffic. */
function chosenDemand(moment, units, names) {
  const demands = moment?.demands;
  const one = demands?.whole ?? demands?.chosen;
  if (!one || (!demands.whole && demands.rows.some(row => sameDemand(row.leaf, one.leaf)))) return [];
  return [demands.whole ? element("h3", {}, text.demands.together(one.name, one.count)) : element("h3", { title: flowTip(one, names, one.leaf[0]) }, flowName(one, names)), element("p", {}, one.lost > 0 ? text.loss.of(amount(one.delivered), amount(one.offered, units.rate), amount(one.lost)) : text.loss.whole(amount(one.offered, units.rate)))];
}
/** Whether some texts together hold all the words that are looked for. */
const has = (words, ...texts) => { const all = texts.join(" ").toLowerCase(); return words.every(one => all.includes(one)); };

/** A limit in words, where the answer has the name of its field. */
const limitName = ({ bound, text: said }) => said.replace(bound, text.limits.bounds[bound] ?? bound);
/** What the case has beside a limit. A rounded share that would read as the limit itself keeps its digits. */
function besideLimit({ bound, value, limit }) {
  if (!value) return null;
  const share = one => one.unit ? one.text : percent(one);
  const said = Array.isArray(value) ? joinedAmounts(value, one => one.text) :
    share(value) === percent(limit) ? value.text : share(value);
  return bound === "max_delay" ? text.limits.inTime(said) : said;
}
/** Read both endpoints of a range, or the exact amount of a single observation. */
const joinedAmounts = (value, format) => (Array.isArray(value) ? value : [value]).map(format).join(" to ");

/** Whether the case keeps the limits of its question, or a line for each broken one. */
export const verdictOf = ({ verdict, rows }) => verdict === "violated" ? rows.filter(one => one.broken).map(one => {
  const name = text.limits.bounds[one.bound] ?? one.bound;
  return text.limits.exceeded(name[0].toUpperCase() + name.slice(1), besideLimit(one), one.text.replace(one.bound, "").trim());
}) : [text.limits.held];

/** What the case has instead of a broken limit, and the demands that are late. */
export function limitsPanel({ limits, link, chosen, findLate, names = addresses }) {
  if (!limits) return [];
  const { rows } = limits, words = text.limits, said = one => {
    if (one.reason) return tip(element("span", {}, text.notCalculated), one.reason);
    const value = one.value && tip(
      element("span", { class: "limit-value" }, joinedAmounts(one.value, end => end.text)),
      joinedAmounts(one.value, end => exactText(end)),
    );
    if (!one.offered) return value ?? "";
    const bounded = Array.isArray(one.within);
    const within = bounded ? joinedAmounts(one.within, end => exactText(end, false)) : amount(one.within.approx);
    const offered = bounded ? exactText(one.offered) : amount(one.offered.approx, one.offered.unit);
    return [words.within(within, offered), ...value ? [", ", value] : []];
  };
  const late = rows.filter(one => one.late?.total);
  return [
    table(words.title, heads(words.limit, words.result, words.value), rows.map(one => element("tr", { class: one.broken ? "broken" : null }, element("td", {}, tip(element("span", {}, limitName(one)), exactText(one.limit))), element("td", { class: "limit-value" }, one.broken ? words.broken : words.kept), element("td", {}, ...[said(one)].flat())))),
    ...late.map(one => [limitName(one), one.late]).flatMap(([limit, { rows: found, total }]) => [element("h3", {}, words.late(limit)), table(words.late(limit), heads(text.loss.demand, number("th", `${words.offered}, ${found[0].offered.unit ?? ""}`), number("th", words.missing)), found.map(one =>
      opens(sameDemand(chosen, one.leaf), element("td", {}, element("a", { href: link(demandAddress(one.leaf)), title: flowTip(one, names, one.leaf[0]) }, flowName(one, names))), number("td", amount(one.offered.approx)), number("td", amount(one.late.approx))))),
      total > found.length ? note(text.loss.more(total - found.length)) : ""]),
    ...rows.some(one => one.can_find_late) ? [element("p", {}, button(words.find, findLate))] : [],
  ];
}

export function lossPanel({ moment, network, units, course, link, chosen, find, without, names = addresses }) {
  const { places, demands, reasons } = moment, said = (one, by) => one.node ? by.node(one.node) : text.flow(by.node(one.from), by.node(one.to));
  const name = one => said(one, names), title = one => tipOf(said(one, addresses), name(one));
  if (!demands) return [missing(moment.no_delivery_reason)];
  // The map can show the path of a demand that nobody has chosen.
  const own = chosen || demands.whole ? chosenDemand(moment, units, names) : [];
  if (!demands.total) return [...own, note(text.loss.none)];
  // An answer can be without the reasons, and a record without the network that has no failures.
  const { rows } = demands, known = rows.some(one => Object.keys(one.loss).length), whole = rows.some(one => one.healthy !== null), tab = course?.routes ? "path" : "loss";
  function placeLink(one) {
    if (one.node) return element("a", { href: link({ tab: "nodes", ...wireAddress(null), node: one.node }), title: title(one) }, name(one));
    const found = network?.wires.find(({ identity: [id, a, b] }) =>
      id === one.link && ((a === one.from && b === one.to) || (a === one.to && b === one.from)));
    return found ? element("a", { href: link({ tab: "links", ...wireAddress(found.identity) }), title: title(one) }, name(one)) : element("span", { title: title(one) }, name(one));
  }
  return [
    ...own, element("h3", {}, text.loss.places),
    ...reasons ? [element("p", {}, Object.entries(reasons).map(([why, rate]) => `${causeName(why)} ${amount(rate, units.rate)}`).join(", "))] : [],
    places === null ? missing(moment.no_places_reason) : table(text.loss.places, heads(text.loss.place, text.loss.cause, number("th", `${text.loss.lost}, ${units.rate ?? ""}`)), places.map(one =>
      opens(false, element("td", {}, placeLink(one)),
        element("td", {}, swatch(causeLook(one.cause)), causeName(one.cause)), number("td", amount(one.lost))))),
    element("h3", {}, text.loss.demands, units.rate ? `, ${units.rate}` : ""), find(demands.found, demands.total),
    rows.length ? table(text.loss.demands, heads(text.loss.demand, ...whole ? [number("th", without)] : [], number("th", text.loss.delivered), number("th", text.loss.lost), ...known ? [text.loss.cause] : []), rows.map(one => opens(sameDemand(chosen, one.leaf),
      element("td", {}, element("a", { href: link({ tab, ...demandAddress(one.leaf) }), title: flowTip(one, names, one.leaf[0]) }, flowName(one, names))), ...whole ? [number("td", one.healthy === null ? "" : amount(one.healthy))] : [], number("td", amount(one.delivered)),
      number("td", amount(one.lost)), ...known ? [element("td", {}, whyOf(one.loss))] : []))) : "",
    demands.found > rows.length ? element("p", { class: "note" }, `${text.loss.more(demands.found - rows.length)} `, element("a", { href: link({ all: 1 }) }, text.all)) : "",
  ];
}

const sentence = said => said[0].toUpperCase() + said.slice(1);
/** What keeps the traffic from growing further, in the words of NetLab, and the links between places that it names. */
export function limitPanel({ scale, moment, units, link, chosen = () => false, names = addresses }) {
  const { bottleneck } = scale, boundary = bottleneck?.boundary;
  if (!bottleneck) return [...chosenDemand(moment, units, names), scale.stop ? note(scale.stop.state, scale.stop.message) : note(sentence(scale.text))];
  const row = one => {
    const at = said => { const ref = one.refs?.find(({ id }) => id === said); return ref ? (ref.kind === "physical" ? names.place : names.node)(said) : said; };
    const on = one.wires.some(chosen), name = text.flow(at(one.from), at(one.to)), title = tipOf(text.flow(one.from, one.to), name);
    const choices = one.wires.map(wire => element("a", { href: link(wireAddress(chosen(wire) ? null : wire)), title: one.wires.length === 1 ? tipOf(text.flow(one.from, one.to), name, wire[0]) : wire[0] }, one.wires.length === 1 ? name : wire[0]));
    const cells = [element("td", {}, ...choices.length === 1 ? choices : [element("span", { title }, name), ...choices.map(choice => element("div", {}, choice))]),
      number("td", quantityText(one.load)), number("td", quantityText(one.capacity))];
    return choices.length === 1 ? opens(on, ...cells) : element("tr", { class: on ? "chosen" : null }, ...cells);
  };
  return [
    ...chosenDemand(moment, units, names), element("dl", { class: "object" }, ...bottleneck.facts.flatMap(({ label, value, message }) => [element("dt", {}, label), element("dd", {}, tip(element("span", {}, value), message))])),
    ...boundary ? [element("h3", {}, bottleneck.status === "established" ? text.scale.proof : text.scale.nearest), table(text.scale.links, heads(text.scale.between(boundary.corridor_count), number("th", `${text.links.load}, ${boundary.capacity.unit}`), number("th", text.links.capacity)), boundary.corridors.map(row)),
      boundary.corridor_count > boundary.corridors.length ? note(text.scale.more(boundary.corridor_count - boundary.corridors.length)) : ""] : [],
  ];
}

const shades = 5;
/** Why a demand has no recovery time though its route was lost: the loss stays, or this part ended before anybody knows. `lostTip` explains it. */
const stillLost = ({ lasting, unknown }) => lasting ? text.demands.lasting : unknown?.state ?? null;
const lostTip = ({ lasting, unknown }) => lasting ? null : unknown?.message;
const shortTime = value => value >= 10 ? String(Math.round(value)) : String(Number(value.toPrecision(2)));
/** When each demand had its route again: a cell for each pair of nodes, or a row for each demand when some have several nodes. */
export function demandsPanel({ course, units, link, chosen, find, words, names = addresses }) {
  if (!course) return [note(text.notSimulated)];
  if (!course.flows) return [element("h3", {}, metricName("recovery")), missing(course.no_delivery_reason)];
  const { rows, total, losing } = course.flows, late = Math.max(0, ...rows.map(one => one.recovery_time ?? 0));
  const said = one => stillLost(one) ?? (one.recovery_time === null ? one.volume > 0 ? text.demands.full : text.demands.none : time(one.recovery_time, units.time));
  const look = one => stillLost(one) ? "lasting" : one.recovery_time === null ? one.volume > 0 ? "full" : "" : `late-${Math.max(1, Math.ceil(one.recovery_time / late * shades))}`;
  const cell = one => element("a", { class: `cell ${look(one)}`, href: link({ tab: "path", ...demandAddress(one.leaf) }), "aria-current": sameDemand(one.leaf, chosen) ? "true" : null, title: [`${flowName(one, names)}: ${said(one)}`, flowTip(one, names)].filter(Boolean).join("\n"), "aria-label": `${flowName(one, names)}: ${said(one)}` }, stillLost(one) || one.recovery_time === null ? "" : element("span", { "aria-hidden": "true" }, shortTime(one.recovery_time)));
  const single = rows.every(one => one.from.length === 1 && one.to.length === 1), pairs = Map.groupBy(rows, pairKey);
  const sorted = key => [...new Set(rows.map(one => one[key][0]))].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  const head = element("h3", {}, metricName("recovery"), units.time ? `, ${units.time}` : "");
  const legend = element("p", { class: "key" }, element("span", {}, swatch("cell"), text.demands.none), late ? element("span", {}, swatch(`late-${shades}`), greatest(time(late, units.time), late)) : "", ...[...new Map(rows.filter(stillLost).map(one => [stillLost(one), lostTip(one)]))].map(([words, why]) => tip(element("span", {}, swatch("lasting"), words), why)), rows.some(one => look(one) === "full") ? element("span", {}, swatch("full"), text.demands.full) : "",
    // Of a great many demands only those that lose traffic are listed.
    total > rows.length ? `${text.demands.other(total - losing)}${losing > rows.length ? `, ${text.loss.more(losing - rows.length)}` : ""}` : "");
  if (!words.length && single && pairs.size === rows.length && total === rows.length && sorted("to").length <= 40 && rows.length > 3) {
    const to = sorted("to");
    const matrix = element("table", { class: "matrix" }, element("thead", {}, element("tr", {}, element("th", {}, text.demands.corner), ...to.map(name => element("th", { scope: "col" }, element("span", {}, names.show(name)))))),
      element("tbody", {}, ...sorted("from").map(from => element("tr", {}, element("th", { scope: "row" }, names.show(from)), ...to.map(name => { const one = pairs.get(tupleKey([[from], [name]]))?.[0]; return element("td", {}, one ? cell(one) : ""); })))));
    matrix.style.setProperty("--columns", to.length);
    return [head, find(rows.length, rows.length), element("div", { class: "matrix-room" }, matrix), legend];
  }
  const ordered = rows.filter(one => has(words, one.leaf[0], ...[...one.from, ...one.to].flatMap(names.words)));
  return [head, find(ordered.length, rows.length), table(text.tabs.demands, heads(text.demands.from, text.demands.to, number("th", metricName("recovery"))), ordered.slice(0, most).map(one => opens(sameDemand(one.leaf, chosen),
    element("td", {}, element("a", { href: link({ tab: "path", ...demandAddress(one.leaf) }), title: flowTip(one, names, one.leaf[0]) }, list(one.from.map(names.node)))), element("td", {}, ...join(one.to.map(names.show)), one.label ? ` (${one.label})` : ""), number("td", said(one))))), ordered.length > most ? note(text.loss.more(ordered.length - most)) : "", legend];
}

/** The nodes of a path. */
function way(nodes, outcome, names) {
  const end = text.path.ends[outcome] ? `, ${text.path.ends[outcome]}` : "", called = nodes.map(names.node).join(" → ");
  return element("span", { title: tipOf(nodes.join(" → "), called) }, called, end);
}

export function pathPanel({ course, moment, units, link, now, clock, update, names = addresses }) {
  if (moment.no_routes_reason) return [missing(moment.no_routes_reason)];
  if (!moment.path) return [note(text.path.none)];
  const { path, paths } = moment;
  const flow = course.flows?.rows.find(one => sameDemand(one.leaf, path.leaf));
  return [
    element("h3", { title: flowTip(flowOf(path), names, path.leaf[0]) }, flowName(flowOf(path), names)),
    flow?.recovered ? element("p", {}, metricName("recovery"), ` ${time(flow.recovery_time, units.time)}`) : flow && stillLost(flow) ? element("p", {}, tip(element("span", {}, stillLost(flow)), lostTip(flow))) : "",
    table(text.path.ways, heads(text.path.ways, number("th", text.path.share)), path.ways.map(one => element("tr", {}, element("td", {}, way(one.nodes, one.outcome, names)), number("td", percent(one.share))))),
    path.ways_total > path.ways.length ? note(text.path.more(path.ways_total - path.ways.length)) : "",
    update?.steps.length ? table(text.path.step, heads(text.path.step, text.path.node, number("th", units.time ?? "")), update.steps.map(step => element("tr", {}, element("td", { title: text.stepHelp[step.kind]?.join(" ") }, swatch(lookOf[step.kind]), text.steps[step.kind] ?? step.kind, text.parameters[step.kind] ? element("code", {}, text.parameters[step.kind]) : ""),
      element("td", {}, ...[step.node ? names.show(step.node) : text.looks.controller, step.to && names.show(step.to)].filter(Boolean).flatMap((one, i) => i ? [" → ", one] : [one])), number("td", time(step.duration))))) : "",
    paths ? table(text.path.changes, heads(text.when.title, text.path.changes), paths.map(one => opens(one.at === now, element("td", { class: "number" }, element("a", { href: link({ at: one.at }) }, clock(one.at))),
      element("td", {}, way(one.nodes, one.outcome, names), one.ways > 1 ? element("small", {}, ` ${text.path.more(one.ways - 1)}`) : "")))) : "",
  ];
}

export function nodesPanel({ clock, when, fib: tables = false, moment, units, link, node, collection, course, find, words, names: called = addresses }) {
  if (!moment) return collection ? placeHead({ link, ...collection, names: called }) : [];
  const { fib, updates } = moment, routes = Boolean(course?.routes);
  // The changes of the forwarding tables, and the nodes that have one.
  if (tables && !node) return [...collection ? placeHead({ link, ...collection, names: called }) : [], ...updated(updates, link, clock, true, called), ...tablesOf()];
  if (!node || routes && !tables) {
    // Every node is here for its forwarding table, also when no traffic ends at it.
    const received = new Map((moment.nodes ?? []).map(one => [one.node, one])), rank = one => received.get(one)?.loss_rank ?? received.size;
    const { names, total } = listedNodes(), nodes = [...names].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b, "en", { numeric: true })), counted = received.size > 0;
    return [...collection ? placeHead({ link, ...collection, names: called }) : [], element("h3", {}, text.nodes.title), counted ? "" : moment.nodes === null ? missing(moment.no_delivery_reason) : note(text.nodes.several, text.nodes.severalTip), find(nodes.length, total),
      table(text.tabs.nodes, heads(text.nodes.node, ...counted ? [number("th", `${text.nodes.received}, ${units.rate ?? ""}`), number("th", text.nodes.offered), number("th", text.loss.lost)] : []), nodes.slice(0, most).map(name => {
        const one = received.get(name);
        return opens(name === node, element("td", {}, element("a", { href: link({ tab: routes ? "fib" : "nodes", node: name }) }, called.show(name))),
          ...counted ? [element("td", { class: one?.loss_share > 0 ? "number losing" : "number" }, one ? amount(one.delivered) : ""), number("td", one ? amount(one.offered) : ""), number("td", one && one.loss_share !== null ? percent(one.loss_share) : "")] : []);
      })), nodes.length > most ? note(text.nodes.more(nodes.length - most)) : ""];
  }
  function listedNodes() {
    return collection ? { names: collection.nodes.filter(one => has(words, ...called.words(one))), total: collection.nodes.length } : moment.node_list;
  }
  function tablesOf() {
    const { names, total } = listedNodes(), nodes = [...names].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
    return [element("h3", {}, text.fib.title), find(nodes.length, total), element("p", { class: "names" }, ...nodes.slice(0, most).map(name => element("a", { href: link({ node: name }) }, called.show(name)))),
      nodes.length > most ? note(text.nodes.more(nodes.length - most)) : ""];
  }
  const back = element("a", { class: "up", href: link({ node: null }) }, `‹ ${text.nodes.all}`);
  const own = loadsOf(moment).filter(one => one.from === node || one.to === node), links = own.length ? [element("h3", {}, text.nodes.of(called.node(node))), loadsTable(text.nodes.of(called.node(node)), own, units, link, called)] : [];
  if (!fib) return [back, element("h3", {}, called.show(node)), element("h3", {}, text.fib.title), missing(moment.no_routes_reason), ...links];
  const hop = one => element("a", { href: link({ node: one.to }) }, called.show(one.to));
  const plain = hops => hopsOf(hops, called);
  const ways = row => row.tunnels.length ? row.tunnels.map(one => element("div", {}, `${text.fib.tunnel} `, element("small", {}, list(one.links)))) : row.hops.length ? join(row.hops.map(hop)) : row.local ? [text.fib.local] : [element("strong", {}, text.fib.noRoute)];
  const toDemand = (leaf, label) => element("a", { href: link({ ...demandAddress(leaf), tab: "path" }), title: leaf[0] }, label);
  /** A route is of a destination and not of a demand, so nothing here comes from the path that is chosen. */
  function destination({ to, mesh }) {
    const own = mesh ? element("small", {}, ` ${mesh}`) : "";
    const choices = Object.hasOwn(fib.demands, to) ? fib.demands[to] : null;
    if (!choices) return [called.show(to), own];
    const { leaves, total } = choices;
    if (total === 1) return [toDemand(leaves[0], called.show(to)), own];
    const names = Map.groupBy(leaves, ([name]) => name);
    return [called.show(to), own, element("details", {}, element("summary", {}, text.path.choose),
      ...leaves.map(leaf => element("div", {}, toDemand(leaf, demandLabel(leaf, names.get(leaf[0]).length > 1)))),
      total > leaves.length ? note(text.fib.more(total - leaves.length)) : "")];
  }
  return [back, element("h3", {}, called.show(node)), note([fib.asn === null ? null : text.fib.as(fib.asn), when, fib.changed ? text.fib.changed(fib.changed, fib.total) : text.fib.routes(fib.total)].filter(Boolean).join(", ")),
    table(text.fib.title, heads(text.fib.destination, text.fib.next, text.fib.protocol, number("th", text.fib.update)), fib.rows.map(row => {
      return element("tr", { class: row.was ? "changed" : null }, element("td", {}, ...destination(row)),
        element("td", {}, ...ways(row), row.was ? element("small", { class: "was" }, text.fib.was(plain(row.was))) : ""), element("td", {}, row.local ? "" : text.fib.protocols[row.protocol] ?? row.protocol ?? ""),
        number("td", row.next ? element("a", { href: link({ at: row.next }) }, clock(row.next)) : ""));
    })),
    fib.total > fib.rows.length ? note(text.fib.first(fib.rows.length)) : "", ...updated(updates, link, clock, false, called), ...links];
}

/** The next hops of a route in one line. */
const hopsOf = ({ local, hops, tunnels }, names) => list([...hops.map(one => names.node(one.to)), ...tunnels.map(one => `${text.fib.tunnel} ${list(one.links)}`)]) || (local ? text.fib.local : text.fib.noRoute);

function updated(updates, link, clock, all, names) {
  if (!updates?.total) return [note(text.nodes.none)];
  return [element("h3", {}, text.nodes.updates), table(text.nodes.updates, heads(text.when.title, ...all ? [text.nodes.node] : [], text.fib.next, text.fib.destination), updates.rows.flatMap(one => one.changes.map(({ was, now, to, routes }) => opens(false,
    element("td", { class: "number" }, element("a", { href: link({ at: one.at }) }, clock(one.at))), ...all ? [element("td", {}, element("a", { href: link({ node: one.node, at: one.at }) }, names.show(one.node)))] : [],
    element("td", {}, [...new Set([hopsOf(was, names), hopsOf(now, names)])].join(" → ")),
    element("td", {}, ...routes > to.length ? [text.nodes.routes(routes)] : join(to.map(names.show))))))), updates.total > updates.rows.length ? note(text.fib.first(updates.rows.length)) : ""];
}

/** The directions of the links that carry traffic or could, the fullest first. */
const loadsOf = moment => (moment.loads ?? []).flatMap(({ wire, directions, utilization, label = wire[0] }) => {
  const [name, a, b] = wire;
  return directions.flatMap((one, i) => one && one[0] !== null ? [{ name, label, wire, from: i ? b : a, to: i ? a : b, load: one[0], capacity: one[1], ...utilization[i] }] : []);
})
  .filter(one => one.capacity > 0 || one.load > 0).sort((a, b) => a.rank - b.rank || a.name.localeCompare(b.name));
function loadsTable(label, rows, units, link, names, chosen = () => false, all = rows) {
  const pairs = Map.groupBy(all, pairKey);
  return table(label, heads(text.links.link, number("th", `${text.links.load}, ${units.rate ?? ""}`), number("th", text.links.capacity), number("th", text.links.utilization)), rows.map(one => opens(chosen(one.wire),
    element("td", {}, element("a", { href: link({ tab: "links", ...wireAddress(chosen(one.wire) ? null : one.wire) }), title: flowTip({ from: [one.from], to: [one.to] }, names, one.label) }, text.flow(names.node(one.from), names.node(one.to))),
      pairs.get(pairKey(one)).length > 1 ? element("small", {}, ` · ${one.label}`) : ""),
    number("td", amount(one.load)), number("td", amount(one.capacity)), number("td", one.share === null ? "" : percent(one.share)))));
}

export function linksPanel({ moment, network, units, link, chosen, wire, wireGroup, cable, either, compute, find, words, inventory, detailError, names = addresses }) {
  const down = moment?.down;
  if (cable && network) return cableCard({ network, down, either, link, name: cable, names });
  const between = ([, a, b]) => text.between(names.node(a), names.node(b)), title = wire => tipOf(text.between(wire[1], wire[2]), between(wire));
  const wires = down?.wires ?? [], ends = ([, a, b]) => [...names.words(a), ...names.words(b)], failed = wires.filter(one => has(words, one[0], ...ends(one))), placed = moment?.placement_loads, all = moment ? loadsOf(placed ?? moment) : [], known = all.filter(one => has(words, one.name, ...ends(one.wire)) || has(words, one.label));
  const rows = [...known.filter(one => chosen(one.wire)), ...known.filter(one => !chosen(one.wire))];
  const failedKeys = wireGroup ? new Set(wires.map(wireKey)) : null;
  const failedInGroup = wireGroup?.filter(wire => failedKeys.has(wireKey(wire))).length;
  const partial = failedInGroup > 0 && failedInGroup < wireGroup.length;
  const loads = label => [loadsTable(label, rows.slice(0, most), units, link, names, chosen, all), rows.length > most ? note(text.links.more(rows.length - most)) : ""];
  return [
    ...wire ? linkCard({ network, down, link, wire, names }) : [],
    ...detailError ? [note(...detailError)] : [],
    ...wireGroup ? [element("h3", {}, text.objects.links(wireGroup.length)), partial ? note(mapText.someFailed(failedInGroup, wireGroup.length)) : "",
      element("ul", {}, ...wireGroup.map(wire =>
      element("li", {}, element("a", { href: link({ tab: "links", ...wireAddress(wire) }) }, wire[0]), " · ", element("span", { title: title(wire) }, between(wire)))))] : [],
    find(inventory?.matched ?? failed.length + rows.length, inventory?.total ?? wires.length + all.length),
    ...failed.length ? [element("h3", {}, text.links.failed(failed.length)), table(text.links.failed(failed.length), "", failed.slice(0, most).map(wire => {
      const [name] = wire;
      return opens(chosen(wire), element("td", {}, element("a", { href: link({ tab: "links", ...wireAddress(chosen(wire) ? null : wire) }), title: title(wire) }, between(wire))), element("td", {}, name));
    })), failed.length > most ? note(text.links.others(failed.length - most)) : "", element("h3", {}, text.links.load)] : [],
    ...!moment ? [] : moment.loads ? loads(text.tabs.links)
      : [...moment.can_compute_loads ? [button(text.links.compute, compute)] : [...failed.length ? [] : [element("h3", {}, text.links.load)], missing(moment.no_loads_reason)],
        ...placed ? [element("h3", {}, text.links.settled), note(text.links.source(placed.question), text.links.sourceTip), ...placed.loads ? loads(text.links.settled) : [placed.no_loads_reason ? missing(placed.no_loads_reason) : button(text.links.show, compute)]] : []],
    ...inventory ? [
      element("h3", {}, text.links.inventory(inventory.matched)),
      table(text.links.inventory(inventory.matched), heads(text.links.link, text.links.from, text.links.to,
        number("th", [text.links.capacity, inventory.unit].filter(Boolean).join(", "))),
      inventory.rows.map(([name, a, b, forward, reverse, label]) => {
        const wire = [name, a, b], selected = chosen(wire);
        return opens(selected, element("td", {}, element("a", { href: link(wireAddress(selected ? null : wire)) }, label)), element("td", {}, names.show(a)), element("td", {}, names.show(b)),
          number("td", forward === reverse ? amount(forward) : `${amount(forward)} / ${amount(reverse)}`));
      })),
      inventory.previous === null ? "" : element("a", { href: link({ link_offset: inventory.previous || null }) }, text.links.previous),
      inventory.next === null ? "" : element("a", { href: link({ link_offset: inventory.next }) }, text.links.next),
    ] : [],
  ];
}
