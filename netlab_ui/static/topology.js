import { element, svgElement } from "./dom.js";

const columnGap = 168;
const stripGap = 108;
const rowGap = 74;
const margin = 52;
const partGap = rowGap + 2 * margin / 3;

function wireKey({ from, to }) {
  return JSON.stringify(from < to ? [from, to] : [to, from]);
}

function bundleEdges(edges) {
  const bundles = new Map();
  for (const edge of edges) {
    const key = wireKey(edge);
    if (!bundles.has(key)) bundles.set(key, []);
    bundles.get(key).push(edge);
  }
  return bundles;
}

function edgeCurves(bundles, positions, bypasses, focused) {
  const curves = new Map();
  let crowdedBundles = false;
  for (const bundle of bundles.values()) {
    if (bundle.length >= 4) crowdedBundles = true;
    bundle.forEach(({ id, from, to }, index) => {
      const a = positions.get(from);
      const b = positions.get(to);
      const lane = index - (bundle.length - 1) / 2;
      if (from === to) {
        const rise = 42 + index * 16;
        curves.set(id, [a, [a[0] - rise, a[1] - rise], [a[0] + rise, a[1] - rise], a]);
        return;
      }
      const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
      const length = Math.hypot(dx, dy);
      const gap = focused ? Math.min(28, 144 / Math.max(1, bundle.length - 1)) : 28;
      const bend = lane * (from < to ? 1 : -1) * gap;
      const offsetX = -dy / length * bend;
      const lower = bypasses.has(id) ? Math.max(a[1], b[1]) + 35 + 12 * index : null;
      const offsetY = dx / length * bend;
      curves.set(id, [
        a,
        [a[0] + dx / 3 + offsetX, lower ?? a[1] + dy / 3 + offsetY],
        [b[0] - dx / 3 + offsetX, lower ?? b[1] - dy / 3 + offsetY],
        b,
      ]);
    });
  }
  return { curves, crowdedBundles };
}

// Keep the declared route segments aligned even when a separate carrier shortens the drawing graph.
function drawingBackbone(edges) {
  const segments = edges.filter(edge => edge.segment);
  if (!segments.length) return { rankEdges: edges, bypasses: new Set() };
  const parents = new Map();
  function root(id) {
    if (!parents.has(id)) parents.set(id, id);
    let at = id;
    while (parents.get(at) !== at) at = parents.get(at);
    while (id !== at) {
      const next = parents.get(id);
      parents.set(id, at);
      id = next;
    }
    return at;
  }
  for (const { from, to } of segments) parents.set(root(from), root(to));
  const bypasses = new Set();
  for (const { id, from, to, segment } of edges) {
    if (segment) continue;
    const left = root(from);
    const right = root(to);
    if (left === right && from !== to) bypasses.add(id);
    else parents.set(left, right);
  }
  return { rankEdges: edges.filter(edge => !bypasses.has(edge.id)), bypasses };
}

// Without any declared tier, a component whose nodes all have one of these roles, and not all the same one,
// is drawn in this order.
const closRoles = ["superspine", "spine", "leaf"];

// Columns from declarations, top first: tiers when every node has one, Clos roles when no node has a tier.
// Present levels only, so tiers 1 and 3 are adjacent; a column keeps the model order. Otherwise null.
// Tiers from 2^53 arrive as decimal strings, so levels compare as BigInt.
function declaredColumns(members) {
  const roles = new Set(members.map(node => node.role));
  const level = members.every(node => node.tier != null) ? node => BigInt(node.tier)
    : roles.size > 1 && members.every(node => node.tier == null && closRoles.includes(node.role))
      ? node => BigInt(closRoles.indexOf(node.role)) : null;
  if (!level) return null;
  const columns = new Map();
  for (const node of members) {
    const key = level(node);
    if (!columns.has(key)) columns.set(key, []);
    columns.get(key).push(node.id);
  }
  return [...columns.keys()].sort((a, b) => a < b ? -1 : a > b ? 1 : 0).map(key => columns.get(key));
}

// strip is the step between the strips of one declared tier.
export function layoutTopology(nodes, edges, start = null, aspect = 2, focused = false, strip = stripGap) {
  const order = new Map(nodes.map((node, index) => [node.id, index]));
  const { rankEdges, bypasses } = drawingBackbone(edges);
  const neighbours = new Map(nodes.map(({ id }) => [id, new Set()]));
  for (const { from, to } of rankEdges) {
    neighbours.get(from).add(to);
    neighbours.get(to).add(from);
  }
  // Parallel wires, loops and bypasses are drawn bent, so index counting does not apply to their parts.
  const bundles = bundleEdges(edges);
  const bent = new Set();
  for (const bundle of bundles.values()) {
    for (const { id, from, to } of bundle) {
      if (bundle.length > 1 || from === to || bypasses.has(id)) bent.add(from).add(to);
    }
  }
  const roots = neighbours.has(start) ? [start, ...neighbours.keys()] : neighbours.keys();
  const positions = new Map();
  const visited = new Set();
  const parts = [];
  for (const root of roots) {
    if (visited.has(root)) continue;
    const columns = [];
    const queue = [[root, 0]];
    visited.add(root);
    for (let cursor = 0; cursor < queue.length; cursor++) {
      const [id, rank] = queue[cursor];
      (columns[rank] ??= []).push(id);
      for (const next of neighbours.get(id)) {
        if (visited.has(next)) continue;
        visited.add(next);
        queue.push([next, rank + 1]);
      }
    }
    const declared = declaredColumns(queue.map(([id]) => id).sort((a, b) => order.get(a) - order.get(b))
      .map(id => nodes[order.get(id)]));
    const ranks = declared ?? columns;
    const largest = ranks.reduce((count, column) => Math.max(count, column.length), 1);
    // Wide ranks use several strips so fitting a fabric does not shrink every wire to a sliver. A declared rank
    // of up to 16 stays one column: with the node floor in paint, 16 rows still give 8 px nodes on a 236 px canvas.
    const rows = declared ? Math.min(largest, 16) : largest <= 12 ? largest
      : Math.max(4, Math.ceil(Math.sqrt(largest * columnGap / (rowGap * aspect))));
    // Declared columns keep the model order, so identical planes and both forms of a model draw alike.
    const straight = !declared && largest <= rows && !queue.some(([id]) => bent.has(id));
    const step = declared ? strip : stripGap;
    let left = margin;
    for (const column of straight ? orderRanks(columns, neighbours) : ranks) {
      const strips = Math.ceil(column.length / rows);
      const stripRows = Math.ceil(column.length / strips);
      for (let index = 0; index < strips; index++) {
        const members = column.slice(index * stripRows, (index + 1) * stripRows);
        const offset = (rows - members.length) * rowGap / 2;
        members.forEach((id, row) =>
          positions.set(id, [left + index * step, margin + offset + row * rowGap]));
      }
      left += columnGap + (strips - 1) * step;
    }
    parts.push(queue.map(([id]) => id));
  }
  if (parts.length > 1) {
    packParts(parts, positions, edgeCurves(bundles, positions, bypasses, focused).curves, edges, aspect);
  }
  return { positions, ...edgeCurves(bundles, positions, bypasses, focused) };
}

// With one strip per rank and straight wires, two wires between the same adjacent ranks cross when their ends
// are in opposite order, and a wire inside a rank passes every centre between its ends.
function orderCost(columns, neighbours) {
  const at = new Map(columns.flatMap((column, rank) => column.map((id, index) => [id, [rank, index]])));
  const spans = columns.map(() => []);
  let through = 0;
  for (const [id, [rank, index]] of at) {
    for (const next of neighbours.get(id)) {
      const [nextRank, nextIndex] = at.get(next);
      if (nextRank === rank + 1) spans[rank].push([index, nextIndex]);
      else if (nextRank === rank && nextIndex > index) through += nextIndex - index - 1;
    }
  }
  let crossings = 0;
  for (const pairs of spans) {
    for (let i = 0; i < pairs.length; i++) {
      for (let j = i + 1; j < pairs.length; j++) {
        if ((pairs[i][0] - pairs[j][0]) * (pairs[i][1] - pairs[j][1]) < 0) crossings++;
      }
    }
  }
  return { through, crossings };
}

// One pass sorts each rank by the mean index of its neighbours in the rank before it (step 1) or after it (step -1).
function sweepRanks(columns, neighbours, step) {
  const result = columns.map(column => [...column]);
  for (let rank = step > 0 ? 1 : columns.length - 2; rank >= 0 && rank < columns.length; rank += step) {
    const index = new Map(result[rank - step].map((id, at) => [id, at]));
    const mean = new Map();
    for (const id of result[rank]) {
      const near = [...neighbours.get(id)].filter(next => index.has(next));
      if (near.length) mean.set(id, near.reduce((sum, next) => sum + index.get(next), 0) / near.length);
    }
    // Nodes without neighbours there keep their places; a stable sort keeps the order of equal means.
    const moving = result[rank].filter(id => mean.has(id)).sort((a, b) => mean.get(a) - mean.get(b));
    let next = 0;
    result[rank] = result[rank].map(id => mean.has(id) ? moving[next++] : id);
  }
  return result;
}

// Keep the first order with the fewest crossings among those that pass no more foreign centres than the start.
function orderRanks(columns, neighbours) {
  const start = orderCost(columns, neighbours);
  const down = sweepRanks(columns, neighbours, 1);
  let best = columns, fewest = start.crossings;
  for (const candidate of [down, sweepRanks(columns, neighbours, -1), sweepRanks(down, neighbours, -1)]) {
    const { through, crossings } = orderCost(candidate, neighbours);
    if (through <= start.through && crossings < fewest) [best, fewest] = [candidate, crossings];
  }
  return best;
}

// Unconnected parts move whole into rows, so a fit is not limited by one tall column.
function packParts(parts, positions, curves, edges, aspect) {
  const partOf = new Map(parts.flatMap((ids, index) => ids.map(id => [id, index])));
  const points = parts.map(ids => ids.map(id => positions.get(id)));
  for (const { id, from } of edges) points[partOf.get(from)].push(...curves.get(id));
  const boxes = points.map(bounds);
  const widths = boxes.map(({ left, right }) => right - left);
  function arrange(limit) {
    const slots = [];
    let x = 0, y = 0, rowHeight = 0, width = 0;
    boxes.forEach(({ top, bottom }, index) => {
      if (x > 0 && x + widths[index] > limit + 1e-6) {
        y += rowHeight + partGap;
        x = rowHeight = 0;
      }
      slots.push([x, y]);
      width = Math.max(width, x + widths[index]);
      rowHeight = Math.max(rowHeight, bottom - top);
      x += widths[index] + partGap;
    });
    return { slots, width, height: y + rowHeight };
  }
  // The fit of the plan; width plus height bounds the projection, which must not grow past the column.
  const fit = ({ width, height }) => Math.min(aspect / Math.max(1, width), 1 / Math.max(1, height));
  const column = arrange(0);
  const total = widths.reduce((sum, width) => sum + width, (parts.length - 1) * partGap);
  let best = column;
  for (let rows = Math.min(parts.length - 1, Math.ceil(2 * Math.sqrt(parts.length))); rows >= 1; rows--) {
    const next = arrange(total / rows);
    if (next.width + next.height <= column.width + column.height && fit(next) > fit(best)) best = next;
  }
  parts.forEach((ids, index) => {
    const dx = boxes[0].left + best.slots[index][0] - boxes[index].left;
    const dy = boxes[0].top + best.slots[index][1] - boxes[index].top;
    for (const id of ids) {
      const [x, y] = positions.get(id);
      positions.set(id, [x + dx, y + dy]);
    }
  });
}

function interpolate(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

function splitCurve([a, b, c, d], t) {
  const e = interpolate(a, b, t);
  const f = interpolate(b, c, t);
  const g = interpolate(c, d, t);
  const h = interpolate(e, f, t);
  const i = interpolate(f, g, t);
  const j = interpolate(h, i, t);
  return [[a, e, h, j], [j, i, g, d]];
}

function pathData([start, ...rest]) {
  return `M ${start.join(" ")} C ${rest.map(point => point.join(" ")).join(" ")}`;
}

export function clipWire(curve, cuts) {
  let remaining = curve;
  let previous = 0;
  const paths = [];
  const crosses = [];
  for (const cut of cuts) {
    const point = splitCurve(curve, cut)[1][0];
    const left = splitCurve(curve, cut - .026)[1][0];
    const right = splitCurve(curve, cut + .026)[1][0];
    const relativeStart = (cut - .026 - previous) / (1 - previous);
    const relativeEnd = (cut + .026 - previous) / (1 - previous);
    paths.push(splitCurve(remaining, relativeStart)[0]);
    remaining = splitCurve(remaining, relativeEnd)[1];
    previous = cut + .026;
    crosses.push({ point, left, right });
  }
  return { paths: [...paths, remaining], crosses };
}

function drawCut({ point: [x, y], left, right }) {
  const direction = Math.atan2(right[1] - left[1], right[0] - left[0]);
  return svgElement("path", {
    class: "topology-cut",
    d: "M -3.2 -3.2 L 3.2 3.2 M -3.2 3.2 L 3.2 -3.2",
    transform: `translate(${x} ${y}) rotate(${direction * 180 / Math.PI})`,
  });
}

export function shortLabel(text, limit) {
  const characters = Array.from(text);
  if (characters.length <= limit) return text;
  const left = Math.ceil((limit - 1) / 2);
  return `${characters.slice(0, left).join("")}…${characters.slice(-(limit - 1 - left)).join("")}`;
}

export function wireCaptions(edges, limit = 28, bundles = bundleEdges(edges)) {
  const suffixes = new Map();
  for (const bundle of bundles.values()) {
    if (bundle.length < 2) continue;
    const siblings = new Map();
    for (const edge of bundle) {
      const address = edge.address ?? edge.label;
      if (address.length <= limit) continue;
      const tail = /([^\p{L}\p{N}])[\p{L}\p{N}]{1,10}$/u.exec(address);
      if (!tail || tail.index < limit / 2) continue;
      const prefix = address.slice(0, tail.index + tail[1].length);
      if (!siblings.has(prefix)) siblings.set(prefix, []);
      siblings.get(prefix).push([edge, tail[0]]);
    }
    for (const group of siblings.values()) {
      if (group.length > 1 && new Set(group.map(([, tail]) => tail)).size === group.length) {
        for (const [edge, tail] of group) suffixes.set(edge.id, tail);
      }
    }
  }
  const preferred = edges.map(({ id, address, label, endpoints }) => {
    const shortened = shortLabel(label, limit);
    const ends = endpoints?.join(" ↔ ");
    if (suffixes.has(id)) return suffixes.get(id);
    if (shortened === label) return label;
    return ends && shortLabel(ends, limit) === ends ? ends : shortLabel(address ?? label, limit);
  });
  const reserved = new Set(preferred);
  const used = new Set();
  return preferred.map(text => {
    let caption = text;
    for (let index = 2; used.has(caption) || caption !== text && reserved.has(caption); index++) {
      const suffix = ` · ${index}`;
      caption = shortLabel(text, limit - suffix.length) + suffix;
    }
    used.add(caption);
    return caption;
  });
}

const separator = /^[/\-_.\s]$/u;

function commonCount(lists) {
  let count = 0;
  while (count < lists[0].length && lists.every(list => list[count] === lists[0][count])) count++;
  return count;
}

function wordStart(tokens, index) {
  while (index > 0 && !separator.test(tokens[index - 1])) index--;
  return index;
}

// Drops whole words that all long names of one layer share and keeps the first differing word and
// the last path level; a name whose short form is not unique keeps its full text.
export function nodeCaptions(names, limit = 28) {
  const tokens = new Map(names.filter(name => Array.from(name).length > limit)
    .map(name => [name, name.match(/[/\-_.\s]|[^/\-_.\s]+/gu)]));
  const lists = [...tokens.values()];
  if (lists.length < 2) return names.map(name => shortLabel(name, limit));
  const shortest = Math.min(...lists.map(list => list.length));
  const differs = commonCount(lists);
  let head = wordStart(lists[0], Math.min(differs, shortest - 1));
  if (head && Array.from(lists[0][head]).length < 2) head = wordStart(lists[0], head - 1);
  let tail = Math.min(commonCount(lists.map(list => list.slice().reverse())), shortest - head - 1);
  while (tail > 0 && !separator.test(lists[0].at(-tail))) tail--;
  if (tail && Array.from(lists[0].at(-tail - 1)).length < 2) tail = 0;
  const shown = names.map(name => {
    if (!tokens.has(name)) return name;
    const list = tokens.get(name);
    let caption = `${head ? "…" : ""}${list.slice(head, list.length - tail).join("")}${tail ? "…" : ""}`;
    const end = Math.max(head, differs) + 1, last = list.lastIndexOf("/");
    if (Array.from(caption).length > limit && last >= end) {
      caption = `${head ? "…" : ""}${list.slice(head, end).join("")}${last > end ? "…" : ""}/${
        list.slice(last + 1).join("")}`;
    }
    return Array.from(caption).length > limit ? shortLabel(name, limit) : caption;
  });
  const seen = new Map();
  for (const caption of shown) seen.set(caption, (seen.get(caption) ?? 0) + 1);
  return shown.map((caption, index) => seen.get(caption) > 1 ? names[index] : caption);
}

function labelAt([x, y], text, isWire, display) {
  const label = svgElement("text", {
    x, y,
    class: isWire ? "topology-label topology-wire-label" : "topology-label topology-node-label",
  }, display);
  if (display !== text) label.append(svgElement("title", {}, text));
  return label;
}

function drawWire(edge, curve, focused, caption) {
  const { paths, crosses } = clipWire(curve, edge.cuts ?? []);
  const [x, y] = splitCurve(curve, .5)[1][0];
  const wire = svgElement("g", { class: "topology-object", "data-tone": edge.tone });
  if (edge.expanded || focused || caption !== edge.label) wire.append(svgElement("title", {}, edge.label));
  wire.append(svgElement("path", { class: "topology-hit", d: pathData(curve) }));
  for (const segment of paths) {
    wire.append(svgElement("path", { class: "topology-wire", d: pathData(segment) }));
  }
  for (const cross of crosses) wire.append(drawCut(cross));
  const arrowPoints = [];
  for (const { position, reversed } of edge.arrows ?? []) {
    const [before, after] = splitCurve(curve, position);
    const [ax, ay] = after[0];
    arrowPoints.push(after[0]);
    const [bx, by] = before[2];
    const heading = Math.atan2(ay - by, ax - bx) * 180 / Math.PI + (reversed ? 180 : 0);
    wire.append(svgElement("path", {
      class: "topology-wire topology-arrow",
      d: "M -3.5 -3 L 3 0 L -3.5 3",
      transform: `translate(${ax} ${ay}) rotate(${heading})`,
    }));
  }
  wire.append(labelAt([x, y], edge.label, true, caption));
  return { wire, arrowPoints, cutPoints: crosses.map(({ point }) => point) };
}

function drawNode(node, [x, y], caption) {
  return svgElement("g", { class: "topology-object", "data-tone": node.tone },
    svgElement("title", {}, node.label),
    svgElement("circle", { class: "topology-node-hit", cx: x, cy: y, r: 12 }),
    svgElement("circle", { class: "topology-node", cx: x, cy: y }),
    labelAt([x, y], node.label, false, caption),
  );
}

export function objectKey(kind, ...parts) {
  return JSON.stringify([kind, ...parts]);
}

export function refKey(ref) {
  return ref.kind === "wire" ? objectKey(ref.kind, ...ref.id) : objectKey(ref.kind, ref.id);
}

export function keyRef(key) {
  const [kind, ...id] = JSON.parse(key);
  return { kind, id: kind === "wire" ? id : id[0] };
}

export function wireDisplayLabels(wires, qualifyAll = false) {
  const counts = new Map();
  for (const { identity: [address] } of wires) counts.set(address, (counts.get(address) ?? 0) + 1);
  const labels = new Map();
  for (const { identity: [address, a, b] } of wires) {
    if (qualifyAll || counts.get(address) > 1) labels.set(objectKey("wire", address, a, b), `${address} · ${a} ↔ ${b}`);
  }
  return labels;
}

export function objectIndex(topology, bounded = false) {
  const objects = new Map();
  const physicalByWire = new Map();
  const wireLabels = wireDisplayLabels(topology.wires, bounded);
  function add(kind, id, label, value, related) {
    objects.set(id, { id, kind, label, value, related: related.filter(Boolean) });
  }
  const physical = address => address == null ? null : objectKey("physical", address);
  const wire = identity => objectKey("wire", ...identity);
  const node = address => objectKey("node", address);
  const demand = address => objectKey("demand", address);
  for (const item of topology.physical) {
    const id = physical(item.address);
    const incident = item.wires.map(wire);
    for (const link of incident) {
      if (!physicalByWire.has(link)) physicalByWire.set(link, []);
      physicalByWire.get(link).push(id);
    }
    add("Physical", id, item.address, item, [
      ...(item.ends ?? []).map(physical), ...item.nodes.map(node),
      ...item.segments.map(physical), ...item.segment_of.map(physical),
      ...item.children.map(physical), physical(item.holder), ...incident,
    ]);
  }
  for (const item of topology.nodes) {
    add("Node", node(item.address), item.address, item, [
      physical(item.site), ...item.wires.map(wire), ...item.demands.map(demand),
    ]);
  }
  for (const item of topology.wires) {
    const [address, a, b] = item.identity;
    const id = wire(item.identity);
    add("Link", id, wireLabels.get(id) ?? address, item, [
      node(a), node(b), ...(physicalByWire.get(id) ?? []),
    ]);
  }
  for (const item of topology.demands) {
    add("Demand", demand(item.address), item.address, item, [
      ...item.sources.map(node), ...item.destinations.map(node),
    ]);
  }
  return { objects, wireLabels };
}

export function projectDrawing(view, start = null, loads = null, wireLabels = wireDisplayLabels(view.wires)) {
  const effects = view.effects;
  const nodesDown = new Set(effects?.down.nodes);
  const cuts = new Set(effects?.physical_down);
  const logical = { nodes: [], edges: [] };
  const physical = { nodes: [], edges: [] };
  const wireEnds = new Set(view.wires.flatMap(({ identity }) => identity.slice(1)));
  const siteEnds = new Set(view.physical.flatMap(({ ends }) => ends ?? []));
  // A load reading covers one scope; the physical carrier of a flow is not known.
  const rows = loads?.status === "observed" ? loads.value ?? [] : [];
  const observedTraffic = new Set(rows
    .filter(({ amount }) => amount.exact !== "0/1").map(({ direction }) => JSON.stringify(direction)));

  for (const node of view.nodes) {
    if (!node.is_leaf && !wireEnds.has(node.address)) continue;
    logical.nodes.push({
      id: objectKey("node", node.address),
      label: node.address,
      tier: node.tier,
      role: node.role,
      tone: nodesDown.has(node.address) ? "failed" : null,
    });
  }
  for (const wire of view.wires) {
    const [address, from, to] = wire.identity;
    const id = objectKey("wire", ...wire.identity);
    const [forward, reverse] = wire.directions.map(direction => Boolean(direction.effects?.includes("down")));
    const full = wire.state === "down";
    const loaded = wire.directions.some(direction => observedTraffic.has(JSON.stringify(direction.identity)));
    logical.edges.push({
      id,
      address,
      from: objectKey("node", from),
      to: objectKey("node", to),
      label: wireLabels.get(id) ?? address,
      expanded: wireLabels.has(id),
      endpoints: wireLabels.has(id) ? [from, to] : null,
      cuts: full ? [.5] : forward ? [.63] : reverse ? [.37] : [],
      tone: full ? "failed" : loaded ? "active" : null,
      arrows: full ? [] : [
        ...(forward ? [] : [{ position: .71, reversed: false }]),
        ...(reverse || wire.directions.length < 2 ? [] : [{ position: .29, reversed: true }]),
      ],
    });
  }
  for (const item of view.physical) {
    const id = objectKey("physical", item.address);
    const tone = cuts.has(item.address) ? "failed" : null;
    if (item.ends) {
      if (item.segments.length) continue;
      const [from, to] = item.ends;
      physical.edges.push({
        id,
        from: objectKey("physical", from),
        to: objectKey("physical", to),
        label: item.address,
        segment: item.segment_of.length > 0,
        cuts: tone ? [.5] : [],
        tone: tone ?? (item.wires.length ? null : "unused"),
      });
    } else if (item.nodes.length || !item.children.length || siteEnds.has(item.address)) {
      physical.nodes.push({ id, label: item.address, tone });
    }
  }
  for (const graph of [logical, physical]) {
    const ids = new Set(graph.nodes.map(node => node.id));
    graph.edges = graph.edges.filter(edge => ids.has(edge.from) && ids.has(edge.to));
  }
  const site = view.nodes.find(node => node.address === start)?.site;
  return {
    logical, physical, scope: observedTraffic.size ? loads.scope : null,
    logicalStart: start ? objectKey("node", start) : null,
    physicalStart: site == null ? null : objectKey("physical", site),
  };
}

const layerNames = { logical: "Logical", physical: "Physical" };
const layers = Object.keys(layerNames);
const projections = { plan: "Plan", isometric: "Isometric" };
const defaultView = { projection: "plan", layer: "logical" };
const planeGap = 24;
const horizontalAxis = Math.sqrt(3) / 2;

function physicalParts(index, addresses) {
  const parts = new Set();
  const pending = [...addresses];
  while (pending.length) {
    const id = objectKey("physical", pending.pop());
    if (parts.has(id)) continue;
    parts.add(id);
    for (const segment of index.objects.get(id)?.value.segments ?? []) pending.push(segment);
  }
  return parts;
}

function drawingSelection(index, ref) {
  const id = ref && refKey(ref);
  const object = index.objects.get(id);
  const related = new Set(object?.related);
  const endpoints = new Set();
  const pairs = [];
  if (ref?.kind === "wire" || ref?.kind === "node") {
    const nodes = ref.kind === "wire" ? ref.id.slice(1) : [ref.id];
    for (const node of new Set(nodes)) {
      const key = objectKey("node", node);
      if (ref.kind === "wire") endpoints.add(key);
      const site = index.objects.get(key)?.value.site;
      if (site == null) continue;
      const physical = objectKey("physical", site);
      pairs.push([key, physical]);
      related.add(physical);
    }
  }
  const route = ref?.kind === "wire" ? object.value.carriers.map(carrier => carrier.address)
    : ref?.kind === "physical" ? [ref.id] : [];
  const parts = physicalParts(index, route);
  for (const part of parts) related.add(part);
  return { id, related, endpoints, pairs, parts };
}

function selectionStatus(frame, ref) {
  if (ref === null) return "clear";
  const { kind, id } = ref ?? {};
  const name = value => typeof value === "string" && value.length > 0;
  if (typeof ref !== "object" || ref === null || Object.keys(ref).length !== 2 ||
      (kind === "wire" ? !Array.isArray(id) || id.length !== 3 || ![...id].every(name)
        : !["node", "physical", "demand"].includes(kind) || !name(id))) return "invalid-ref";
  if (!frame?.index.objects.has(refKey(ref))) return "missing";
  const { graph, index } = frame;
  const selection = drawingSelection(index, ref);
  return layers.some(layer => [...graph[layer].nodes, ...graph[layer].edges]
    .some(({ id }) => id === selection.id || ref.kind === "physical" && selection.parts.has(id)))
    ? "drawable" : "details-only";
}

function layoutKey({ graph, mode }) {
  return JSON.stringify([mode, ...layers.map(layer => [
    graph[`${layer}Start`], graph[layer].nodes.map(({ id, tier, role }) => [id, tier, role]),
    graph[layer].edges.map(({ id, from, to, segment }) => [id, from, to, Boolean(segment)]),
  ])]);
}

function bounds(points) {
  if (!points.length) return null;
  let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
  for (const [x, y] of points) {
    left = Math.min(left, x);
    right = Math.max(right, x);
    top = Math.min(top, y);
    bottom = Math.max(bottom, y);
  }
  return { left, top, right, bottom };
}

function geometryPoints({ positions, curves }) {
  return [...positions.values(), ...Array.from(curves.values()).flat()];
}

function isometric([x, y]) {
  return [horizontalAxis * (x - y), (x + y) / 2];
}

function projectPlane(placement, top) {
  const box = bounds(geometryPoints(placement).map(isometric));
  if (!box) return null;
  const offset = [-(box.left + box.right) / 2, top - box.top];
  const project = point => isometric(point).map((value, i) => value + offset[i]);
  return {
    project,
    positions: new Map(Array.from(placement.positions, ([id, point]) => [id, project(point)])),
    curves: new Map(Array.from(placement.curves, ([id, curve]) => [id, curve.map(project)])),
    box: { left: box.left + offset[0], right: box.right + offset[0], top, bottom: top + box.bottom - box.top },
  };
}

function overlaps(a, b) {
  return a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
}

function labelBox(x, y, half, height) {
  return { left: x - half, right: x + half, top: y - height, bottom: y + height };
}

// A screen polyline with its bounds; id is the wire it draws, null for a connector.
function polyline(id, points) {
  const xs = points.map(([x]) => x), ys = points.map(([, y]) => y);
  return { id, points, left: Math.min(...xs), right: Math.max(...xs), top: Math.min(...ys), bottom: Math.max(...ys) };
}

function segmentCrosses([ax, ay], [bx, by], box) {
  let low = 0, high = 1;
  for (const [start, delta, min, max] of [[ax, bx - ax, box.left, box.right], [ay, by - ay, box.top, box.bottom]]) {
    if (!delta) {
      if (start <= min || start >= max) return false;
      continue;
    }
    const u = (min - start) / delta, v = (max - start) / delta;
    low = Math.max(low, Math.min(u, v));
    high = Math.min(high, Math.max(u, v));
  }
  return low < high;
}

function lineCrosses(line, box) {
  return overlaps(box, line) && line.points.some((point, i) => i && segmentCrosses(line.points[i - 1], point, box));
}

// A label box keeps 3 px around its text and 2 px inside the canvas; a side label box starts 13 px from the centre.
const labelPad = 3, sideGap = 13, canvasInset = 2;
// A fitted node keeps a 4 px screen radius until it would reach a third of the row step. Centres are at least a
// row step apart in the plan and in its isometric projection, so a third leaves a third of the step free.
const nodeRadius = 4;
const nodeFloor = scale => Math.min(rowGap / 3, nodeRadius / scale);
const obstacleRadius = (node, floor, scale) => (node ? Math.max(7.5, floor) : 4.6) * scale + 2;
const nodeLabelShift = (scale, halfHeight) => Math.max(19, 7.5 * scale + halfHeight + 3);

// The nodes of the rightmost plan column and the closest step between them; null for a single node.
function outerColumn(points) {
  const right = Math.max(...points.map(([x]) => x));
  const members = points.flatMap(([x], index) => x === right ? [index] : []);
  const ys = members.map(index => points[index][1]).sort((a, b) => a - b);
  return members.length > 1 ? { x: right, members, step: Math.min(...ys.slice(1).map((y, i) => y - ys[i])) } : null;
}

// Fit centres the box. On a plan, the nodes of the rightmost column can be stacked too close for a label above or
// below them; then their widest label keeps room beside the column. The drawing first moves into the free margin
// and shrinks only as far as that room needs, not below the scale that keeps the node floor.
function fitCamera(box, padding, width, height, side = null) {
  let scale = Math.min(1.85, Math.max(1, width - padding) / Math.max(1, box.right - box.left),
    Math.max(1, height - padding - box.extra) / Math.max(1, box.bottom - box.top));
  let x = (box.left + box.right) / 2;
  // A label above or below a node reaches 9 px past its centre line; it must clear the next node of the column.
  if (side && side.step * scale < nodeLabelShift(scale, 9) + 9 + obstacleRadius(true, nodeFloor(scale), scale)) {
    const room = side.text + 2 * labelPad + sideGap + canvasInset;
    const floorScale = nodeRadius / (rowGap / 3);
    scale = Math.min(scale, Math.max(floorScale, (width - padding / 2 - room) / Math.max(1, side.x - box.left)));
    x = Math.min(Math.max(x, side.x + (room - width / 2) / scale), box.left + (width - padding) / (2 * scale));
  }
  return { scale, center: [x, (box.top + box.bottom) / 2 + box.offset / scale] };
}

function spots(label, camera, width, height) {
  const { x, y, width: textWidth, node, offset = 0, halfHeight = 9, alternates = [] } = label;
  const half = textWidth / 2 + labelPad;
  const shift = node ? nodeLabelShift(camera.scale, halfHeight)
    : -Math.max(14, 4.6 * camera.scale + halfHeight + 3);
  const side = half + sideGap;
  const result = [];
  for (const [anchorX, anchorY] of [[x, y], ...alternates]) {
    const screenX = anchorX * camera.scale + camera.x;
    const screenY = anchorY * camera.scale + camera.y + offset;
    if (screenX < 0 || screenX > width || screenY < 0 || screenY > height) continue;
    const inset = half + 3;
    const inward = node ? Math.max(inset, Math.min(screenX, width - inset)) - screenX : 0;
    const positions = [[inward, shift], [inward, -shift], [side, 0], [-side, 0],
      [side / 2, shift], [-side / 2, shift], [side / 2, -shift], [-side / 2, -shift]];
    for (const [dx, dy] of positions) {
      const box = labelBox(screenX + dx, screenY + dy, half, halfHeight);
      if (box.left < canvasInset || box.right > width - canvasInset || box.top < canvasInset ||
          box.bottom > height - canvasInset) continue;
      result.push({ box, label, center: [screenX, screenY], x: anchorX + dx / camera.scale,
        y: anchorY + dy / camera.scale, anchorX, anchorY });
    }
  }
  return result;
}

function boxDistance([x, y], box) {
  return Math.hypot(Math.max(0, box.left - x, x - box.right), Math.max(0, box.top - y, y - box.bottom));
}

// Labels keep their usual places; a label crossed by another line then moves to its first free clean place.
// A node label moves only where its own centre stays nearer than any other node centre, despite the box margin.
export function visibleLabels(labels, camera, width, height, obstacles = [], lines = []) {
  const placed = obstacles.slice();
  const visible = [];
  for (const label of labels) {
    const spot = spots(label, camera, width, height).find(({ box }) => !placed.some(other => overlaps(box, other)));
    if (!spot) continue;
    placed.push(spot.box);
    visible.push(spot);
  }
  const centers = labels.filter(({ node }) => node).map(label => [label,
    [label.x * camera.scale + camera.x, label.y * camera.scale + camera.y + (label.offset ?? 0)]]);
  const crossed = ({ box, label }) => lines.some(line => (label.node || line.id !== label.id) && lineCrosses(line, box));
  const attached = ({ box, label, center }) => centers.every(([other, point]) => other === label ||
    boxDistance(center, box) + 4 < boxDistance(point, box));
  visible.forEach((spot, index) => {
    if (!crossed(spot)) return;
    const others = placed.filter(box => box !== spot.box);
    const better = spots(spot.label, camera, width, height).find(next => !others.some(box => overlaps(next.box, box)) &&
      !crossed(next) && (!spot.label.node || attached(next)));
    if (!better) return;
    placed[placed.indexOf(spot.box)] = better.box;
    visible[index] = better;
  });
  return visible.map(({ box, center, ...shown }) => shown);
}

export function mountTopology(root, { signal, planLayers, onSelect, onView, onCameraIntent }) {
  const narrow = window.matchMedia("(max-width: 760px)");
  const controls = element("div", { class: "topology-controls" });
  const panels = element("div", { class: "topology-panels" });
  const message = element("p", { class: "topology-note", role: "status", hidden: "" });
  const unplaced = element("div", { class: "topology-unplaced", role: "group", "aria-label": "Unplaced nodes" });
  root.append(controls, panels, message, unplaced);
  unplaced.addEventListener("click", event => {
    const button = event.target.closest("[data-unplaced]");
    if (button) onSelect?.(keyRef(button.dataset.unplaced), button);
  }, { signal });

  let frame, key, selection, planes;
  let view = defaultView;
  let selected = null;
  let placements = {};
  let aspects = {};
  // A plan whose outer labels would shrink its fit draws the strips of a declared tier at half the tier step.
  let compact = {};
  let cameras = {};
  let demandEnds = new Set();
  const surfaces = new Map();
  const buttons = new Map();

  function viewControls(field, values, label) {
    const group = element("div", { class: "topology-switch", role: "group", "aria-label": label });
    for (const [id, name] of Object.entries(values)) {
      const button = element("button", { class: "action", type: "button" }, name);
      button.addEventListener("click", () => changeView({ ...view, [field]: id }, true), { signal });
      buttons.set(id, button);
      group.append(button);
    }
    controls.append(group);
    return group;
  }

  viewControls("layer", layerNames, "Topology layer");
  const projectionControls = viewControls("projection", projections, "Topology projection");
  const reveal = element("button", {
    class: "action topology-reveal", type: "button", "aria-label": "Show selected object",
  }, "Show");
  reveal.addEventListener("click", () => {
    onCameraIntent?.();
    const layer = layers.find(layer => [...frame.graph[layer].nodes, ...frame.graph[layer].edges]
      .some(({ id }) => id === selection.id || selected.kind === "physical" && selection.parts.has(id)));
    if (view.projection === "plan" && layer && !visibleLayers().includes(layer)) {
      changeView({ ...view, layer }, true);
    }
    revealSelection();
    message.hidden = true;
  }, { signal });
  controls.append(reveal);

  function visibleLayers() {
    return view.projection === "isometric" || planLayers === "responsive" && !narrow.matches
      ? layers : [view.layer];
  }

  function boxFor(surface, target) {
    const offsets = [];
    const points = [];
    for (const { id, geometry, offset, graph } of surface.groups) {
      const picked = target ? new Set([
        target.id, ...target.parts, ...target.endpoints, ...target.pairs.flat(),
      ]) : null;
      const next = picked ? [
        ...graph.nodes.filter(node => picked.has(node.id)).map(node => geometry.positions.get(node.id)),
        ...graph.edges.filter(edge => picked.has(edge.id)).flatMap(edge => geometry.curves.get(edge.id)),
      ] : geometryPoints(geometry);
      if (next.length) {
        points.push(...next);
        offsets.push(offset);
      }
    }
    const box = bounds(points);
    if (!box) return null;
    const first = Math.min(...offsets), last = Math.max(...offsets);
    return { ...box, extra: last - first, offset: (first + last) / 2 };
  }

  const padding = surface => surface.id !== "isometric" && surface.focused ? 48 : 36;

  function paint(surface) {
    const { canvas, groups, connectors, glyphs, id } = surface;
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height || !groups.length) return;
    let camera = cameras[id];
    if (!camera || (camera.intent !== "manual" &&
        (camera.width !== width || camera.height !== height || camera.target !== camera.lastTarget))) {
      const box = boxFor(surface, camera?.target) ?? boxFor(surface);
      if (!box) return;
      const { scale, center } = fitCamera(box, padding(surface), width, height, camera?.target ? null : surface.side);
      camera = { ...camera, intent: camera?.intent ?? "fit", width, height, scale,
        minimumScale: Math.min(.06, scale), center, lastTarget: camera?.target };
      cameras[id] = camera;
    }
    const { scale, center } = camera;
    const x = width / 2 - center[0] * scale, y = height / 2 - center[1] * scale;
    const dense = surface.dense && scale < 1.1;
    const roomy = id === "isometric" && width >= 600;
    canvas.toggleAttribute("data-dense-overview", dense);
    canvas.toggleAttribute("data-roomy", roomy);
    const floor = nodeFloor(scale);
    canvas.style.setProperty("--topology-node-floor", `${floor}px`);
    for (const group of groups) group.svg.setAttribute("transform", `matrix(${scale} 0 0 ${scale} ${x} ${y + group.offset})`);

    connectors.replaceChildren();
    const lines = [];
    let connected = false;
    if (groups.length === 2) {
      const [logical, physical] = groups;
      for (const [node, site] of selection.pairs) {
        const a = logical.geometry.positions.get(node), b = physical.geometry.positions.get(site);
        if (!a || !b) continue;
        connected = true;
        const ends = [[x + a[0] * scale, y + a[1] * scale], [x + b[0] * scale, y + b[1] * scale + physical.offset]];
        lines.push(polyline(null, ends));
        connectors.append(svgElement("line", { class: "topology-connector", "data-node": node, "data-site": site,
          x1: ends[0][0], y1: ends[0][1], x2: ends[1][0], y2: ends[1][1] }));
      }
    }
    surface.keyItems.site.hidden = !connected;
    const obstacles = [];
    const labels = [];
    for (const glyph of glyphs) {
      const { id, node, offset, svg, label, points, arrowPoints, bundleCurve, chords } = glyph;
      const current = id === selection.id;
      const end = selection.endpoints.has(id);
      const related = selection.related.has(id);
      svg.toggleAttribute("data-selected", current);
      svg.toggleAttribute("data-related", related);
      svg.toggleAttribute("data-endpoint", end);
      svg.toggleAttribute("data-demand-end", demandEnds.has(id));
      label.toggleAttribute("data-label-hidden", true);
      glyph.leader?.setAttribute("hidden", "");
      const protectedPoints = arrowPoints?.length && (current || !surface.dense) ? [...points, ...arrowPoints] : points;
      const radius = obstacleRadius(node, floor, scale);
      for (const [px, py] of protectedPoints) {
        const box = labelBox(x + px * scale, y + py * scale + offset, radius, radius);
        if (box.left < width && box.right > 0 && box.top < height && box.bottom > 0) obstacles.push(box);
      }
      if (chords) lines.push(polyline(id, chords.map(([px, py]) => [x + px * scale, y + py * scale + offset])));
      const failed = svg.getAttribute("data-tone") === "failed";
      if (!node && !current && !related && !failed && (dense || surface.focused && planLayers === "active")) continue;
      const route = Boolean(bundleCurve && (current || related));
      if (route) glyph.alternates ??= [.38, .62, .28, .72].map(t => splitCurve(bundleCurve, t)[1][0]);
      const priority = current ? 0 : end ? 1 : route ? 2 : related ? 3 : failed && node ? 4 :
        demandEnds.has(id) ? 5 : failed ? 6 : node ? 7 : 8;
      const anchorX = Number(label.getAttribute("x")), anchorY = Number(label.getAttribute("y"));
      if (!route && (x + anchorX * scale < 0 || x + anchorX * scale > width ||
          y + anchorY * scale + offset < 0 || y + anchorY * scale + offset > height)) continue;
      let caption = glyph.caption;
      if (current && width < 320 && glyph.address?.length > 28 && caption.length > 16) {
        glyph.compactCaption ??= `…${Array.from(glyph.address).slice(-12).join("")}`;
        caption = glyph.compactCaption;
      }
      if (caption !== glyph.shownCaption) {
        label.firstChild.nodeValue = caption;
        glyph.shownCaption = caption;
        glyph.textWidth = undefined;
      }
      if (glyph.textWidth === undefined || glyph.current !== current || glyph.roomy !== roomy) {
        glyph.textWidth = label.getComputedTextLength();
        glyph.current = current;
        glyph.roomy = roomy;
      }
      labels.push({ id, x: anchorX, y: anchorY, node, offset, width: glyph.textWidth, priority, label,
        halfHeight: current || roomy ? 10 : 9, alternates: route ? glyph.alternates : undefined, glyph: route ? glyph : null });
    }
    labels.sort((a, b) => a.priority - b.priority);
    for (const { label: item, x: labelX, y: labelY, anchorX, anchorY } of
        visibleLabels(labels, { x, y, scale }, width, height, obstacles, lines)) {
      if (item.glyph && item.width <= 96 &&
          !item.glyph.points.some(([x, y]) => Math.hypot(anchorX - x, anchorY - y) * scale < 10)) {
        if (!item.glyph.leader) {
          item.glyph.leader = svgElement("line", { class: "topology-route-leader", "aria-hidden": "true" });
          item.glyph.svg.insertBefore(item.glyph.leader, item.label);
        }
        const { leader } = item.glyph;
        for (const [name, value] of Object.entries({ x1: anchorX, y1: anchorY, x2: labelX, y2: labelY })) {
          leader.setAttribute(name, value);
        }
        leader.removeAttribute("hidden");
      }
      item.label.setAttribute("transform",
        `translate(${labelX} ${labelY}) scale(${1 / scale}) translate(${-item.x} ${-item.y})`);
      item.label.removeAttribute("data-label-hidden");
    }
  }

  function draw(surface) {
    const { id, canvas, scene, connectors } = surface;
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height || surface.groups.length) return;
    const shown = id === "isometric" ? layers : [id];
    for (const layer of shown) {
      if (placements[layer]) continue;
      const graph = frame.graph[layer];
      const aspect = aspects[layer] ?? Math.max(.75, Math.round(width / height * 4) / 4);
      aspects[layer] = aspect;
      placements[layer] = layoutTopology(graph.nodes, graph.edges, frame.graph[`${layer}Start`],
        aspect, surface.focused);
    }
    if (id === "isometric" && !planes) {
      const logical = projectPlane(placements.logical, 0);
      planes = { logical, physical: projectPlane(placements.physical, logical ? logical.box.bottom + 18 : 0) };
    }
    const stacked = id === "isometric" && planes.logical && planes.physical;
    for (const layer of shown) {
      const graph = frame.graph[layer];
      const geometry = id === "isometric" ? planes[layer] : compact[layer] ? layoutTopology(graph.nodes, graph.edges,
        frame.graph[`${layer}Start`], aspects[layer], surface.focused, columnGap / 2) : placements[layer];
      if (!geometry?.positions.size) continue;
      const offset = stacked && layer === "physical" ? planeGap : 0;
      const group = svgElement("g", { "data-plane": layer });
      if (id === "isometric") {
        const { left, right, top, bottom } = geometry.box;
        group.append(svgElement("rect", { class: "topology-plane", x: left - 12, y: top - 4,
          width: right - left + 24, height: bottom - top + 8, rx: 5 }));
      }
      const bundles = bundleEdges(graph.edges);
      const captions = wireCaptions(graph.edges, surface.focused && planLayers === "active" ? 22 : 28, bundles);
      function add(item, svg, node, points, { caption, arrowPoints, bundleCurve, curve } = {}) {
        svg.setAttribute("data-object-id", item.id);
        group.append(svg);
        const chords = curve && Array.from({ length: 13 }, (_, i) => splitCurve(curve, i / 12)[1][0]);
        surface.glyphs.push({ id: item.id, svg, node, points, offset, bundleCurve, arrowPoints, chords,
          address: item.address, caption, shownCaption: caption, label: svg.querySelector(".topology-label") });
      }
      graph.edges.forEach((edge, index) => {
        const curve = geometry.curves.get(edge.id);
        const caption = captions[index];
        const { wire, arrowPoints, cutPoints } = drawWire(edge, curve, surface.focused, caption);
        add(edge, wire, false, cutPoints, { caption, arrowPoints, curve,
          bundleCurve: bundles.get(wireKey(edge)).length > 1 ? curve : null });
      });
      const names = nodeCaptions(graph.nodes.map(node => node.label));
      graph.nodes.forEach((node, index) => {
        const point = geometry.positions.get(node.id);
        add(node, drawNode(node, point, names[index]), true, [point], { caption: names[index] });
      });
      surface.groups.push({ id: layer, graph, geometry, svg: group, offset });
    }
    scene.replaceChildren(connectors, ...surface.groups.map(group => group.svg));
    const nodes = surface.glyphs.filter(glyph => glyph.node);
    const column = id === "isometric" ? null : outerColumn(nodes.map(glyph => glyph.points[0]));
    surface.side = column && { ...column,
      text: Math.max(...column.members.map(index => nodes[index].label.getComputedTextLength())) };
    if (id !== "isometric" && compact[id] === undefined) {
      const fit = side => fitCamera(boxFor(surface), padding(surface), width, height, side).scale;
      compact[id] = Boolean(surface.side) && fit(surface.side) < fit(null);
      if (compact[id]) {
        clearSurface(surface);
        return draw(surface);
      }
    }
    if (id === "isometric" && surface.initialCamera && !cameras[id]) {
      const { layer, camera } = surface.initialCamera;
      const plane = planes[layer];
      if (camera?.intent === "manual" && plane) {
        const center = plane.project(camera.center);
        if (stacked && layer === "physical") center[1] += planeGap / camera.scale;
        cameras[id] = { intent: "manual", scale: camera.scale, minimumScale: camera.minimumScale, center };
      } else if (camera?.intent === "reveal") {
        cameras[id] = { intent: "reveal", target: selection };
      }
    }
    surface.initialCamera = null;
  }

  function createSurface(id) {
    const title = id === "isometric" ? "Isometric topology" : `${layerNames[id]} topology`;
    const tools = element("div", { class: "topology-tools" });
    const canvas = svgElement("svg", { class: "topology-canvas", role: "img", tabindex: "0",
      "aria-label": `${title}. Use arrow keys to pan, plus and minus to zoom.` });
    const scene = svgElement("g");
    const connectors = svgElement("g", { "aria-hidden": "true" });
    const empty = element("p", { class: "topology-empty", role: "status" });
    canvas.append(scene);
    const keyItems = Object.fromEntries([...Object.entries(layerNames), ["site", "Node–site"]].map(([kind, text]) =>
      [kind, element("span", { "data-key": kind, hidden: "" }, text)]));
    const key = element("small", { class: "topology-key", role: "group", "aria-label": "Diagram key", hidden: "" },
      ...Object.values(keyItems));
    const figure = element("figure", { class: "topology", "data-layer": id },
      element("figcaption", { class: "topology-header" },
        element("span", { class: "topology-title" }, title, key), tools),
      canvas, empty);
    panels.append(figure);
    const surface = { id, figure, canvas, scene, connectors, tools, empty, key, keyItems, groups: [], glyphs: [] };
    let drag;

    function adjust(action, x = 0, y = 0, signalIntent = true) {
      if (!cameras[id]) return;
      if (signalIntent) onCameraIntent?.();
      const { center, scale, minimumScale } = cameras[id];
      if (action === "fit") delete cameras[id];
      else if (action === "zoom") cameras[id] = { intent: "manual", center, minimumScale,
        scale: Math.min(5, Math.max(minimumScale, scale * x)) };
      else cameras[id] = { intent: "manual", scale, minimumScale, center: [center[0] - x / scale, center[1] - y / scale] };
      paint(surface);
    }

    for (const [label, name, action] of [
      ["−", "Zoom out", () => adjust("zoom", 1 / 1.25)],
      ["+", "Zoom in", () => adjust("zoom", 1.25)],
      ["Fit", "Fit topology", () => adjust("fit")],
    ]) {
      const button = element("button", { class: "action", type: "button", "aria-label": name }, label);
      button.addEventListener("click", action, { signal });
      tools.append(button);
    }
    canvas.addEventListener("keydown", event => {
      const motions = { ArrowLeft: [28, 0], ArrowRight: [-28, 0], ArrowUp: [0, 28], ArrowDown: [0, -28] };
      if (Object.hasOwn(motions, event.key)) adjust("pan", ...motions[event.key]);
      else if (event.key === "+" || event.key === "=") adjust("zoom", 1.25);
      else if (event.key === "-") adjust("zoom", 1 / 1.25);
      else if (event.key === "0") adjust("fit");
      else return;
      event.preventDefault();
    }, { signal });
    canvas.addEventListener("pointerdown", event => {
      if (event.button === 0 && event.isPrimary) {
        drag = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
      }
    }, { signal });
    canvas.addEventListener("pointermove", event => {
      if (drag?.id !== event.pointerId) return;
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      if (!drag.moved) canvas.setPointerCapture(event.pointerId);
      adjust("pan", dx, dy, !drag.moved);
      drag = { id: drag.id, x: event.clientX, y: event.clientY, moved: true };
      canvas.classList.add("is-panning");
    }, { signal });
    const endDrag = () => canvas.classList.remove("is-panning");
    canvas.addEventListener("pointerup", endDrag, { signal });
    canvas.addEventListener("pointercancel", () => { drag = null; endDrag(); }, { signal });
    canvas.addEventListener("click", event => {
      const moved = drag?.moved;
      drag = null;
      if (moved) return;
      const id = event.target.closest("[data-object-id]")?.getAttribute("data-object-id");
      if (id) onSelect?.(keyRef(id), canvas);
    }, { signal });
    resize.observe(canvas);
    return surface;
  }

  function clearSurface(surface) {
    surface.groups = [];
    surface.glyphs = [];
    surface.scene.replaceChildren();
    surface.connectors.replaceChildren();
  }

  function display() {
    if (!frame) return;
    projectionControls.hidden = !frame.physicalCount;
    if (!frame.physicalCount && view.projection === "isometric") {
      view = defaultView;
      message.textContent = "This model has no physical topology. Showing the logical plan.";
      message.hidden = false;
    }
    const active = document.activeElement;
    const priorSurface = [...surfaces.values()].find(surface => surface.figure.contains(active));
    const show = view.projection === "isometric" ? ["isometric"] : visibleLayers();
    root.dataset.projection = view.projection;
    root.dataset.layer = view.layer;
    for (const [id, button] of buttons) button.setAttribute("aria-pressed", String(id === view.layer || id === view.projection));
    for (const [id, surface] of surfaces) {
      if (show.includes(id)) continue;
      surface.figure.hidden = true;
      clearSurface(surface);
    }
    for (const id of show) {
      if (!surfaces.has(id)) surfaces.set(id, createSurface(id));
      const surface = surfaces.get(id);
      const shown = id === "isometric" ? layers : [id];
      const hasGlyphs = shown.some(layer => frame.graph[layer].nodes.length);
      const physicalEmpty = !frame.graph.physical.nodes.length;
      surface.figure.hidden = false;
      surface.focused = frame.mode === "neighborhood";
      surface.dense = shown.some(layer => frame.graph[layer].nodes.length > 32 || frame.graph[layer].edges.length > 80);
      surface.figure.toggleAttribute("data-dense", surface.dense);
      surface.canvas.toggleAttribute("hidden", !hasGlyphs);
      surface.tools.hidden = !hasGlyphs;
      const logicalCount = frame.graph.logical.nodes.length;
      const isometric = id === "isometric";
      surface.figure.toggleAttribute("data-stacked", isometric && !physicalEmpty && logicalCount > 0);
      surface.figure.toggleAttribute("data-simple", isometric && physicalEmpty && logicalCount <= 2 &&
        frame.graph.logical.edges.length <= 1);
      surface.key.hidden = !isometric || !hasGlyphs;
      surface.keyItems.logical.hidden = !isometric || !logicalCount;
      surface.keyItems.physical.hidden = !isometric || physicalEmpty;
      surface.empty.hidden = id === "isometric" ? !physicalEmpty && hasGlyphs : hasGlyphs;
      if (!surface.empty.hidden) {
        const noDrawableLogical = "No drawable logical objects in this view.";
        surface.empty.textContent = id === "logical" ? noDrawableLogical
          : !frame.physicalCount ? "This model has no physical topology."
            : "No drawable physical objects in this view.";
        if (!hasGlyphs && id === "isometric") {
          surface.empty.textContent = `${noDrawableLogical} ${surface.empty.textContent}`;
        }
      }
      if (hasGlyphs) {
        if (id === "isometric" && !cameras[id]) {
          surface.initialCamera = { layer: view.layer, camera: cameras[view.layer] };
        }
        draw(surface);
        paint(surface);
      }
    }
    unplaced.hidden = !visibleLayers().includes("physical") || !unplaced.childElementCount;
    if (priorSurface && (priorSurface.figure.hidden || priorSurface.canvas.hasAttribute("hidden"))) {
      const next = surfaces.get(view.projection === "isometric" ? "isometric" : view.layer)?.canvas;
      (next && !next.hasAttribute("hidden") ? next : buttons.get(view.layer)).focus({ preventScroll: true });
    } else if (unplaced.hidden && unplaced.contains(active)) {
      buttons.get(view.layer).focus({ preventScroll: true });
    }
  }

  function changeView(next, user = false) {
    if (!validView(next)) return false;
    if (next.projection === view.projection && next.layer === view.layer) return true;
    view = { projection: next.projection, layer: next.layer };
    display();
    if (user) onView?.({ ...view });
    return true;
  }

  function setSelection(ref, status = selectionStatus(frame, ref)) {
    selected = ref;
    selection = drawingSelection(frame.index, ref);
    const focused = document.activeElement === reveal;
    reveal.disabled = status !== "drawable";
    if (focused && reveal.disabled) buttons.get(view.layer).focus({ preventScroll: true });
    message.hidden = ref === null || !reveal.disabled;
    message.textContent = message.hidden ? "" : "The selected object is available in details.";
  }

  function revealSelection({ preserveVisible = false } = {}) {
    if (reveal.disabled) return;
    for (const surface of surfaces.values()) {
      if (surface.figure.hidden) continue;
      const box = boxFor(surface, selection);
      const current = cameras[surface.id];
      if (!box || !current) continue;
      const { width, height } = surface.canvas.getBoundingClientRect();
      if (!width || !height) continue;
      if (preserveVisible) {
        const { scale, center: [x, y] } = current;
        const topOffset = box.offset - box.extra / 2, bottomOffset = box.offset + box.extra / 2;
        if ((box.left - x) * scale >= 12 - width / 2 && (box.right - x) * scale <= width / 2 - 12 &&
            (box.top - y) * scale + topOffset >= 12 - height / 2 &&
            (box.bottom - y) * scale + bottomOffset <= height / 2 - 12) continue;
      }
      const overview = !surface.dense && (!surface.focused || surface.glyphs.length <= 16) &&
        surface.groups.every(({ id }) => !placements[id].crowdedBundles);
      if (overview) delete cameras[surface.id];
      else cameras[surface.id] = { intent: "reveal", target: selection };
      paint(surface);
    }
  }

  function applyFrame(next, { reset = false, saved, ref = selected, reveal = false } = {}) {
    const nextKey = layoutKey(next);
    if (reset || key !== nextKey) {
      placements = {};
      aspects = { ...saved?.aspects };
      compact = { ...saved?.compact };
      planes = null;
      cameras = { ...saved?.cameras };
    }
    key = nextKey;
    frame = next;
    demandEnds = new Set(next.demandEnds.map(address => objectKey("node", address)));
    setSelection(frame.index.objects.has(ref && refKey(ref)) ? ref : null);
    if (saved) {
      for (const [id, camera] of Object.entries(cameras)) {
        if (camera.intent === "reveal") {
          cameras[id] = { ...camera, target: selection, lastTarget: selection };
        }
      }
    }
    for (const surface of surfaces.values()) clearSurface(surface);
    const active = document.activeElement;
    const unplacedId = unplaced.contains(active) ? active.dataset.unplaced : null;
    unplaced.replaceChildren(...[...frame.index.objects.values()].filter(item =>
      item.kind === "Node" && item.value.is_leaf && item.value.site === null).map(({ id, label }) =>
      element("button", { class: "action", type: "button", "data-unplaced": id }, `Unplaced node ${label}`)));
    display();
    if (reveal) revealSelection({ preserveVisible: true });
    if (unplacedId) {
      const next = [...unplaced.children].find(button => button.dataset.unplaced === unplacedId);
      (next && !unplaced.hidden ? next : buttons.get(view.layer)).focus({ preventScroll: true });
    }
  }

  const resize = new ResizeObserver(entries => {
    for (const { target } of entries) {
      const surface = [...surfaces.values()].find(surface => surface.canvas === target);
      if (!surface || surface.figure.hidden) continue;
      draw(surface);
      paint(surface);
    }
  });
  narrow.addEventListener("change", display, { signal });
  signal.addEventListener("abort", () => resize.disconnect(), { once: true });

  return {
    render(next, { reset = false } = {}) { applyFrame(next, { reset }); },
    show(next) { return changeView(next); },
    getView: () => ({ ...view }),
    select(ref, { reveal = false } = {}) {
      const status = selectionStatus(frame, ref);
      if (status === "invalid-ref" || status === "missing" || !frame) return status;
      if (!reveal && (ref && refKey(ref)) === selection.id) return status;
      setSelection(ref, status);
      if (reveal) revealSelection({ preserveVisible: true });
      for (const surface of surfaces.values()) if (!surface.figure.hidden) paint(surface);
      return status;
    },
    getCamera() {
      if (!frame) return null;
      const handle = {};
      snapshotStore.set(handle, { key, aspects: { ...aspects }, compact: { ...compact }, cameras: { ...cameras } });
      return handle;
    },
    restore({ frame: next = frame, view: nextView, ref, camera }) {
      if (!validFrame(next)) return { status: "invalid-frame" };
      if (!validView(nextView)) return { status: "invalid-view" };
      const status = selectionStatus(next, ref);
      if (status === "invalid-ref" || status === "missing") return { status };
      const saved = snapshotStore.get(camera);
      const nextKey = layoutKey(next);
      const same = nextKey === key;
      const compatible = saved?.key === nextKey && (!same || layers.every(layer =>
        aspects[layer] === undefined || saved.aspects[layer] === undefined || aspects[layer] === saved.aspects[layer]));
      view = { projection: nextView.projection, layer: nextView.layer };
      applyFrame(next, { reset: true, saved: compatible ? saved : undefined, ref, reveal: !camera });
      if (camera && !compatible) {
        message.textContent = status === "drawable" ? "The layout changed. Use Show selected object to see the selection."
          : "The layout changed. The camera has been fitted to the current view.";
        message.hidden = false;
      }
      return { status, camera: compatible ? "restored" : camera ? "layout-changed" : "reframed" };
    },
  };
}

const snapshotStore = new WeakMap();

function validView(view) {
  return typeof view?.projection === "string" && Object.hasOwn(projections, view.projection) &&
    typeof view.layer === "string" && Object.hasOwn(layerNames, view.layer);
}

function validFrame(frame) {
  return frame?.index?.objects instanceof Map && Array.isArray(frame.demandEnds) &&
    Number.isSafeInteger(frame.physicalCount) && frame.physicalCount >= 0 &&
    ["full", "neighborhood"].includes(frame.mode) && layers.every(layer =>
      Array.isArray(frame.graph?.[layer]?.nodes) && Array.isArray(frame.graph[layer].edges));
}
