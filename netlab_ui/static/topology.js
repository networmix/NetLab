import { element, svgElement } from "./dom.js";
import { boxInside, drawnSlack, mapRows, pairKey, rowAxes, rowLayout, rowParts, rowPlacer, spreadOrder } from "./topology-rows.js";

const columnGap = 168;
const stripGap = 108;
const rowGap = 74;
const margin = 52;
const partGap = rowGap + 2 * margin / 3;
// The halo of a text reaches 1.5 px past its letters (П1).
const labelHalo = 1.5;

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

// A layer without declared rows; declared rows are laid out per surface in topology-rows.js.
export function layoutTopology(nodes, edges, start = null, aspect = 2, focused = false) {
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
    const largest = columns.reduce((count, column) => Math.max(count, column.length), 1);
    // Wide ranks use several strips so fitting a fabric does not shrink every wire to a sliver.
    const rows = largest <= 12 ? largest : Math.max(4, Math.ceil(Math.sqrt(largest * columnGap / (rowGap * aspect))));
    const straight = largest <= rows && !queue.some(([id]) => bent.has(id));
    let left = margin;
    for (const column of straight ? orderRanks(columns, neighbours) : columns) {
      const strips = Math.ceil(column.length / rows);
      const stripRows = Math.ceil(column.length / strips);
      for (let index = 0; index < strips; index++) {
        const members = column.slice(index * stripRows, (index + 1) * stripRows);
        const offset = (rows - members.length) * rowGap / 2;
        members.forEach((id, row) =>
          positions.set(id, [left + index * stripGap, margin + offset + row * rowGap]));
      }
      left += columnGap + (strips - 1) * stripGap;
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

// A curve is one cubic or, on declared rows, cubic pieces along a polyline; there t runs by length.
function splitPath(curve, t) {
  if (curve.length === 4) return splitCurve(curve, t);
  const lengths = [];
  for (let i = 0; i + 3 < curve.length; i += 3) lengths.push(Math.hypot(curve[i + 3][0] - curve[i][0], curve[i + 3][1] - curve[i][1]));
  let at = Math.max(0, Math.min(1, t)) * lengths.reduce((sum, length) => sum + length, 0);
  let piece = 0;
  while (piece < lengths.length - 1 && at > lengths[piece]) at -= lengths[piece++];
  const [left, right] = splitCurve(curve.slice(3 * piece, 3 * piece + 4), lengths[piece] ? at / lengths[piece] : 0);
  return [[...curve.slice(0, 3 * piece), ...left], [...right, ...curve.slice(3 * piece + 4)]];
}

// One cubic whose control points lie on the line of its ends is the straight piece its chords follow exactly.
function straight(curve) {
  if (curve?.length !== 4) return false;
  const [a, b, c, d] = curve, length = Math.hypot(d[0] - a[0], d[1] - a[1]);
  return length > 0 && [b, c].every(([x, y]) => Math.abs((x - a[0]) * (d[1] - a[1]) - (y - a[1]) * (d[0] - a[0])) / length <= .001);
}

// The cubic pieces of a curve as a polyline within `tolerance` px: a piece splits until its control points lie that
// near its chord, and a cubic stays within the hull of its control points.
function flatten(curve, tolerance) {
  const points = [curve[0]];
  const add = piece => {
    const [a, b, c, d] = piece;
    if (Math.max(segmentDistance(b, a, d), segmentDistance(c, a, d)) <= tolerance) return points.push(d);
    piece = splitCurve(piece, .5);
    add(piece[0]);
    add(piece[1]);
  };
  for (let i = 0; i + 3 < curve.length; i += 3) add(curve.slice(i, i + 4));
  return points;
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
    const point = splitPath(curve, cut)[1][0];
    const left = splitPath(curve, cut - .026)[1][0];
    const right = splitPath(curve, cut + .026)[1][0];
    const relativeStart = (cut - .026 - previous) / (1 - previous);
    const relativeEnd = (cut + .026 - previous) / (1 - previous);
    paths.push(splitPath(remaining, relativeStart)[0]);
    remaining = splitPath(remaining, relativeEnd)[1];
    previous = cut + .026;
    crosses.push({ point, left, right });
  }
  return { paths: [...paths, remaining], crosses };
}

// The strokes of a failure cross and of a direction arrow in px around their point, unrotated: one source for the
// drawn path and for the outlines declared rows keep text and leaders off (П4).
const cutStrokes = [[[-3.2, -3.2], [3.2, 3.2]], [[-3.2, 3.2], [3.2, -3.2]]];
const arrowStrokes = [[[-3.5, -3], [3, 0], [-3.5, 3]]];
const strokePath = strokes => strokes.map(line => `M ${line.map(point => point.join(" ")).join(" L ")}`).join(" ");
// The segments of the strokes turned by angle degrees about a point.
function strokeSegments(strokes, [x, y], angle) {
  const [c, s] = [Math.cos(angle * Math.PI / 180), Math.sin(angle * Math.PI / 180)];
  const at = ([u, v]) => [x + u * c - v * s, y + u * s + v * c];
  return strokes.flatMap(line => line.slice(1).map((point, i) => [at(line[i]), at(point)]));
}
const cutAngle = ({ left, right }) => Math.atan2(right[1] - left[1], right[0] - left[0]) * 180 / Math.PI;

function drawCut(cross) {
  const [x, y] = cross.point;
  return svgElement("path", {
    class: "topology-cut",
    d: strokePath(cutStrokes),
    transform: `translate(${x} ${y}) rotate(${cutAngle(cross)})`,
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
  const [x, y] = splitPath(curve, .5)[1][0];
  const wire = svgElement("g", { class: "topology-object", "data-tone": edge.tone });
  // The name stays on the wire also when its text is hidden or the same.
  wire.append(svgElement("title", {}, edge.label));
  wire.append(svgElement("path", { class: "topology-hit", d: pathData(curve) }));
  for (const segment of paths) {
    wire.append(svgElement("path", { class: "topology-wire", d: pathData(segment) }));
  }
  for (const cross of crosses) wire.append(drawCut(cross));
  const cutShapes = crosses.map(cross => strokeSegments(cutStrokes, cross.point, cutAngle(cross)));
  const arrowPoints = [], arrowShapes = [];
  for (const { position, reversed } of edge.arrows ?? []) {
    const [before, after] = splitPath(curve, position);
    const [ax, ay] = after[0];
    arrowPoints.push(after[0]);
    const [bx, by] = before.at(-2);
    const heading = Math.atan2(ay - by, ax - bx) * 180 / Math.PI + (reversed ? 180 : 0);
    arrowShapes.push(strokeSegments(arrowStrokes, [ax, ay], heading));
    wire.append(svgElement("path", {
      class: "topology-wire topology-arrow",
      d: strokePath(arrowStrokes),
      transform: `translate(${ax} ${ay}) rotate(${heading})`,
    }));
  }
  wire.append(labelAt([x, y], edge.label, true, caption));
  return { wire, arrowPoints, cutPoints: crosses.map(({ point }) => point), arrowShapes, cutShapes };
}

function drawNode(node, [x, y], caption, hit = 12) {
  return svgElement("g", { class: "topology-object", "data-tone": node.tone },
    svgElement("title", {}, node.label),
    svgElement("circle", { class: "topology-node-hit", cx: x, cy: y, r: hit }),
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

const readingNames = { not_requested: "not requested", inapplicable: "not applicable" };

// groups and parallels are the frame summaries of VIEW-API; declared rows read them to draw frames and bands.
export function projectDrawing(view, start = null, loads = null, wireLabels = wireDisplayLabels(view.wires),
  { groups = [], parallels = [] } = {}) {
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

  const groupId = key => key && objectKey("group", key.holder, key.family, key.site);
  for (const node of view.nodes) {
    if (!node.is_leaf && !wireEnds.has(node.address)) continue;
    logical.nodes.push({
      id: objectKey("node", node.address),
      label: node.address,
      tier: node.tier,
      role: node.role,
      group: groupId(node.group),
      // A heading names the levels of the holder, as its label or as the start of the family it names.
      within: node.group?.holder ?? null,
      tone: nodesDown.has(node.address) ? "failed" : null,
    });
  }
  // Groups that share a label differ in the rest of their key, so their headings name the site (or family) too.
  const named = new Map();
  for (const { label } of groups) named.set(label, (named.get(label) ?? 0) + 1);
  logical.groups = new Map(groups.map(({ key, label, members: { total, shown } }) => {
    const name = named.get(label) > 1 ? `${label} at ${key.site ?? key.family}` : label;
    return [groupId(key), {
      label: name, total, shown, heading: shown === total ? `${name} (${shown})` : `${name} (${shown} of ${total})`,
    }];
  }));
  logical.parallels = new Set(parallels.filter(({ layer }) => layer === "logical")
    .map(({ ends: [a, b] }) => pairKey(objectKey("node", a), objectKey("node", b))));
  // A band states the load of its scope only when every direction of it was received.
  logical.load = loads && (loads.status !== "observed" ? { rows: null, status: readingNames[loads.status] ?? loads.status }
    : loads.value === null ? { rows: null, status: "scope not chosen" }
      : { rows: new Map(loads.value.map(({ direction, amount }) => [JSON.stringify(direction), amount.exact !== "0/1"])) });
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
      state: wire.state ?? null,
      directions: wire.directions.map(({ identity }) =>
        [objectKey("node", identity[1]), objectKey("node", identity[2]), JSON.stringify(identity)]),
      affected: wire.state === "down" || wire.state === "partial" || Boolean(wire.circuit_loss?.length) ||
        wire.directions.some(direction => direction.effects?.length),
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
  const { logical } = graph;
  // Declared rows also depend on groups, states, directions and loads, which decide bands and reserved text.
  const rows = rowParts(logical.nodes, logical.edges, graph.logicalStart) && [
    logical.nodes.map(({ group }) => group), [...logical.groups], [...logical.parallels],
    logical.edges.map(({ state, directions }) => [state, directions]), logical.load && [logical.load.status ?? null,
      [...logical.load.rows ?? []]],
  ];
  return JSON.stringify([mode, rows, ...layers.map(layer => [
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
function segmentDistance([px, py], [ax, ay], [bx, by]) {
  const dx = bx - ax, dy = by - ay, length = dx * dx + dy * dy;
  const t = length ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / length)) : 0;
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
}

// A connector from a node to its site that passes every other node at its clearance: straight, or down to the
// gap at the nearest clear abscissa, along the gap and down to the site from the clear abscissa nearest to that.
function connectorRoute([from, to], gap, others, width) {
  const clear = (a, b) => others.every(([, point, room]) => segmentDistance(point, a, b) >= room);
  if (clear(from, to)) return [from, to];
  const nearest = (start, test) => {
    for (let d = 0; d <= width; d += 2) for (const x of d ? [start - d, start + d] : [start]) if (test(x)) return x;
    return null;
  };
  const down = nearest(from[0], x => clear(from, [x, gap]));
  const up = down === null ? null : nearest(down, x => clear([x, gap], to) && clear([down, gap], [x, gap]));
  if (up === null) return [from, to];
  return down === up ? [from, [down, gap], to] : [from, [down, gap], [up, gap], to];
}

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
      ] : geometry.extent ?? geometryPoints(geometry);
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
    // Declared rows reserve room for 12 px text before Fit, so their surface keeps that size.
    const roomy = id === "isometric" && width >= 600 && !surface.rows;
    canvas.toggleAttribute("data-dense-overview", dense);
    canvas.toggleAttribute("data-roomy", roomy);
    const floor = nodeFloor(scale);
    canvas.style.setProperty("--topology-node-floor", `${floor}px`);
    for (const group of groups) {
      group.svg.setAttribute("transform", `matrix(${scale} 0 0 ${scale} ${x} ${y + group.offset})`);
      // Nodes on declared rows keep the screen radius their step was chosen for.
      if (group.rows) group.svg.style.setProperty("--topology-node-floor", `${surface.rows.radius / scale}px`);
    }

    connectors.replaceChildren();
    const lines = [];
    const required = surface.rows && requiredObjects();
    if (surface.rows) showBands(surface, required);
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
      if (svg.hasAttribute("data-band-hidden")) continue;
      const tone = svg.getAttribute("data-tone");
      const stroke = current ? 4 : related || tone === "active" ? 3 : 2;
      if (surface.rows) {
        // Declared rows keep text and leaders off the drawn outlines: the node disc with its stroke, the strokes of
        // failure cuts and of arrows (П4).
        const toScreen = ([px, py]) => [x + px * scale, y + py * scale + offset];
        if (node) {
          glyph.rim = (glyph.rows ? surface.rows.radius : Math.max(7.5, floor) * scale) + 1;
          obstacles.push({ disc: [...toScreen(points[0]), glyph.rim], owner: id, node: true });
        }
        // Every drawn arrow counts, also on a dense canvas.
        for (const segments of glyph.cutShapes ?? []) obstacles.push({ segments: segments.map(pair => pair.map(toScreen)), pad: 1, owner: id, mark: true });
        for (const segments of glyph.arrowShapes ?? []) obstacles.push({ segments: segments.map(pair => pair.map(toScreen)), pad: stroke / 2, owner: id, arrow: true });
        // A curve its chords only follow is kept for the check of the drawn text.
        if (chords) lines.push({ ...polyline(id, chords.map(toScreen)), stroke,
          highlighted: current || related || tone === "active" || tone === "failed", curve: glyph.drawn ? null : glyph.curve.map(toScreen) });
        continue;
      }
      const protectedPoints = arrowPoints?.length && (current || !surface.dense) ? [...points, ...arrowPoints] : points;
      const radius = obstacleRadius(node, floor, scale);
      for (const [index, [px, py]] of protectedPoints.entries()) {
        const box = labelBox(x + px * scale, y + py * scale + offset, radius, radius);
        box.owner = id;
        // Text keeps off arrows; a leader may pass them, but not a node or a failure mark (П4).
        box.arrow = index >= points.length;
        if (box.left < width && box.right > 0 && box.top < height && box.bottom > 0) obstacles.push(box);
      }
      if (chords) {
        lines.push({ ...polyline(id, chords.map(([px, py]) => [x + px * scale, y + py * scale + offset])),
          highlighted: current || related || tone === "active" || tone === "failed" });
      }
      const failed = tone === "failed";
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
    let connected = false;
    if (groups.length === 2) {
      const [logical, physical] = groups;
      // Over declared rows a connector keeps clear of every other node: straight when it can, otherwise down to the
      // gap between the planes, along it and down to the site (П7 for connectors).
      const gap = logical.rows && y + ((logical.geometry.box.bottom + 4) + (physical.geometry.box.top - 4)) * scale / 2 +
        physical.offset / 2;
      const centres = logical.rows ? glyphs.filter(glyph => glyph.node).map(glyph => [glyph.id,
        [x + glyph.points[0][0] * scale, y + glyph.points[0][1] * scale + glyph.offset],
        glyph.rows ? surface.rows.radius + 2 : obstacleRadius(true, floor, scale)]) : [];
      for (const [node, site] of selection.pairs) {
        const a = logical.geometry.positions.get(node), b = physical.geometry.positions.get(site);
        if (!a || !b) continue;
        connected = true;
        const ends = [[x + a[0] * scale, y + a[1] * scale], [x + b[0] * scale, y + b[1] * scale + physical.offset]];
        const route = logical.rows ? connectorRoute(ends, gap, centres.filter(([id]) => id !== node && id !== site), width)
          : ends;
        lines.push(polyline(null, route));
        for (let i = 1; i < route.length; i++) {
          connectors.append(svgElement("line", { class: "topology-connector", "data-node": node, "data-site": site,
            x1: route[i - 1][0], y1: route[i - 1][1], x2: route[i][0], y2: route[i][1] }));
        }
      }
    }
    surface.keyItems.site.hidden = !connected;
    if (surface.rows) {
      // A canvas wider or taller than its viewport first shows the selection, else the start, else the top node.
      if (!surface.scrolled) {
        const nodes = glyphs.filter(glyph => glyph.node && !glyph.svg.hasAttribute("data-band-hidden"));
        const target = nodes.find(glyph => glyph.id === selection.id) ?? nodes.find(glyph => glyph.id === frame.graph.logicalStart) ??
          nodes.reduce((top, glyph) => !top || glyph.points[0][1] + glyph.offset < top.points[0][1] + top.offset ? glyph : top, null);
        if (target) {
          const [px, py] = [x + target.points[0][0] * scale, y + target.points[0][1] * scale + target.offset];
          surface.viewport.scrollLeft = Math.max(0, px - surface.viewport.clientWidth / 2);
          surface.viewport.scrollTop = Math.max(0, py - visibleHeight(surface) / 3);
        }
        surface.scrolled = true;
      }
      paintRows(surface, { x, y, scale }, width, height, obstacles, lines, required);
      return;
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

  function scrollerOf() {
    let scroller = root.parentElement;
    while (scroller && !/auto|scroll/.test(getComputedStyle(scroller).overflowY)) scroller = scroller.parentElement;
    return scroller;
  }

  // The visible height for a canvas: its scrolling container below the app header, less the panel header.
  function visibleHeight(surface) {
    const header = surface.figure.querySelector(".topology-header").getBoundingClientRect().height;
    return (scrollerOf()?.clientHeight ?? window.innerHeight) - header - 8;
  }

  // The bottom of the visible area on the page, where a list below the viewport must end to be seen.
  function visibleBottom() {
    const scroller = scrollerOf();
    return Math.min(window.innerHeight, scroller ? scroller.getBoundingClientRect().top + scroller.clientHeight : Infinity) - 8;
  }

  function measure(surface, text, ruler = surface.ruler) {
    const key = `${ruler === surface.ruler}\n${text}`;
    if (!surface.widths.has(key)) {
      ruler.textContent = text;
      surface.widths.set(key, ruler.getComputedTextLength());
    }
    return surface.widths.get(key);
  }

  // A node caption once its holder heading is shown: the levels that heading names are dropped (П2).
  const shortCaption = node => node.within && node.label.startsWith(`${node.within}/`)
    ? node.label.slice(node.within.length + 1) : node.label;

  // Declared rows for one surface: measured text, the canvas width and the visible height give the step and
  // corridor before Fit (В1). The plan is laid out at scale 1; on the isometric surface the physical plane fixes
  // the scale and the logical plane is laid out for it (В3). The canvas then takes the size of its content.
  function rowGeometry(surface) {
    const { canvas, viewport, id } = surface;
    viewport.toggleAttribute("data-rows", true);
    canvas.style.removeProperty("width");
    canvas.style.removeProperty("height");
    const base = canvas.getBoundingClientRect().height;
    const width = viewport.clientWidth;
    const pad = padding(surface);
    const graph = frame.graph.logical;
    const iso = id === "isometric";
    const physical = iso ? projectPlane(placements.physical, 0) : null;
    const physicalWidth = physical ? physical.box.right - physical.box.left : 0;
    const scale = physicalWidth ? Math.min(1.85, (width - pad) / physicalWidth) : 1;
    const below = physical ? (physical.box.bottom - physical.box.top + 18) * scale + planeGap : 0;
    const visible = visibleHeight(surface);
    const nodes = new Map(graph.nodes.map(node => [node.id, node]));
    const members = new Map();
    for (const node of graph.nodes) if (node.group) members.set(node.group, (members.get(node.group) ?? 0) + 1);
    const captions = wireCaptions(graph.edges);
    const affected = graph.edges.flatMap((edge, index) => edge.affected ? [captions[index]] : []);
    const metrics = {
      axes: rowAxes[iso ? "isometric" : "plan"], groups: graph.groups,
      // A node keeps its short caption only inside a drawn frame, a group of two or more (В4).
      measure: text => measure(surface, text),
      caption: node => measure(surface, members.get(nodes.get(node).group) > 1 ? shortCaption(nodes.get(node)) : nodes.get(node).label),
    };
    const layout = rowLayout({ ...graph, mode: frame.mode }, placements.logical.parts, metrics,
      // Affected links are required in every state of the frame, so their names are reserved before Fit: a line
      // each, and corridors that hold the longest beside the arrows and marks at both ends.
      { width: width - pad, visible: visible - pad - below, base: base - pad - below, lines: affected.length,
        wire: Math.max(0, ...affected.map(caption => measure(surface, caption, surface.wireRuler))) + 2 * (labelPad + sideGap) });
    let geometry = iso ? mapRows(layout, point => isometric(point).map(value => value / scale)) : layout;
    const box = bounds(geometry.extent);
    if (iso) {
      const [dx, dy] = [-(box.left + box.right) / 2, -box.top];
      geometry = mapRows(geometry, ([px, py]) => [px + dx, py + dy]);
      geometry.box = { left: box.left + dx, right: box.right + dx, top: 0, bottom: box.bottom - box.top };
      planes = { logical: geometry, physical: physical && projectPlane(placements.physical, geometry.box.bottom + 18) };
    }
    const [contentWidth, contentHeight] = [layout.size[0], layout.size[1] + below];
    canvas.style.height = `${Math.max(base, contentHeight + pad)}px`;
    if (contentWidth + pad > width) canvas.style.width = `${contentWidth + pad}px`;
    return { geometry, scale, width, nodes };
  }

  function draw(surface) {
    const { id, canvas, scene, connectors } = surface;
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height || surface.groups.length) return;
    const shown = id === "isometric" ? layers : [id];
    for (const layer of shown) {
      if (placements[layer]) continue;
      const graph = frame.graph[layer];
      const start = frame.graph[`${layer}Start`];
      // Declared rows are laid out for each surface and its size, so only their parts are kept here.
      const parts = layer === "logical" && rowParts(graph.nodes, graph.edges, start);
      if (parts) {
        placements[layer] = { parts };
        continue;
      }
      const aspect = aspects[layer] ?? Math.max(.75, Math.round(width / height * 4) / 4);
      aspects[layer] = aspect;
      placements[layer] = layoutTopology(graph.nodes, graph.edges, start, aspect, surface.focused);
    }
    const rows = shown.includes("logical") && placements.logical.parts ? rowGeometry(surface) : null;
    if (id === "isometric" && !planes) {
      const logical = projectPlane(placements.logical, 0);
      planes = { logical, physical: projectPlane(placements.physical, logical ? logical.box.bottom + 18 : 0) };
    }
    const stacked = id === "isometric" && planes.logical && planes.physical;
    surface.rows = rows && { ...rows.geometry, width: rows.width, frames: [], bands: [] };
    for (const layer of shown) {
      const graph = frame.graph[layer];
      const geometry = id === "isometric" ? planes[layer] : layer === "logical" && rows ? rows.geometry : placements[layer];
      if (!geometry?.positions.size) continue;
      const offset = stacked && layer === "physical" ? planeGap : 0;
      const group = svgElement("g", { "data-plane": layer });
      const rowGroup = Boolean(geometry.rows);
      if (id === "isometric") {
        const { left, right, top, bottom } = geometry.box;
        group.append(svgElement("rect", { class: "topology-plane", x: left - 12, y: top - 4,
          width: right - left + 24, height: bottom - top + 8, rx: 5 }));
      }
      const texts = [];
      if (rowGroup) {
        group.toggleAttribute("data-rows", true);
        const shape = points => `M ${points.map(point => point.join(" ")).join(" L ")} Z`;
        for (const item of geometry.frames) {
          const { heading } = graph.groups.get(item.key);
          group.append(svgElement("path", { class: "topology-frame", d: shape(item.outline) }));
          const label = svgElement("text", { class: "topology-label topology-heading", x: 0, y: 0 }, heading);
          texts.push(label);
          surface.rows.frames.push({ ...item, label, text: heading, offset });
        }
        const nodeNames = new Map(graph.nodes.map(node => [node.id, node.label]));
        const span = ids => `${nodeNames.get(ids[0])} … ${nodeNames.get(ids.at(-1))}`;
        for (const item of geometry.bands) {
          const lines = item.lines.map(line => svgElement("text", { class: "topology-label topology-band-label", x: 0, y: 0 }, line));
          const open = surface.expanded.has(item.key);
          // Under the wires: the fill, the pad of the control's text and the caption lines the control does not show.
          const pad = svgElement("rect", { class: "topology-band-pad" });
          const svg = svgElement("g", { class: "topology-band", "data-band": item.key, "aria-hidden": "true",
            ...open ? { "data-expanded": "true" } : {} },
            svgElement("title", {}, item.lines.join(" · ")),
            svgElement("path", { class: "topology-band-fill", d: shape(item.outline) }), pad);
          group.append(svg);
          // The band's own control holds its caption, on top of the drawing: the whole caption while the band is
          // closed, its first line once open. Its name gives the rows it joins and their group, so equal blocks differ.
          const ring = svgElement("rect", { class: "topology-band-ring", "aria-hidden": "true", rx: 3 });
          const control = svgElement("g", { class: "topology-band-control", "data-band": item.key, role: "button", tabindex: "0",
            "aria-expanded": String(open), "aria-label": `Link band ${span(item.left)} ↔ ${span(item.right)}` +
              `${item.block ? ` in ${graph.groups.get(item.block).heading}` : ""}: ${item.lines.join(", ")}` },
            svgElement("title", {}, item.lines.join(" · ")), ring, ...lines);
          // The outline that marks the block stands right before the control, whose :hover and :focus show it.
          texts.push(svgElement("path", { class: "topology-band-mark", "aria-hidden": "true", d: shape(item.outline) }), control);
          surface.rows.bands.push({ ...item, svg, control, ring, pad, labels: lines, offset });
        }
      }
      const bundles = bundleEdges(graph.edges);
      const captions = wireCaptions(graph.edges, surface.focused && planLayers === "active" ? 22 : 28, bundles);
      const frameOf = new Map(rowGroup ? geometry.frames.flatMap(item => item.members.map(member => [member, item.key])) : []);
      function add(item, svg, node, points, { caption, arrowPoints, arrowShapes, cutShapes, bundleCurve, curve, axis } = {}) {
        svg.setAttribute("data-object-id", item.id);
        group.append(svg);
        const chords = axis ?? (curve && Array.from({ length: 13 }, (_, i) => splitPath(curve, i / 12)[1][0]));
        const own = node ? frameOf.get(item.id) : frameOf.get(item.from) === frameOf.get(item.to) ? frameOf.get(item.from) : undefined;
        surface.glyphs.push({ id: item.id, svg, node, points, offset, bundleCurve, arrowPoints, arrowShapes, cutShapes, chords, rows: rowGroup,
          frameKey: own ?? null, address: item.address, caption, shownCaption: caption, item,
          curve, drawn: Boolean(axis) || straight(curve), label: svg.querySelector(".topology-label") });
      }
      graph.edges.forEach((edge, index) => {
        const curve = geometry.curves.get(edge.id);
        const caption = captions[index];
        const { wire, arrowPoints, cutPoints, arrowShapes, cutShapes } = drawWire(edge, curve, surface.focused, caption);
        add(edge, wire, false, cutPoints, { caption, arrowPoints, arrowShapes, cutShapes, curve, axis: geometry.routes?.get(edge.id),
          bundleCurve: !rowGroup && bundles.get(wireKey(edge)).length > 1 ? curve : null });
      });
      const names = rowGroup ? graph.nodes.map(node => node.label) : nodeCaptions(graph.nodes.map(node => node.label));
      const hit = rowGroup ? Math.min(12, geometry.step / 2) / (rows.scale || 1) : 12;
      graph.nodes.forEach((node, index) => {
        const point = geometry.positions.get(node.id);
        add(node, drawNode(node, point, names[index], hit), true, [point], { caption: names[index] });
      });
      group.append(...texts);
      surface.groups.push({ id: layer, graph, geometry, svg: group, offset, rows: rowGroup });
    }
    scene.replaceChildren(connectors, ...surface.groups.map(group => group.svg));
    // A canvas with band controls is a group of them; any other stays one image.
    canvas.setAttribute("role", surface.rows?.bands.length ? "group" : "img");
    // The control focused before the canvas was drawn again takes the focus back, or the canvas when its band is
    // gone, unless the focus has moved on meanwhile.
    if (surface.focusBand && (!document.activeElement || document.activeElement === document.body)) {
      (surface.rows?.bands.find(band => band.key === surface.focusBand)?.control ?? canvas).focus({ preventScroll: true });
    }
    surface.focusBand = null;
    const nodes = surface.glyphs.filter(glyph => glyph.node);
    const column = id === "isometric" || rows ? null : outerColumn(nodes.map(glyph => glyph.points[0]));
    surface.side = column && { ...column,
      text: Math.max(...column.members.map(index => nodes[index].label.getComputedTextLength())) };
    if (id === "isometric" && surface.initialCamera && !cameras[id]) {
      const { layer, camera } = surface.initialCamera;
      const plane = planes[layer];
      // A plan camera carries over only where both surfaces share the plan, which declared rows do not.
      if (camera?.intent === "manual" && plane?.project) {
        const center = plane.project(camera.center);
        if (stacked && layer === "physical") center[1] += planeGap / camera.scale;
        cameras[id] = { intent: "manual", scale: camera.scale, minimumScale: camera.minimumScale, center };
      } else if (camera?.intent === "reveal") {
        cameras[id] = { intent: "reveal", target: selection };
      }
    }
    surface.initialCamera = null;
  }

  // VIS-SPEC М3 from one list: the selection with its ends or neighbours, causes, affected links, demand ends,
  // failed nodes and sites, and one-member groups, which their node label covers (В4).
  function requiredObjects() {
    const ids = new Set(frame.causes ?? []);
    if (selection.id) ids.add(selection.id);
    for (const end of selection.endpoints) ids.add(end);
    for (const end of demandEnds) ids.add(end);
    for (const layer of layers) {
      const { nodes, edges } = frame.graph[layer];
      for (const node of nodes) if (node.tone === "failed") ids.add(node.id);
      for (const edge of edges) {
        if (edge.affected || layer === "physical" && edge.tone === "failed") ids.add(edge.id);
        if (selected?.kind === "node" && (edge.from === selection.id || edge.to === selection.id)) {
          ids.add(edge.from === selection.id ? edge.to : edge.from);
        }
      }
    }
    const members = new Map();
    for (const node of frame.graph.logical.nodes) if (node.group) members.set(node.group, [...members.get(node.group) ?? [], node.id]);
    for (const list of members.values()) if (list.length === 1) ids.add(list[0]);
    return ids;
  }

  // A collapsed band hides the wires it stands for, except required, selected and related ones, which stay on top
  // with their own ids (П5). The wires keep their geometry in the drawing; data-expanded on the band opens it, and
  // its control states what the attribute says.
  function showBands(surface, required) {
    for (const band of surface.rows.bands) {
      const open = band.svg.getAttribute("data-expanded") === "true";
      band.open = open;
      band.control.setAttribute("aria-expanded", String(open));
      for (const glyph of surface.glyphs) {
        if (!band.wires.has(glyph.id)) continue;
        glyph.svg.toggleAttribute("data-band-hidden", !open && !required.has(glyph.id) && glyph.id !== selection.id &&
          !selection.related.has(glyph.id));
      }
    }
  }

  // Labels on a surface with declared rows (VIS-SPEC П4, В2, В5). Required nodes come first, then headings and the
  // whole caption of each closed band, then required wires, chosen together: each takes a place of its own or leads
  // through a pass between discs (rowPlacer.joint). Then in each block column the first, last and every k-th node,
  // then the other wires, each optional one on a clean place only. A required label without a place gets a numbered
  // key in the window, the part of the canvas seen above its open list.
  // A node keeps its short caption only while its heading is shown, so placement repeats when a heading is not.
  function paintRows(surface, camera, width, height, obstacles, lines, required) {
    const { x, y, scale } = camera;
    const { rows, viewport } = surface;
    const screen = ([px, py], offset) => [x + px * scale, y + py * scale + offset];
    const frames = rows.frames.map(item => ({ key: item.key, outline: item.outline.map(point => screen(point, item.offset)) }));
    const outlines = new Map(frames.map(item => [item.key, item.outline]));
    const visible = surface.glyphs.filter(glyph => !glyph.svg.hasAttribute("data-band-hidden"));
    const centers = new Map(visible.filter(glyph => glyph.node).map(glyph => [glyph.id, screen(glyph.points[0], glyph.offset)]));
    const middle = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    // Places along the middle of a text row, close enough for a text that nearly fills it to stand at either end,
    // clear of the wires that enter its frame at a column; line `line` of a block of `lines` stands its own number
    // of 18 px label heights above or below that middle.
    // Places reach `extra` px past either end of the row, after the places along it.
    const slots = (outline, line = 0, lines = 1, extra = 0) => {
      const a = middle(outline[0], outline[3]), b = middle(outline[1], outline[2]);
      const shift = (line - (lines - 1) / 2) * 18;
      const beyond = Math.ceil(extra / (Math.hypot(b[0] - a[0], b[1] - a[1]) / 64 || 1));
      const order = [...Array.from({ length: 65 }, (_, i) => i), ...Array.from({ length: beyond }, (_, k) => [-1 - k, 65 + k]).flat()];
      // The third value numbers the place along the row, the same for every line of the block.
      return order.map(i => [a[0] + (b[0] - a[0]) * i / 64, a[1] + (b[1] - a[1]) * i / 64 + shift, i]);
    };
    // Places over the part of an outline within an area, 32 rows of 32 from the top.
    const placesIn = (outline, area) => {
      const box = bounds(outline);
      const left = Math.max(box.left, area.left), top = Math.max(box.top, area.top);
      const across = Math.min(box.right, area.right) - left, down = Math.min(box.bottom, area.bottom) - top;
      if (across <= 0 || down <= 0) return [];
      return Array.from({ length: 32 * 32 }, (_, i) => [left + across * (i % 32 + .5) / 32, top + down * (Math.floor(i / 32) + .5) / 32]);
    };
    // The ink rectangle of a text about its anchor in screen px, as the browser lays it out (baseline included).
    const textInk = (holder, element, text, variant = false) => {
      holder.inks ??= new Map();
      const key = `${variant}\n${text}`;
      if (!holder.inks.has(key)) {
        element.firstChild.nodeValue = text;
        const box = element.getBBox(), ax = Number(element.getAttribute("x")), ay = Number(element.getAttribute("y"));
        holder.inks.set(key, { left: box.x - ax, right: box.x + box.width - ax, top: box.y - ay, bottom: box.y + box.height - ay });
      }
      return holder.inks.get(key);
    };
    const inkWidth = ink => ink.right - ink.left;
    const texts = [...rows.frames.map(item => item.label), ...rows.bands.flatMap(band => [...band.labels, band.ring, band.pad])];
    for (const text of texts) text.toggleAttribute("data-label-hidden", true);
    const outwardOf = glyph => {
      const out = glyph.rows && rows.outward.get(glyph.id);
      if (!out) return null;
      const [cx, cy] = centers.get(glyph.id), [px, py] = screen(out, glyph.offset);
      const length = Math.hypot(px - cx, py - cy);
      return [(px - cx) / length, (py - cy) / length];
    };
    // П3 for a row node: the text with its halo stays in one corridor between its column and a neighbouring one, or
    // for an outer column wholly outside its own discs. Columns run along the plan y axis.
    const [ax, ay] = rowAxes[surface.id === "isometric" ? "isometric" : "plan"].y;
    const normal = [ay, -ax];
    const laneOf = glyph => {
      const at = glyph.rows && glyph.node && rows.lanes.get(glyph.id);
      if (!at || !at.previous && !at.next) return null;
      const across = id => {
        const [px, py] = screen(rows.positions.get(id), glyph.offset);
        return px * normal[0] + py * normal[1];
      };
      const rim = glyph.rim, own = across(glyph.id);
      const neighbours = [at.previous, at.next].filter(Boolean).map(across);
      const corridors = neighbours.length === 1 ? [neighbours[0] > own ? [-Infinity, own - rim] : [own + rim, Infinity]]
        : neighbours.map(other => [Math.min(own, other) + rim, Math.max(own, other) - rim]);
      return { normal, corridors };
    };
    const fullName = glyph => {
      const { item } = glyph;
      // A key row names a wire with both of its ends.
      if (glyph.node || JSON.parse(glyph.id)[0] !== "wire" || item.label.includes(" ↔ ") || !item.endpoints) return item.label;
      return `${item.label} · ${item.endpoints.join(" ↔ ")}`;
    };
    const glyphLabel = (glyph, text) => {
      const current = glyph.id === selection.id;
      const center = glyph.node ? centers.get(glyph.id) : null;
      return {
        kind: glyph.node ? "node" : "wire", id: glyph.id, owner: glyph.id, element: glyph.label, glyph, text,
        offset: glyph.offset, required: required.has(glyph.id), center,
        ink: textInk(glyph, glyph.label, text, current), inkOf: key => textInk(glyph, glyph.label, key, current),
        // A wire label and its key are tried along the whole route, a leader also from its bends.
        route: glyph.node ? null : glyph.chords.map(point => screen(point, glyph.offset)),
        // Its chords are the drawn axis on declared rows and on a straight wire; elsewhere they follow a curve.
        drawn: glyph.node ? null : glyph.drawn,
        // Text and leaders start on the rim of a node or on the wire axis.
        touch: glyph.node ? glyph.rim : 0,
        outward: glyph.node ? outwardOf(glyph) : null, lane: laneOf(glyph), full: fullName(glyph),
        // A node label stays inside its container (П4); a wire label may cross frame edges.
        frame: glyph.node && glyph.frameKey ? outlines.get(glyph.frameKey) : null, frameKey: glyph.frameKey,
      };
    };
    const order = new Map(visible.map((glyph, index) => [glyph.id, index]));
    const first = label => label.id === selection.id ? 0 : selection.endpoints.has(label.id) ? 1 : 2;
    const runs = [...rows.runs, frame.graph.physical.nodes.map(node => node.id)];
    function labels(shortened) {
      const nodeText = glyph => !glyph.rows ? glyph.caption
        : glyph.frameKey && shortened.has(glyph.frameKey) ? shortCaption(glyph.item) : glyph.item.label;
      const all = visible.map(glyph => glyphLabel(glyph, glyph.node ? nodeText(glyph) : glyph.caption));
      const byId = new Map(all.map(label => [label.id, label]));
      // Required nodes take their places before the long names of required wires.
      const mandatory = all.filter(label => label.required)
        .sort((a, b) => first(a) - first(b) || (a.kind === "wire") - (b.kind === "wire") || order.get(a.id) - order.get(b.id));
      // The first line of a block takes first the places where the whole block with its halo stands inside its frame.
      const whole = (list, ink, width, lines, frame) => {
        const inside = ([x, y]) => boxInside({ left: x - width / 2 - 1.5, right: x + width / 2 + 1.5, top: y + ink.top - 1.5,
          bottom: y + ink.bottom + 1.5 + 18 * (lines - 1) }, frame);
        return [...list.filter(inside), ...list.filter(point => !inside(point))];
      };
      // A heading prefers its frame; failing that it may reach past a side of its row or stand across the top edge,
      // so long as it meets its own frame and no other.
      const straddle = list => [...list, ...list.map(([x, y, i]) => [x, y - 9, `${i} up`])];
      const headings = rows.frames.map(item => {
        const ink = textInk(item, item.label, item.text);
        const width = Math.max(inkWidth(ink), ...rows.bands.filter(band => band.block === item.key)
          .flatMap(band => band.labels.map((element, index) => inkWidth(textInk(band, element, band.lines[index])))));
        return { kind: "heading", id: item.key, block: item.key, line: 0, element: item.label, text: item.text,
          offset: item.offset, required: true, ink, inkOf: key => textInk(item, item.label, key),
          slots: straddle(item.rows.flatMap(outline => whole(slots(outline.map(point => screen(point, item.offset)), 0, item.lines,
            inkWidth(ink) / 2), ink, width, item.lines, outlines.get(item.key)))),
          meets: outlines.get(item.key), frameKey: item.key };
      });
      // A closed band names its block on the first line and states the rest under it, off its fill, as one text: the
      // lines stand one under another with their halos touching, each centred on the block, so the caption has one
      // place for all its lines or one key for all of them. An open band keeps its first line alone, the control that
      // closes it, in the room its caption has reserved.
      const captions = rows.bands.map(band => {
        const shown = band.open ? band.labels.slice(0, 1) : band.labels;
        const inks = shown.map((element, index) => textInk(band, element, band.lines[index]));
        let top = 0;
        const parts = shown.map((element, index) => {
          const ink = inks[index], part = { element, text: band.lines[index], ink, top };
          top += ink.bottom - ink.top + 2 * labelHalo;
          return part;
        });
        const half = Math.max(...inks.map(ink => (ink.right - ink.left) / 2));
        const ink = { left: -half, right: half, top: labelHalo, bottom: top - labelHalo };
        // A slot is the centre of the first line's halo; the block centre stands below it.
        const shift = top / 2 - (inks[0].bottom - inks[0].top) / 2 - labelHalo;
        // A closed caption starts at its own line. The first line of an open band may take any line of the text block
        // its caption shares, its caption's own lines first, so it stays in the room reserved in its frame.
        const own = band.lines.map((_, index) => band.first + index);
        const textLines = band.open ? [...own, ...Array.from({ length: band.total }, (_, index) => index).filter(line => !own.includes(line))]
          : [band.first];
        return { kind: "band", id: band.key, block: band.block ?? band.key, line: band.first, last: band.first + parts.length - 1,
          element: band.labels[0], text: parts.map(part => part.text).join(" · "), parts, band, offset: band.offset, required: true, ink,
          inkOf: key => textInk(band, band.labels[0], key),
          slots: band.caption.flatMap(outline => textLines.flatMap(line => slots(outline.map(point => screen(point, band.offset)), line, band.total)))
            .map(([px, py, slot]) => [px, py + shift, slot]),
          frame: band.block ? outlines.get(band.block) : null, frameKey: band.block };
      });
      const room = rows.step * scale / 20;
      const spread = spreadOrder(runs, runs.map(ids => Math.floor((ids.length - 1) * room) + 1))
        .map(id => byId.get(id)).filter(label => label && !label.required);
      const wires = all.filter(label => label.kind === "wire" && !label.required);
      return { mandatory, texts: [...headings, ...captions.filter(label => !label.band.open)], optional: [...spread, ...wires],
        opened: captions.filter(label => label.band.open) };
    }
    // Required nodes first, each with its key at once when it has no place, then headings and band captions with their
    // keys, then required wires chosen together, each on a place of its own or through a pass, else a key, on a place
    // of its own or through a pass. Then optional names on clean places only: neither keys nor required names yield to
    // optional text. Last the first line of each open band, its short form or its key, so it takes no place of any
    // name (В2); a band with no place for any of them has no control until it is painted again with one.
    // Closed bands keep their fill free of text.
    const fills = rows.bands.filter(band => !band.open).map(band => band.outline.map(point => screen(point, band.offset)));
    function placeAll(shortened, window) {
      const placer = rowPlacer({ width, height, obstacles, lines, frames, fills, window });
      const placed = [], keys = [], chosen = new Map();
      let missed = 0;
      const put = label => {
        const block = label.block === undefined ? null : `${label.block}\n${label.line - 1}`;
        const spot = placer.place(block && chosen.has(block) ? { ...label, after: chosen.get(block) } : label);
        if (spot && label.block !== undefined) chosen.set(`${label.block}\n${label.last ?? label.line}`, spot.slot);
        if (spot) placed.push([label, spot]);
        return spot;
      };
      const putKey = (label, full) => {
        const text = String(keys.length + 1);
        // A key is set in the face of its label and measured there.
        const key = { ...label, text, key: true, ink: label.inkOf(text), parts: undefined };
        const spot = placer.place(key);
        if (spot) {
          keys.push([text, full]);
          placed.push([key, spot]);
        }
        return spot;
      };
      const keyFor = (label, full) => {
        if (!putKey(label, full)) missed++;
      };
      const { mandatory, texts, optional, opened } = labels(shortened);
      for (const label of mandatory.filter(label => label.kind !== "wire")) if (!put(label)) keyFor(label, label.full);
      for (const label of texts.filter(label => !put(label))) keyFor(label, label.text);
      // A required wire's name and key are variants of one label, chosen together; a key is asked for with the next
      // free number and measured in the face of its label.
      const wires = mandatory.filter(label => label.kind === "wire");
      let asked = keys.length;
      const keyOf = label => {
        const text = String(++asked);
        return { ...label, text, key: true, ink: label.inkOf(text), parts: undefined };
      };
      const joined = placer.joint(wires, keyOf);
      for (const label of wires) {
        const result = joined.get(label);
        if (!result) missed++;
        else if (!result.key) placed.push([label, result.spot]);
      }
      // The keys placed take the numbers that follow in the order they were asked for; a key keeps the number it was
      // measured with when the next number would take other room.
      const chosenKeys = wires.map(label => joined.get(label)).filter(result => result?.key)
        .sort((p, q) => Number(p.variant.text) - Number(q.variant.text));
      let last = keys.length;
      for (const { variant, spot } of chosenKeys) {
        const next = String(last + 1), ink = variant.inkOf(next);
        const same = ["left", "right", "top", "bottom"].every(side => ink[side] === variant.ink[side]);
        const text = same ? next : variant.text;
        last = Number(text);
        keys.push([text, variant.full]);
        placed.push([{ ...variant, text }, spot]);
      }
      for (const label of optional) put(label);
      // Without room for the whole line an open band shows its rows as `2 × 4` there, and only then a key. When the
      // camera has moved those places off the canvas, both are tried over what is left of its frame, or of its block
      // when it has none: first in the window, then on the rest of the canvas.
      for (const label of opened) {
        if (put(label)) continue;
        const text = `${label.band.left.length} × ${label.band.right.length}`;
        const short = { ...label, text, ink: label.inkOf(text), parts: undefined };
        if (put(short) || putKey(short, label.text)) continue;
        const frame = label.frame ?? label.band.outline.map(point => screen(point, label.offset));
        const moved = { ...short, block: undefined, frame,
          slots: [window, { left: 0, top: 0, right: width, bottom: height }].flatMap(area => placesIn(frame, area)) };
        if (!put(moved)) keyFor(moved, label.text);
      }
      return { placed, keys, missed };
    }
    // The window is the canvas seen in the viewport above the list, within the visible area where the viewport
    // starts; a key outside it has no visible pair.
    const room = Math.min(visibleHeight(surface), visibleBottom(surface) - viewport.getBoundingClientRect().top);
    const windowFor = list => {
      const shown = Math.min(height, Math.max(120, room - list));
      return { left: viewport.scrollLeft, right: viewport.scrollLeft + viewport.clientWidth,
        top: viewport.scrollTop, bottom: viewport.scrollTop + shown };
    };
    const showList = keys => {
      surface.keyList.replaceChildren(...keys.map(([text, full]) => element("li", { "data-key": text },
        element("span", { class: "topology-key-mark" }, text), " ", full)));
      surface.keyList.hidden = !keys.length;
      return surface.keyList.hidden ? 0 : surface.keyList.getBoundingClientRect().height;
    };
    function settle(window) {
      let shortened = new Set(rows.frames.map(item => item.key));
      for (let pass = 0; ; pass++) {
        const result = placeAll(shortened, window);
        const shown = new Set(result.placed.filter(([label]) => label.kind === "heading" && !label.key).map(([label]) => label.id));
        const next = pass < 2 ? new Set([...shortened].filter(key => shown.has(key))) : new Set();
        if (next.size === shortened.size) return result;
        shortened = next;
      }
    }
    // Keys first go to the window above an empty list; when the list then takes more room, once more above it.
    let list = 0;
    let result = settle(windowFor(list));
    list = showList(result.keys);
    const window = windowFor(list);
    if (result.placed.some(([label, spot]) => label.key && spot.box.bottom > window.bottom)) {
      result = settle(window);
      list = showList(result.keys);
    }
    for (const [label, spot] of result.placed) {
      const { offset } = label;
      // A band caption sets each line at its own anchor in the block: centred, its letters at its top in the block.
      const parts = label.parts?.map(part => ({ ...part, at: [spot.x - (part.ink.left + part.ink.right) / 2,
        spot.y + part.top + labelHalo - part.ink.top] })) ?? [{ element: label.element, text: label.text, at: [spot.x, spot.y] }];
      for (const { element: text, text: value, at } of parts) {
        text.firstChild.nodeValue = value;
        const ax = Number(text.getAttribute("x")), ay = Number(text.getAttribute("y"));
        text.setAttribute("transform", `translate(${(at[0] - x) / scale} ${(at[1] - y - offset) / scale}) scale(${1 / scale}) ` +
          `translate(${-ax} ${-ay})`);
        text.removeAttribute("data-label-hidden");
      }
      if (label.glyph) label.glyph.shownCaption = label.text;
      if (label.band) {
        // The focus ring of a band control and the pad under the wires that takes a pointer between its letters
        // follow the place its text takes, with the halo.
        const { left, right, top, bottom } = spot.box;
        for (const rect of [label.band.ring, label.band.pad]) {
          for (const [name, value] of Object.entries({ x: (left - x) / scale, y: (top - y - offset) / scale,
            width: (right - left) / scale, height: (bottom - top) / scale })) rect.setAttribute(name, value);
          rect.removeAttribute("data-label-hidden");
        }
      }
      if (!spot.leader) continue;
      // A straight leader is a line, one with a turn a polyline of its three points.
      const { glyph } = label;
      const kind = spot.leader.length === 2 ? "line" : "polyline";
      if (glyph.leader?.localName !== kind) {
        glyph.leader?.remove();
        glyph.leader = svgElement(kind, { class: "topology-row-leader", "aria-hidden": "true", fill: "none" });
        glyph.svg.insertBefore(glyph.leader, glyph.label);
      }
      const points = spot.leader.map(([px, py]) => [(px - x) / scale, (py - y - offset) / scale]);
      if (kind === "line") {
        const [[x1, y1], [x2, y2]] = points;
        for (const [name, value] of Object.entries({ x1, y1, x2, y2 })) glyph.leader.setAttribute(name, value);
      } else glyph.leader.setAttribute("points", points.map(point => point.join(",")).join(" "));
      glyph.leader.removeAttribute("hidden");
    }
    // A band control holds only the lines it shows, so its bounds, its focus ring and what it names on screen agree;
    // the hidden lines wait, still measurable, under the band. A control left without a line is not rendered, so Tab
    // passes it by, and the canvas takes the focus it had.
    for (const band of rows.bands) {
      const focused = band.control === document.activeElement;
      for (const text of band.labels) (text.hasAttribute("data-label-hidden") ? band.svg : band.control).append(text);
      if (focused && !band.control.querySelector("text")) surface.canvas.focus({ preventScroll: true });
    }
    // The final check (PROJECTED): one read of the text and discs as drawn, before any visibility changes, then the
    // placed labels in their order on the same screen system with the drawn curves; an optional text that fails is
    // hidden, its object and name stay.
    const origin = surface.canvas.getBoundingClientRect();
    const drawnBox = item => {
      const { left, right, top, bottom } = item.getBoundingClientRect();
      return { left: left - origin.left, right: right - origin.left, top: top - origin.top, bottom: bottom - origin.top };
    };
    const glyphs = new Map(visible.map(glyph => [glyph.id, glyph]));
    const drawnObstacles = obstacles.map(item => {
      if (!item.disc) return item;
      const { left, right, top, bottom } = drawnBox(glyphs.get(item.owner).svg.querySelector(".topology-node"));
      return { ...item, disc: [(left + right) / 2, (top + bottom) / 2, (right - left) / 2] };
    });
    const drawn = result.placed.map(([label, spot]) => [label, spot, (label.parts ?? [label]).map(part => drawnBox(part.element))]);
    const checker = rowPlacer({ width, height, obstacles: drawnObstacles, frames, fills, window,
      lines: lines.map(line => line.curve ? { ...line, ...polyline(line.id, flatten(line.curve, drawnSlack / 4)) } : line) });
    for (const [label, spot, boxes] of drawn) {
      if (boxes.every(ink => checker.verify(label, ink, spot.leader))) continue;
      // Only an optional node or wire label fails, so the text is its glyph's own.
      const { glyph } = label;
      glyph.label.toggleAttribute("data-label-hidden", true);
      glyph.leader?.setAttribute("hidden", "");
      glyph.shownCaption = glyph.caption;
    }
    for (const glyph of surface.glyphs) {
      if (glyph.label.hasAttribute("data-label-hidden")) glyph.label.firstChild.nodeValue = glyph.caption;
    }
    viewport.style.maxHeight = `${Math.max(120, room - list)}px`;
    orderBands(surface);
    return result.missed;
  }

  // Tab stops only at the band controls seen, at least in part, in the scrolled viewport.
  function orderBands({ rows, viewport }) {
    const { left, top } = viewport.getBoundingClientRect();
    const view = { left, top, right: left + viewport.clientWidth, bottom: top + viewport.clientHeight };
    const seen = rows.bands.map(({ control }) => {
      const box = control.getBoundingClientRect();
      return box.width > 0 && overlaps(box, view);
    });
    rows.bands.forEach(({ control }, index) => control.setAttribute("tabindex", seen[index] ? "0" : "-1"));
  }

  function createSurface(id) {
    const title = id === "isometric" ? "Isometric topology" : `${layerNames[id]} topology`;
    const tools = element("div", { class: "topology-tools" });
    const canvas = svgElement("svg", { class: "topology-canvas", role: "img", tabindex: "0",
      "aria-label": `${title}. Use arrow keys to pan, plus and minus to zoom.` });
    const scene = svgElement("g");
    const connectors = svgElement("g", { "aria-hidden": "true" });
    const empty = element("p", { class: "topology-empty", role: "status" });
    // Measures 12 px label text before Fit for declared rows.
    const ruler = svgElement("text", { class: "topology-label topology-ruler", "aria-hidden": "true" }, "");
    // Wire names are set in the monospace face, so they have a ruler of their own.
    const wireRuler = svgElement("text", { class: "topology-label topology-wire-label topology-ruler", "aria-hidden": "true" }, "");
    canvas.append(scene, ruler, wireRuler);
    // A canvas taller or wider than the visible area scrolls inside this viewport (В1).
    const viewport = element("div", { class: "topology-viewport" }, canvas);
    const keyList = element("ol", { class: "topology-key-list", "aria-label": "Diagram keys", hidden: "" });
    const keyItems = Object.fromEntries([...Object.entries(layerNames), ["site", "Node–site"]].map(([kind, text]) =>
      [kind, element("span", { "data-key": kind, hidden: "" }, text)]));
    const key = element("small", { class: "topology-key", role: "group", "aria-label": "Diagram key", hidden: "" },
      ...Object.values(keyItems));
    const figure = element("figure", { class: "topology", "data-layer": id },
      element("figcaption", { class: "topology-header" },
        element("span", { class: "topology-title" }, title, key), tools),
      viewport, keyList, empty);
    panels.append(figure);
    const surface = { id, figure, canvas, viewport, keyList, ruler, wireRuler, widths: new Map(), scene, connectors, tools, empty,
      key, keyItems, groups: [], glyphs: [], rows: null, expanded: new Set() };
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
    // A click, a tap, Enter and Space on a band control, or a click and a tap on a closed band's fill, flip its
    // attribute; the canvas is painted again with its camera, so positions, scale and scroll stay (П5).
    function toggleBand(key) {
      const band = surface.rows?.bands.find(item => item.key === key);
      if (!band) return;
      if (band.svg.getAttribute("data-expanded") === "true") band.svg.removeAttribute("data-expanded");
      else band.svg.setAttribute("data-expanded", "true");
      paint(surface);
    }
    canvas.addEventListener("keydown", event => {
      if ((event.key === "Enter" || event.key === " ") && event.target.closest(".topology-band-control")) {
        event.preventDefault();
        if (!event.repeat) toggleBand(event.target.closest(".topology-band-control").dataset.band);
        return;
      }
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
      const band = event.target.closest("[data-band]");
      if (band) {
        toggleBand(band.dataset.band);
        return;
      }
      const id = event.target.closest("[data-object-id]")?.getAttribute("data-object-id");
      if (id) onSelect?.(keyRef(id), canvas);
    }, { signal });
    viewport.addEventListener("scroll", () => { if (surface.rows) orderBands(surface); }, { signal, passive: true });
    // A key needs the window, so an open band left without a control is tried again where the scrolling ends.
    viewport.addEventListener("scrollend", () => {
      if (surface.rows?.bands.some(band => band.open && !band.control.querySelector("text"))) paint(surface);
    }, { signal });
    resize.observe(canvas);
    resize.observe(viewport);
    return surface;
  }

  function clearSurface(surface) {
    // A band opened on this frame stays open when the rows are laid out again, and its focused control is focused
    // again once drawn.
    for (const band of surface.rows?.bands ?? []) {
      if (band.svg.getAttribute("data-expanded") === "true") surface.expanded.add(band.key);
      else surface.expanded.delete(band.key);
      if (band.control === document.activeElement) surface.focusBand = band.key;
    }
    surface.groups = [];
    surface.glyphs = [];
    surface.rows = null;
    surface.scrolled = false;
    surface.canvas.style.removeProperty("width");
    surface.canvas.style.removeProperty("height");
    surface.viewport.style.removeProperty("max-height");
    surface.viewport.toggleAttribute("data-rows", false);
    surface.keyList.replaceChildren();
    surface.keyList.hidden = true;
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
    // A frame with the same layout has the same bands, so they keep their state; another layout starts closed.
    const relayout = reset || key !== nextKey;
    if (relayout) {
      placements = {};
      aspects = { ...saved?.aspects };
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
    for (const surface of surfaces.values()) {
      clearSurface(surface);
      if (relayout) surface.expanded.clear();
    }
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
      const surface = [...surfaces.values()].find(surface => surface.canvas === target || surface.viewport === target);
      if (!surface || surface.figure.hidden) continue;
      // Declared rows are laid out for the width of their viewport.
      if (surface.rows && surface.rows.width !== surface.viewport.clientWidth) {
        clearSurface(surface);
        if (surface.id === "isometric") planes = null;
      }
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
      snapshotStore.set(handle, { key, aspects: { ...aspects }, cameras: { ...cameras } });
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
