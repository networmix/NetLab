import { element, svgElement } from "./dom.js";
import { compose, endOf, groupBand, heldNodes, isGroup, lineText, memberText, overviewLimit, relatedCount, selectionNeighbours, signMarks } from "./topology-groups.js";
import { createTopologyList } from "./topology-list.js";
import { connectorPaths, controlSize, dotStep, foldedOrder, mapOverview, overviewLayout, signPad, signRow } from "./topology-overview.js";
import { boxInside, boxMeets, drawnSlack, mapRows, pairKey, rowAxes, rowLayout, rowParts, rowPlacer, spreadOrder, unproject } from "./topology-rows.js";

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
        // Strips of an odd length move down by half a step: the wires from one node to their middles would share a ray.
        const offset = (rows - members.length + (strips > 1 ? stripRows % 2 : 0)) * rowGap / 2;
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
export function orderRanks(columns, neighbours) {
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
// Long addresses with levels: each level keeps its index and, when long, the first word in which it differs from the
// others at its place, so an ellipsis never stands for a level (П2).
function levelCaptions(names) {
  const split = names.map(name => name.split("/").map(level => {
    const [, body, index] = /^(.*?)((?:\[[^\]]*\])*)$/u.exec(level);
    return { level, index, words: body.match(/[\-_.\s]|[^\-_.\s]+/gu) ?? [] };
  }));
  return split.map(levels => levels.map(({ level, index, words }, at) => {
    if (words.length < 2 || Array.from(level).length - index.length <= 12) return level;
    const others = [...new Map(split.filter(item => item.length > at).map(item => [item[at].level, item[at].words])).values()];
    const start = others.length > 1 ? wordStart(words, Math.min(commonCount(others), words.length - 1)) : 0;
    return `${start ? "…" : ""}${words[start]}${start + 1 < words.length ? "…" : ""}${index}`;
  }).join("/"));
}

export function nodeCaptions(names, limit = 28) {
  const long = names.filter(name => Array.from(name).length > limit);
  if (long.some(name => name.includes("/"))) {
    const short = new Map(levelCaptions(long).map((caption, index) => [long[index], caption]));
    return unique(names, names.map(name => short.get(name) ?? name));
  }
  const tokens = new Map(long.map(name => [name, name.match(/[\-_.\s]|[^\-_.\s]+/gu)]));
  const lists = [...tokens.values()];
  if (lists.length < 2) return names.map(name => shortLabel(name, limit));
  const shortest = Math.min(...lists.map(list => list.length));
  const differs = commonCount(lists);
  let head = wordStart(lists[0], Math.min(differs, shortest - 1));
  if (head && Array.from(lists[0][head]).length < 2) head = wordStart(lists[0], head - 1);
  let tail = Math.min(commonCount(lists.map(list => list.slice().reverse())), shortest - head - 1);
  while (tail > 0 && !separator.test(lists[0].at(-tail))) tail--;
  if (tail && Array.from(lists[0].at(-tail - 1)).length < 2) tail = 0;
  // The first word that differs is enough, as within a level (levelCaptions), where it tells every name apart, fits the
  // limit and leaves out no number the longer form shows.
  const words = names.map(name => {
    if (!tokens.has(name)) return name;
    const list = tokens.get(name), rest = list.slice(head + 1, list.length - tail).join("");
    return /\p{N}/u.test(rest) ? null : `${head ? "…" : ""}${list[head]}${rest || tail ? "…" : ""}`;
  });
  if (words.every(word => word && Array.from(word).length <= limit) && new Set(words).size === names.length) return words;
  const shown = names.map(name => {
    if (!tokens.has(name)) return name;
    const list = tokens.get(name);
    const caption = `${head ? "…" : ""}${list.slice(head, list.length - tail).join("")}${tail ? "…" : ""}`;
    return Array.from(caption).length > limit ? shortLabel(name, limit) : caption;
  });
  return unique(names, shown);
}

// A caption two names share gives way to the names in full.
function unique(names, shown) {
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

// A control on the drawing: an element that a click, a tap, Enter and Space activate, named for what it does.
function control(attributes, label, ...children) {
  return svgElement("g", { role: "button", tabindex: "0", "aria-label": label, ...attributes }, ...children);
}

// The control that opens a sign in place or folds a frame back, with a 24 px pointer target around a 14 px mark.
function switchControl(attributes, label, open) {
  const half = controlSize / 2;
  return control({ ...attributes, "aria-expanded": String(open) }, label, svgElement("title", {}, label),
    svgElement("rect", { class: "topology-control-hit", x: -half, y: -half, width: controlSize, height: controlSize }),
    svgElement("rect", { class: "topology-control-mark", x: -7, y: -7, width: 14, height: 14, rx: 3 }),
    svgElement("path", { class: "topology-control-mark", d: open ? "M -4 0 L 4 0" : "M -4 0 L 4 0 M 0 -4 L 0 4" }));
}
const foldControl = (key, heading, open) =>
  switchControl({ class: "topology-fold", "data-fold": key }, `${open ? "Collapse" : "Expand"} ${heading}`, open);

// Text that belongs to the drawing: the layout keeps its room, so it scales with the drawing and is never cut.
function fixedText(x, y, text, attributes = {}) {
  return svgElement("text", { ...attributes, class: `topology-fixed${attributes.class ? ` ${attributes.class}` : ""}`, x, y }, text);
}
const place = ([x, y], unit) => `translate(${x} ${y}) scale(${1 / unit})`;

// An outline with its corners rounded by up to 7 px.
function roundedPath(points, unit) {
  const corner = points.map((point, index) => [points.at(index - 1), points[(index + 1) % points.length]].map(next => {
    const length = Math.hypot(next[0] - point[0], next[1] - point[1]);
    return interpolate(point, next, Math.min(.5, 7 / unit / length));
  }));
  return `${points.map((point, index) => `${index ? "L" : "M"} ${corner[index][0].join(" ")} Q ${point.join(" ")} ${corner[index][1].join(" ")}`).join(" ")} Z`;
}

// A sign (С2): the plate with its name, counts, role dots and marks, and its own control to open the group.
function drawSign(item, unit, roles) {
  const { id, sign, names, rows, width, height, outline, centre } = item;
  const { heading } = sign.group, left = -width / 2 + signPad[0], top = -height / 2 + signPad[1];
  const line = index => top + (index + .5) * signRow;
  const texts = [...names.map(text => ({ text, tone: "name" })), ...rows].map(({ text, tone }, index) =>
    fixedText(left, line(index), text, { "data-tone": tone }));
  const last = line(names.length + rows.length), present = sign.members.map(({ role }) => role);
  const dots = svgElement("g", {}), marks = fixedText(width / 2 - signPad[0], last, "", { "data-tone": "mark" });
  // The marks end the row of the dots, which stand for the members, or for their roles where the marks take the room.
  const showMarks = (text, room) => {
    marks.textContent = text;
    dots.replaceChildren(...(present.length * dotStep <= width - 2 * signPad[0] - room ? present : [...new Set(present)]).map((role, index) =>
      svgElement("circle", { class: "topology-role", "data-role": roles.get(role) % 6, cx: left + 4 + dotStep * index, cy: last, r: 3.5 })));
  };
  const title = svgElement("title", {});
  const open = control({ class: "topology-sign-open", "data-list": `group:${id}`, "aria-haspopup": "true" }, "", title,
    svgElement("path", { class: "topology-plate", d: roundedPath(outline, unit) }),
    svgElement("g", { transform: place(centre, unit) }, ...texts, dots, marks));
  const fold = foldControl(id, heading, false);
  const corner = [centre[0] + (width / 2 - controlSize / 2) / unit, centre[1] + (-height / 2 + controlSize / 2) / unit];
  fold.setAttribute("transform", place(corner, unit));
  const svg = svgElement("g", { class: "topology-sign", "data-tone": sign.group.members.down === sign.members.length ? "failed" : null }, open, fold);
  return { ...item, svg, open, showMarks, title, says: [heading, ...rows.map(({ text }) => text)], about: memberText(sign) };
}

// A summary line (С3): the arrows of the configured directions, a cross for its failed links, a dashed stroke for a
// load and its caption over the line near one end.
function drawSummary(item, curve, composition, unit) {
  const { line, turn: [from, to], centre, text, width } = item, { counts, ends, wires } = line;
  const has = end => wires.some(({ directions }) => directions.some(([sender]) => composition.itemOf.get(sender) === end));
  const at = share => from + (to - from) * share;
  const tone = counts.down === counts.wires ? "failed" : counts.loaded ? "active" : null;
  const { wire, arrowShapes, cutShapes } = drawWire({ id: line.id, label: text, tone, cuts: counts.down ? [at(.5)] : [],
    arrows: [...has(ends[0]) ? [{ position: at(.75), reversed: false }] : [], ...has(ends[1]) ? [{ position: at(.25), reversed: true }] : []] },
  curve, false, text);
  wire.querySelector(".topology-label").remove();
  const caption = fixedText(0, 0, text, { class: "topology-line-text", "data-tone": counts.affected ? "danger" : null });
  const svg = control({ class: "topology-line", "data-list": `line:${line.id}`, "aria-haspopup": "true", "data-tone": tone }, "",
    ...wire.childNodes, svgElement("g", { transform: place(centre, unit) },
      svgElement("rect", { class: "topology-control-ring", x: -width / 2 - 3, y: -9, width: width + 6, height: 18, rx: 3 }), caption));
  return { ...item, svg, caption, arrowShapes, cutShapes, title: svg.querySelector("title") };
}

// A band of groups (С3а): its fill under the lines and its caption over the columns, with a control that shows them.
function drawGroupBand(item, unit) {
  const { key, lines, width, height, outline, centre } = item, left = -width / 2 + signPad[0];
  const says = lines.map(({ text }) => text).join(", ");
  const fill = svgElement("path", { class: "topology-group-band", "data-list": `band:${key}`, ...item.open ? { "data-lined": "" } : {},
    d: `M ${outline.map(point => point.join(" ")).join(" L ")} Z` }, svgElement("title", {}, says));
  const caption = control({ class: "topology-band-list", "data-list": `band:${key}`, "aria-haspopup": "true" }, `Group band: ${says}`,
    svgElement("title", {}, says),
    svgElement("rect", { class: "topology-control-ring", x: -width / 2, y: -height / 2, width: width - controlSize, height, rx: 3 }),
    ...lines.map(({ text, tone }, index) => fixedText(left, (index + .5 - lines.length / 2) * signRow, text, { "data-tone": tone })));
  const lined = switchControl({ class: "topology-group-toggle", "data-lines": key,
    transform: `translate(${width / 2 - controlSize / 2} ${(1 - lines.length) * signRow / 2})` }, `${item.open ? "Hide" : "Show"} lines: ${lines[0].text}`, item.open);
  return { ...item, fill, svg: svgElement("g", { transform: place(centre, unit) }, caption, lined) };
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
  // The far end of a summary, a group or a node without one.
  const farId = key => key.kind === "node" ? objectKey("node", key.id) : groupId(key);
  const summaries = between => new Map(between.map(({ key, ...counts }) => [farId(key), counts]));
  const nodeEffects = new Map();
  for (const name of ["drop", "hard_drain", "soft_drain"]) {
    for (const address of effects?.[name].nodes ?? []) nodeEffects.set(address, [...nodeEffects.get(address) ?? [], name]);
  }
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
      // The case effects of the node other than down.
      effects: nodeEffects.get(node.address) ?? [],
      between: summaries(node.between ?? []),
    });
  }
  // Groups that share a label differ in the rest of their key, so their headings name the site (or family) too.
  const named = new Map();
  for (const { label } of groups) named.set(label, (named.get(label) ?? 0) + 1);
  logical.groups = new Map(groups.map(({ key, label, members, components, inside, between }) => {
    const { total, shown } = members;
    const name = named.get(label) > 1 ? `${label} at ${key.site ?? key.family}` : label;
    return [groupId(key), {
      label: name, total, shown, heading: shown === total ? `${name} (${shown})` : `${name} (${shown} of ${total})`,
      site: key.site, members, components, inside, between: summaries(between),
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
const planeKey = (surface, layer) => `${surface} ${layer}`;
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
    logical.nodes.map(({ group }) => group), [...logical.groups].map(([id, { label, total, shown, heading }]) =>
      [id, { label, total, shown, heading }]), [...logical.parallels],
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

function segmentsMeet([a, b], [c, d]) {
  const side = (p, q, r) => Math.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]));
  return side(a, b, c) * side(a, b, d) <= 0 && side(c, d, a) * side(c, d, b) <= 0;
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

// The height of a scrolled list of keys that always stays in sight without rows: two rows and the note of more.
const listFloor = 64;
// A list with rows below its visible part says so.
const showMore = list => list.toggleAttribute("data-more", list.scrollTop + list.clientHeight < list.scrollHeight - 1);

// Gives a list of keys at most this height, or its own; one that scrolls takes the keyboard.
function fitList(list, height = null) {
  list.style.maxHeight = height === null ? "" : `${height}px`;
  if (list.scrollHeight > list.clientHeight + 1) list.setAttribute("tabindex", "0");
  else list.removeAttribute("tabindex");
  showMore(list);
}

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
  return visible.map(({ center, ...shown }) => shown);
}

// readObjects(options, signal) reads one page of /objects for the drawn frame; onOutside(ref, trigger) opens the
// neighborhood of a row outside it.
export function mountTopology(root, { signal, planLayers, onSelect, onView, onCameraIntent, readObjects, onOutside }) {
  const narrow = window.matchMedia("(max-width: 760px)");
  const controls = element("div", { class: "topology-controls" });
  const panels = element("div", { class: "topology-panels" });
  const message = element("p", { class: "topology-note", role: "status", hidden: "" });
  const unplaced = element("div", { class: "topology-unplaced", role: "group", "aria-label": "Unplaced nodes" });
  // The open row under the diagrams (С5): demand ends and causes in full, and the affected links while they fit.
  const summary = element("dl", { class: "topology-summary", role: "group", tabindex: "0", "aria-label": "Demand ends, causes and affected links", hidden: "" });
  const list = createTopologyList({ signal, read: readObjects, onOutside,
    onSelect: (ref, trigger) => onSelect?.(ref, trigger),
    onClose(id, follow) {
      if (!follow) return;
      const drawn = [...surfaces.values()].filter(surface => !surface.figure.hidden);
      // A line hidden under a closed band of groups is reached from the band.
      const band = drawn.flatMap(surface => surface.signs?.bands ?? []).find(({ pairs }) => pairs.some(line => `line:${line.id}` === id));
      const from = [id, ...band ? [`band:${band.key}`] : []].flatMap(id => [summary, ...drawn.map(surface => surface.figure)]
        .flatMap(holder => shownControls(holder, `[data-list="${CSS.escape(id)}"]`)))[0];
      (from ?? drawn[0]?.canvas)?.focus();
    } });
  root.append(controls, panels, summary, list.root, message, unplaced);
  summary.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (button?.dataset.ref) onSelect?.(keyRef(button.dataset.ref), button);
    else if (button?.dataset.list) openList(button.dataset.list);
  }, { signal });
  unplaced.addEventListener("click", event => {
    const button = event.target.closest("[data-unplaced]");
    if (button) onSelect?.(keyRef(button.dataset.unplaced), button);
  }, { signal });

  let frame, key, selection, planes;
  let view = defaultView;
  let selected = null;
  // The layouts by surface and layer, and the proportion of each by planeKey: the view opened first does not decide
  // the others (В3).
  let placements = {};
  let aspects = {};
  let cameras = {};
  // The bands of groups whose summary lines the person has opened, by surface.
  const noLines = { logical: new Set(), isometric: new Set() };
  let lined = structuredClone(noLines);
  let demandEnds = new Set();
  // The groups of the logical layer. `grouping` holds what the person decided: every group folded or open, and the
  // groups they changed one by one. The composition adds the groups that the selection and the frame focus hold open.
  let grouping = { overview: false, choices: new Map() };
  let composition, structure;
  // Without rows: the order of signs and nodes, chosen once for the layout.
  let foldedPlan = null;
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
  const groupSwitch = element("div", { class: "topology-switch", role: "group", "aria-label": "Topology groups", hidden: "" });
  for (const [overview, name] of [[true, "Group overview"], [false, "All nodes"]]) {
    const button = element("button", { class: "action", type: "button", "data-overview": String(overview) }, name);
    button.addEventListener("click", () => regroup({ overview, choices: new Map() }), { signal });
    groupSwitch.append(button);
  }
  controls.append(groupSwitch);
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

  // Works out what the layer shows; true when the folded groups have changed, so the layer needs a new layout.
  function recompose() {
    const before = composition?.folded;
    composition = compose(frame.graph.logical, { ...grouping, held: heldNodes(frame.index, [selected, frame.focus]) });
    const { folded, foldable, locked } = composition;
    groupSwitch.hidden = !foldable.size;
    const all = foldable.size > 0 && folded.size === foldable.size - locked.size;
    for (const button of groupSwitch.children) {
      button.setAttribute("aria-pressed", String(button.dataset.overview === "true" ? all && folded.size > 0 : !folded.size));
    }
    list.sync();
    return !before || before.size !== folded.size || [...folded].some(key => !before.has(key));
  }

  const logicalSurfaces = () => [...surfaces.values()].filter(surface => surface.id !== "physical" && !surface.figure.hidden);

  // A fitted camera follows the size of the layout; one the person moved stays.
  function forgetFit() {
    for (const id of ["logical", "isometric"]) if (cameras[id]?.intent !== "manual") delete cameras[id];
  }

  // Draws the shown logical layer again for another layout. Fit follows the new size; a camera the person moved keeps
  // its scale. The physical layer stays as it is.
  function redrawLogical(keepScroll) {
    planes = null;
    for (const surface of logicalSurfaces()) {
      if (cameras[surface.id]?.intent !== "manual") delete cameras[surface.id];
      clearSurface(surface, keepScroll);
      draw(surface);
      paint(surface);
      returnFocus(surface);
    }
  }

  // The same when the hidden surfaces change too, so that their cameras belong to the former layout. Without a new
  // selection to show, the scrolled place stays.
  function relayoutLogical(keepScroll = selection.id === null) {
    redrawLogical(keepScroll);
    for (const id of ["logical", "isometric"]) if (!logicalSurfaces().some(surface => surface.id === id)) delete cameras[id];
  }

  // Makes a change of the layout that keeps one point of it in its place on the screen, and the control that made the
  // change its focus.
  function anchored(pointOf, change) {
    const at = surface => {
      const point = pointOf(surface), camera = cameras[surface.id];
      if (!point || !camera) return null;
      const box = surface.canvas.getBoundingClientRect();
      return [0, 1].map(axis => [box.left, box.top][axis] + [box.width, box.height][axis] / 2 + (point[axis] - camera.center[axis]) * camera.scale);
    };
    const before = logicalSurfaces().map(surface => [surface, at(surface)]);
    change();
    for (const [surface, from] of before) {
      const to = at(surface);
      if (!from || !to) continue;
      const camera = cameras[surface.id];
      if (camera.intent === "manual") {
        cameras[surface.id] = { ...camera, center: camera.center.map((value, axis) => value + (to[axis] - from[axis]) / camera.scale) };
      } else {
        surface.viewport.scrollLeft += to[0] - from[0];
        surface.viewport.scrollTop += to[1] - from[1];
      }
      paint(surface);
    }
    for (const surface of logicalSurfaces()) scrollToFocus(surface);
  }

  // The person folds or opens groups.
  function regroup(next, anchor = null) {
    anchored(({ groups }) => groups.find(({ id }) => id === "logical")?.geometry.positions
      .get(composition.folded.has(anchor) ? anchor : composition.members.get(anchor)?.[0].id), () => {
      grouping = next;
      if (recompose()) relayoutLogical();
      showSummary();
    });
  }

  // The person shows or hides the summary lines under a band of groups, which take their room only while shown.
  function toggleLines({ id }, key) {
    anchored(({ signs }) => signs?.bands.find(band => band.key === key)?.centre, () => {
      if (!lined[id].delete(key)) lined[id].add(key);
      redrawLogical(true);
    });
  }

  // Whether the selection has changed the lines drawn over a closed band of groups.
  const linesMoved = () => logicalSurfaces().some(({ signs }) => signs?.bands.some(({ open, left, right, over }) => {
    const next = groupBand(composition, left, right, selection, frame.graph.logical.load).over;
    return !open && (next.size !== over.size || [...next.keys()].some(id => !over.has(id)));
  }));

  function toggleGroup(key) {
    regroup({ ...grouping, choices: new Map(grouping.choices).set(key, !composition.folded.has(key)) }, key);
  }

  const nameOf = id => isGroup(id) ? frame.graph.logical.groups.get(id)?.heading : JSON.parse(id)[1];

  // The request of a list: what the sign, frame, line or band with this id stands for in the drawn frame.
  function listRequest(id) {
    const cut = id.indexOf(":"), kind = id.slice(0, cut), key = id.slice(cut + 1);
    if (kind === "affected") {
      return { id, title: "Affected links", sections: [{ label: "Links", wires: true, options: { kind: "wire", affected: true } }] };
    }
    if (kind === "group") {
      const group = frame.graph.logical.groups.get(key);
      if (!group) return null;
      const own = () => !composition.foldable.has(key) || composition.locked.has(key) ? null
        : { label: composition.folded.has(key) ? "Expand group" : "Collapse group", run: () => toggleGroup(key) };
      return { id, title: group.heading, note: memberText({ members: composition.members.get(key) ?? [] }), own, sections: [
        { label: "Nodes", options: { group: endOf(key) } },
        { label: "Links inside", wires: true, options: { ends: [endOf(key), endOf(key)] } }] };
    }
    if (kind === "line") {
      const ends = JSON.parse(key), names = ends.map(nameOf);
      if (names.includes(undefined)) return null;
      return { id, title: names.join(" ↔ "), sections: [{ label: "Links", wires: true, options: { ends: ends.map(endOf) } }] };
    }
    const band = logicalSurfaces().flatMap(surface => surface.signs?.bands ?? []).find(item => item.key === key);
    return band ? { id, title: band.lines[0].text, note: band.lines.slice(1).map(({ text }) => text).join(" · "),
      rows: band.pairs.map(line => ({ label: line.ends.map(nameOf).join(" ↔ "), note: lineSays(line), request: listRequest(`line:${line.id}`) })) } : null;
  }

  function openList(id) {
    const request = listRequest(id);
    if (request) list.open(request);
  }

  // What a line says beyond its links: how many of them carry the load of the scope and how many the selection uses.
  function lineSays(line) {
    const related = relatedCount(line.wires, selection);
    return [lineText(line), line.counts.loaded ? `load on ${line.counts.loaded}` : "", related ? `${related} in the selection` : ""].filter(Boolean).join(", ");
  }

  // Only while groups are folded: outside signs the names stand on the diagram.
  function showSummary() {
    summary.hidden = !composition.folded.size;
    summary.replaceChildren();
    if (summary.hidden) return;
    const names = (label, items, ...rest) => {
      if (!items.length && !rest.length) return;
      summary.append(element("dt", {}, label), element("dd", {}, ...items.map(({ id, text }) => id && frame.index.objects.has(id)
        ? element("button", { class: "object-link", type: "button", "data-ref": id }, text) : element("span", {}, text)), ...rest));
    };
    const ends = addresses => addresses.map(address => ({ id: objectKey("node", address), text: address }));
    names("Demand S", ends(frame.sources));
    names("Demand D", ends(frame.destinations));
    const { items = [], total = 0, error = null } = frame.causeList ?? {};
    const missing = total - items.length;
    names("Causes", items, ...missing > 0 ? [element("span", { role: "status", class: "topology-summary-missing" },
      error ? `${missing} of ${total} causes could not be read. ${error}` : `Reading ${missing} more causes…`)] : []);
    const affected = frame.graph.logical.edges.filter(edge => edge.affected), fit = affected.length > 8 ? 6 : 8;
    names("Affected links", affected.slice(0, fit).map(({ id, label, endpoints }) => ({ id, text: endpoints || label.includes(" ↔ ")
      ? label : `${label} · ${keyRef(id).id.slice(1).join(" ↔ ")}` })), ...affected.length > fit ? [
      element("button", { class: "action", type: "button", "data-list": "affected:" }, `${affected.length - fit} more · open list`)] : []);
    summary.hidden = !summary.childElementCount;
  }

  // The state of the signs, lines and bands for this selection and demand; returns the outlines no text may meet.
  function paintSigns(surface, { x, y, scale }, obstacles, lines) {
    const { signs, lines: summaries, bands, unit, geometry } = surface.signs;
    const screen = ([px, py]) => [x + px * scale, y + py * scale];
    const textBox = (centre, width, height) => {
      const [cx, cy] = screen(centre), [dx, dy] = [width * scale / unit / 2, height * scale / unit / 2];
      return [[cx - dx, cy - dy], [cx + dx, cy - dy], [cx + dx, cy + dy], [cx - dx, cy + dy]];
    };
    const say = (item, button, text, about = "") => {
      button.setAttribute("aria-label", text);
      item.title.textContent = about ? `${text}\n${about}` : text;
    };
    const state = { sources: new Set(frame.sources.map(address => objectKey("node", address))),
      destinations: new Set(frame.destinations.map(address => objectKey("node", address))), selection,
      neighbours: selectionNeighbours(frame.graph.logical, selection) };
    const fills = [];
    for (const item of signs) {
      const marks = signMarks(item.sign, state);
      item.showMarks(marks, marks && measure(surface, marks) + dotStep);
      item.svg.toggleAttribute("data-related", relatedCount(item.sign.wires, selection) > 0);
      say(item, item.open, [...item.says, ...marks ? marks.split("  ") : []].join(", "), item.about);
      const outline = item.outline.map(screen);
      fills.push(outline);
      obstacles.push({ segments: outline.map((point, index) => [point, outline[(index + 1) % outline.length]]), pad: 1, owner: item.id, mark: true });
    }
    for (const item of bands) {
      fills.push(textBox(item.centre, item.width, item.height));
      if (!item.open) fills.push(item.outline.map(screen));
    }
    for (const item of summaries) {
      const related = relatedCount(item.line.wires, selection) > 0;
      item.svg.toggleAttribute("data-related", related);
      item.caption.textContent = `${related ? "◆ " : ""}${item.text}`;
      say(item, item.svg, `${item.line.ends.map(nameOf).join(" ↔ ")}: ${lineSays(item.line)}`);
      const tone = item.svg.getAttribute("data-tone");
      lines.push({ ...polyline(item.id, geometry.routes.get(item.id).map(screen)), stroke: related ? 4 : 3, highlighted: related || Boolean(tone) });
      fills.push(textBox(item.centre, item.width + 6, 18));
      for (const segments of item.cutShapes) obstacles.push({ segments: segments.map(pair => pair.map(screen)), pad: 1, owner: item.id, mark: true });
      for (const segments of item.arrowShapes) obstacles.push({ segments: segments.map(pair => pair.map(screen)), pad: related ? 2 : 1.5, owner: item.id, arrow: true });
    }
    return fills;
  }

  // The connectors of the isometric surface while groups are folded: from every sign and from the selection's nodes to
  // their drawn sites, past everything else. The paths are found once for the layout at its planned scale.
  function signConnectors(surface, { x, y, scale }) {
    const [logical, physical] = surface.groups, { signs, lines: summaries, bands, unit } = surface.signs, state = surface.signs;
    const flat = ([px, py]) => [px * unit, py * unit], low = ([px, py]) => [px * unit, py * unit + physical.offset];
    const box = ([cx, cy], width, height) => [[cx - width / 2, cy - height / 2], [cx + width / 2, cy - height / 2],
      [cx + width / 2, cy + height / 2], [cx - width / 2, cy + height / 2]];
    if (!state.paths) {
      const items = [
        ...signs.map(item => ({ id: item.id, points: item.outline.map(flat) })),
        ...summaries.map(item => ({ id: `text ${item.id}`, points: box(flat(item.centre), item.width, 16) })),
        ...bands.map(item => ({ id: `text ${item.key}`, points: box(flat(item.centre), item.width, item.height) })),
        ...logical.geometry.frames.flatMap(item => item.rows.map(outline => ({ id: `text ${item.key}`, points: outline.map(flat) }))),
        ...composition.nodes.map(node => ({ id: `text ${node.id}`,
          points: box(flat(logical.geometry.names.get(node.id)), measure(surface, node.group ? shortCaption(node) : node.label), 16) })),
        ...composition.nodes.map(node => ({ id: node.id, disc: [...flat(logical.geometry.positions.get(node.id)), 8] })),
        ...[...physical.geometry.positions].map(([id, point]) => ({ id, disc: [...low(point), Math.max(7.5, nodeFloor(unit)) * unit] })),
      ];
      state.trace = connectorPaths(items, bounds([...geometryPoints(logical.geometry).map(flat), ...geometryPoints(physical.geometry).map(low),
        ...items.flatMap(item => item.points ?? [])]));
      state.paths = new Map();
    }
    const edge = logical.geometry.box.bottom * unit + physical.offset / 2;
    const pathOf = (id, start, site) => {
      const key = JSON.stringify([id, site]);
      if (!state.paths.has(key)) {
        state.paths.set(key, state.trace(id, start, site, low(physical.geometry.positions.get(site)))
          ?.map(([px, py]) => ({ below: py > edge, point: [px / unit, (py - (py > edge ? physical.offset : 0)) / unit] })) ?? null);
      }
      return state.paths.get(key);
    };
    const targets = [
      ...signs.flatMap(({ id, sign, outline }) => sign.group.site === null ? [] : [[id, objectKey("physical", sign.group.site),
        flat(outline.reduce((lowest, point) => point[1] > lowest[1] ? point : lowest))]]),
      ...selection.pairs.filter(([node]) => logical.geometry.positions.has(node)).map(([node, site]) => [node, site, flat(logical.geometry.positions.get(node))]),
    ];
    return targets.filter(([, site]) => physical.geometry.positions.has(site)).flatMap(([id, start, at]) => {
      const path = pathOf(id, at, start);
      return path ? [{ id, site: start, points: path.map(({ below, point }) => [x + point[0] * scale, y + point[1] * scale + (below ? physical.offset : 0)]) }] : [];
    });
  }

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
    const dense = surface.dense && scale < 1.1 && !surface.signs;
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
    const required = (surface.rows || surface.loose) && requiredObjects();
    if (surface.rows) showBands(surface, required);
    const obstacles = [];
    const labels = [];
    // The drawn outlines rowPlacer keeps text and leaders off.
    const shapes = surface.rows ? obstacles : surface.loose ? [] : null;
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
      if (shapes) {
        // Declared rows, and names without rows, keep text and leaders off the drawn outlines: the node disc with its stroke, the strokes of
        // failure cuts and of arrows (П4).
        const toScreen = ([px, py]) => [x + px * scale, y + py * scale + offset];
        if (node) {
          glyph.rim = (glyph.rows ? surface.rows.radius : Math.max(7.5, floor) * scale) + 1;
          shapes.push({ disc: [...toScreen(points[0]), glyph.rim], owner: id, node: true });
        }
        // Every drawn arrow counts, also on a dense canvas.
        for (const segments of glyph.cutShapes ?? []) shapes.push({ segments: segments.map(pair => pair.map(toScreen)), pad: 1, owner: id, mark: true });
        for (const segments of glyph.arrowShapes ?? []) shapes.push({ segments: segments.map(pair => pair.map(toScreen)), pad: stroke / 2, owner: id, arrow: true });
        // The whole drawn axis: chords where they are that axis, else the curve as near as the final check needs.
        if (chords) lines.push({ ...polyline(id, glyph.drawn ? chords.map(toScreen) : flatten(glyph.curve.map(toScreen), drawnSlack / 4)), stroke,
          highlighted: current || related || tone === "active" || tone === "failed" });
      }
      if (surface.rows) continue;
      const protectedPoints = arrowPoints?.length && (current || !surface.dense) ? [...points, ...arrowPoints] : points;
      const radius = obstacleRadius(node, floor, scale);
      for (const [index, [px, py]] of protectedPoints.entries()) {
        const box = labelBox(x + px * scale, y + py * scale + offset, radius, radius);
        box.owner = id;
        // Text keeps off arrows; a leader may pass them, but not a node or a failure mark (П4).
        box.arrow = index >= points.length;
        if (box.left < width && box.right > 0 && box.top < height && box.bottom > 0) obstacles.push(box);
      }
      if (chords && !shapes) {
        lines.push({ ...polyline(id, chords.map(([px, py]) => [x + px * scale, y + py * scale + offset])),
          highlighted: current || related || tone === "active" || tone === "failed" });
      }
      const failed = tone === "failed";
      const needed = required?.has(id) && !node && overlaps(lines.at(-1), { left: 0, top: 0, right: width, bottom: height });
      if (!node && !current && !related && !failed && !needed && (dense || surface.focused && planLayers === "active")) continue;
      const route = Boolean(bundleCurve && (current || related));
      if (route) glyph.alternates ??= [.38, .62, .28, .72].map(t => splitCurve(bundleCurve, t)[1][0]);
      const priority = current ? 0 : end ? 1 : route ? 2 : related ? 3 : failed && node ? 4 :
        demandEnds.has(id) ? 5 : failed ? 6 : node ? 7 : 8;
      const anchorX = Number(label.getAttribute("x")), anchorY = Number(label.getAttribute("y"));
      if (!route && !needed && (x + anchorX * scale < 0 || x + anchorX * scale > width ||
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
        halfHeight: current || roomy ? 10 : 9, alternates: route ? glyph.alternates : undefined });
    }
    const fills = surface.signs ? paintSigns(surface, { x, y, scale }, obstacles, lines) : [];
    let connected = false;
    const connect = (node, site, route) => {
      connected = true;
      lines.push(polyline(null, route));
      for (let i = 1; i < route.length; i++) {
        connectors.append(svgElement("line", { class: "topology-connector", "data-node": node, "data-site": site,
          x1: route[i - 1][0], y1: route[i - 1][1], x2: route[i][0], y2: route[i][1] }));
      }
    };
    if (groups.length === 2 && surface.signs) {
      for (const { id, site, points } of signConnectors(surface, { x, y, scale })) connect(id, site, points);
    } else if (groups.length === 2) {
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
        const ends = [[x + a[0] * scale, y + a[1] * scale], [x + b[0] * scale, y + b[1] * scale + physical.offset]];
        const route = logical.rows ? connectorRoute(ends, gap, centres.filter(([id]) => id !== node && id !== site), width)
          : ends;
        connect(node, site, route);
      }
    }
    surface.keyItems.site.hidden = !connected;
    if (surface.rows) {
      // A canvas wider or taller than its viewport first shows the selection, else the start, else the top node.
      if (!surface.scrolled && surface.keep) {
        [surface.viewport.scrollLeft, surface.viewport.scrollTop] = surface.keep;
        surface.keep = null;
        surface.scrolled = true;
      } else if (!surface.scrolled) {
        const items = [...glyphs.filter(glyph => glyph.node && !glyph.svg.hasAttribute("data-band-hidden"))
          .map(({ id, points: [point], offset }) => ({ id, point, offset })),
        ...(surface.signs?.signs ?? []).map(({ id, centre }) => ({ id, point: centre, offset: 0 }))];
        const { from } = frame.graph.logical.edges.find(({ id }) => id === selection.id) ?? {};
        const target = [selection.id, from, composition.itemOf.get(frame.graph.logicalStart)]
          .map(id => items.find(item => item.id === id)).find(Boolean) ??
          items.reduce((top, item) => !top || item.point[1] + item.offset < top.point[1] + top.offset ? item : top, null);
        if (target) {
          const [px, py] = [x + target.point[0] * scale, y + target.point[1] * scale + target.offset];
          surface.viewport.scrollLeft = Math.max(0, px - surface.viewport.clientWidth / 2);
          surface.viewport.scrollTop = Math.max(0, py - visibleHeight(surface) / 3);
        }
        surface.scrolled = true;
      }
      paintRows(surface, { x, y, scale }, width, height, obstacles, lines, required, fills);
      orderControls(surface);
      return;
    }
    labels.sort((a, b) => a.priority - b.priority);
    const placed = visibleLabels(labels, { x, y, scale }, width, height, obstacles, lines);
    const loose = surface.loose && paintLoose(surface, { x, y, scale }, width, height, shapes, lines, required, labels, placed);
    if (surface.loose && !loose) {
      paint(surface);
      return;
    }
    for (const { label: item, x: labelX, y: labelY } of loose ?? placed) {
      item.label.setAttribute("transform",
        `translate(${labelX} ${labelY}) scale(${1 / scale}) translate(${-item.x} ${-item.y})`);
      item.label.removeAttribute("data-label-hidden");
    }
    orderControls(surface);
  }

  // The leader of a label from its object, given in screen px: a straight one is a line, one with a turn a polyline.
  function drawLeader(glyph, leader, { x, y, scale }) {
    const kind = leader.length === 2 ? "line" : "polyline";
    if (glyph.leader?.localName !== kind) {
      glyph.leader?.remove();
      glyph.leader = svgElement(kind, { class: "topology-row-leader", "aria-hidden": "true", fill: "none" });
      glyph.svg.insertBefore(glyph.leader, glyph.label);
    }
    const points = leader.map(([px, py]) => [(px - x) / scale, (py - y - glyph.offset) / scale]);
    if (kind === "line") {
      const [[x1, y1], [x2, y2]] = points;
      for (const [name, value] of Object.entries({ x1, y1, x2, y2 })) glyph.leader.setAttribute(name, value);
    } else glyph.leader.setAttribute("points", points.map(point => point.join(",")).join(" "));
    glyph.leader.removeAttribute("hidden");
  }

  // Places the required wires, each by its name or its key: the two are variants of one label, chosen together. The
  // selected wire is placed first, alone, so no other wire takes the room of its name. Keys are numbered after the
  // `count` taken before and measured in the face of their label. Returns the pairs of a label, or its key, and its spot
  // and the wires left without either.
  function placeWires(surface, placer, wires, count) {
    if (wires.length) releaseLater(surface.repeat);
    const keyOf = (label, order) => {
      const text = String(count + 1 + order);
      return { ...label, text, key: true, ink: label.inkOf(text) };
    };
    const joined = placer.joint(wires.filter(label => label.id === selection.id), keyOf);
    const keyed = [...joined.values()].filter(({ key }) => key).length;
    const rest = placer.joint(wires.filter(label => label.id !== selection.id),
      (label, order) => keyOf(label, keyed + order), surface.repeat);
    for (const [label, result] of rest) joined.set(label, result);
    const found = wires.filter(label => joined.has(label)).map(label => [label, joined.get(label)]);
    const placed = found.filter(([, { key }]) => !key).map(([label, { spot }]) => [label, spot]);
    // The keys placed take the numbers that follow in the order they were asked for; a key keeps the number it was
    // measured with when the next number would take other room.
    let last = count;
    for (const { variant, spot } of found.map(([, result]) => result).filter(({ key }) => key)
      .sort((p, q) => Number(p.variant.text) - Number(q.variant.text))) {
      const next = String(last + 1), ink = variant.inkOf(next);
      const same = ["left", "right", "top", "bottom"].every(side => ink[side] === variant.ink[side]);
      const text = same ? next : variant.text;
      last = Number(text);
      placed.push([{ ...variant, text }, spot]);
    }
    // A wire no pass leads out from takes a straight leader, as a node does, the selected one first; not a wire of
    // declared rows, whose passes lie between its own columns.
    const missed = wires.filter(label => !joined.has(label)).sort((p, q) => (q.id === selection.id) - (p.id === selection.id)).filter(label => {
      if (label.rows) return true;
      for (const variant of [label, keyOf(label, last - count)]) {
        const spot = placer.led(variant);
        if (!spot) continue;
        placed.push([variant, spot]);
        if (variant.key) last++;
        return false;
      }
      return true;
    });
    return { placed, missed };
  }

  // The full name of an object in the row of its key: a logical wire with both of its ends.
  function fullName({ id, item }) {
    const [kind, , from, to] = JSON.parse(id);
    return kind !== "wire" || item.label.includes(" ↔ ") ? item.label : `${item.label} · ${from} ↔ ${to}`;
  }

  // A logical layer without rows (П2–П4, В1, В4), the physical plane beside it and the physical plan alone, over the
  // usual places of their labels. Required names that are good there stay. Each other required node takes the first clean
  // place, else a key, else a key with a leader; the required wires follow (placeWires), then the nodes that stand for
  // the heading of their group. An optional name stays only on a clean place (В5), else the first and last node of each
  // group or layer look for another clean one at once (В2), the other nodes next, then the wires (П6), and the nodes
  // left take what is free. A group keeps a frame only where the frame holds its nodes, their names and its heading and meets
  // no other text or node. Keys, required objects without a place and groups without a frame are listed under the
  // diagram. Returns the labels to show, or null when the canvas is to be painted again at another height or order,
  // which the required nodes decide before any optional name is placed.
  function paintLoose(surface, camera, width, height, obstacles, lines, required, labels, placed) {
    const { x, y, scale } = camera, rows = [], leaders = [];
    const logical = new Map(frame.graph.logical.nodes.map(node => [node.id, node]));
    const glyphs = new Map(surface.glyphs.map(glyph => [glyph.id, glyph])), discs = new Map(obstacles.filter(item => item.node).map(item => [item.owner, item.disc]));
    const placer = rowPlacer({ width, height, obstacles, lines, frames: [], fills: [] });
    // A text is measured at the size it is drawn with: the browser rounds its height for that size.
    for (const { label } of labels) label.setAttribute("transform", `scale(${1 / scale})`);
    // The size of a name depends on the selection and on the room of the canvas.
    const variant = id => `${id === selection.id} ${surface.canvas.hasAttribute("data-roomy")}`;
    const inkAt = ({ label, box }) => {
      const ink = textInk(glyphs.get(label.id), label.label, glyphs.get(label.id).shownCaption, variant(label.id));
      const [px, py] = [(box.left + box.right) / 2, (box.top + box.bottom) / 2];
      return { left: px + ink.left, right: px + ink.right, top: py + ink.top, bottom: py + ink.bottom };
    };
    const nodeLabel = label => {
      const [cx, cy, touch] = discs.get(label.id);
      return { kind: "node", id: label.id, owner: label.id, center: [cx, cy], touch };
    };
    const isNode = ({ id }) => glyphs.get(id).node, routes = new Map(lines.map(line => [line.id, line.points]));
    const kept = spot => {
      const { label } = spot, ink = inkAt(spot);
      return placer.keep({ ...isNode(label) ? nodeLabel(label) : { kind: "wire", id: label.id }, required: required.has(label.id) }, ink);
    };
    const shown = placed.filter(spot => required.has(spot.label.id) && kept(spot));
    const named = new Set(shown.map(({ label }) => label.id));
    const show = (label, text, spot) => {
      const glyph = glyphs.get(label.id);
      if (glyph.shownCaption !== text) {
        label.label.firstChild.nodeValue = glyph.shownCaption = text;
        glyph.textWidth = undefined;
      }
      shown.push({ label, box: spot.box, x: (spot.x - x) / scale, y: (spot.y - y - label.offset) / scale });
      named.add(label.id);
      if (!spot.leader) return;
      drawLeader(glyph, spot.leader, camera);
      leaders.push({ id: label.id, box: bounds(spot.leader) });
    };
    const text = (label, value) => ({ ...nodeLabel(label), ink: textInk(glyphs.get(label.id), label.label, value, variant(label.id)) });
    // The greatest key number taken; a key may keep a greater number than the count of rows, and a row may have none.
    let last = 0;
    const keyRow = (key, name) => {
      if (key) last = Number(key);
      rows.push(element("li", key ? { "data-key": key } : {}, ...key ? [element("span", { class: "topology-key-mark" }, key), " "] : [], name));
    };
    const missed = [], placeRequired = label => {
      const glyph = glyphs.get(label.id), key = String(last + 1), name = placer.place({ ...text(label, glyph.caption), required: true });
      const spot = name ?? placer.place({ ...text(label, key), key: true }) ?? placer.led(text(label, key));
      if (spot) show(label, name ? glyph.caption : key, spot);
      if (name) return;
      if (!spot) missed.push(label.id);
      keyRow(spot && key, fullName(glyph));
    };
    const open = wanted => labels.filter(label => isNode(label) && !named.has(label.id) && !missed.includes(label.id) && wanted(label));
    // The required nodes go first, so their rows open the list, then the required wires, then the nodes that stand for
    // the heading of their group (П4); the nodes that earlier attempts left without a key lead.
    const first = [...surface.sized?.first ?? []];
    open(({ id }) => first.includes(id)).sort((a, b) => first.indexOf(a.id) - first.indexOf(b.id)).forEach(placeRequired);
    const own = requiredObjects(false);
    open(({ id }) => own.has(id)).forEach(placeRequired);
    const wires = placeWires(surface, placer, labels.filter(label => !isNode(label) && required.has(label.id) && !named.has(label.id)).map(label => {
      const glyph = glyphs.get(label.id), inkOf = value => textInk(glyph, label.label, value, variant(label.id));
      return { kind: "wire", id: label.id, owner: label.id, required: true, text: glyph.caption, ink: inkOf(glyph.caption), inkOf,
        route: routes.get(label.id), full: fullName(glyph), label };
    }), last);
    const showWire = ([{ label, text, key, full }, spot]) => {
      show(label, text, spot);
      if (key) keyRow(text, full);
    };
    wires.placed.forEach(showWire);
    for (const { full } of wires.missed) keyRow(null, full);
    open(({ id }) => required.has(id)).forEach(placeRequired);
    // The physical plan keeps its canvas and camera; the list of its keys follows it on the page.
    const resized = surface.id !== "physical";
    if (resized && sizeLoose(surface, height, missed)) return null;
    const runs = [...composition.members.values(), frame.graph.logical.nodes.filter(node => !node.group), frame.graph.physical.nodes]
      .map(nodes => nodes.map(({ id }) => id));
    const outer = new Set(runs.flatMap(ids => [ids[0], ids.at(-1)]));
    const order = new Map(spreadOrder(runs, runs.map(() => 2)).map((id, index) => [id, index])), rank = ({ label }) => order.get(label.id) ?? order.size;
    // Room only shrinks within a paint, so a node without a place is not tried again with the same text.
    const tried = new Set();
    const again = label => {
      const glyph = glyphs.get(label.id), caption = glyph.shownCaption, ink = textInk(glyph, label.label, caption, variant(label.id));
      const spot = placer.place(glyph.node ? { ...text(label, caption), around: true }
        : { kind: "wire", id: label.id, ink, route: routes.get(label.id) });
      if (spot) show(label, caption, spot);
      else if (caption === glyph.caption) tried.add(label.id);
    };
    const moved = [];
    for (const spot of placed.filter(({ label }) => !required.has(label.id)).sort((a, b) => rank(a) - rank(b))) {
      const { label } = spot;
      if (kept(spot)) {
        shown.push(spot);
        named.add(label.id);
      } else if (outer.has(label.id)) again(label);
      else moved.push(label);
    }
    moved.filter(isNode).forEach(again);
    moved.filter(label => !isNode(label)).forEach(again);
    for (const label of open(({ id }) => !required.has(id) && !tried.has(id))) {
      const spot = placer.place({ ...text(label, glyphs.get(label.id).caption), around: true });
      if (spot) show(label, glyphs.get(label.id).caption, spot);
    }
    // Frames lie in the plan: the smallest plan rectangle around what the group must hold, drawn as its projection.
    const project = surface.id === "isometric" ? planes.logical.project : point => point, origin = project([0, 0]);
    const axes = { x: project([1, 0]).map((value, axis) => value - origin[axis]), y: project([0, 1]).map((value, axis) => value - origin[axis]) };
    const around = box => {
      const plan = bounds([[box.left, box.top], [box.right, box.top], [box.right, box.bottom], [box.left, box.bottom]]
        .map(([px, py]) => unproject(axes, [(px - x) / scale - origin[0], (py - y) / scale - origin[1]])));
      return { plan, corners: [[plan.left, plan.top], [plan.right, plan.top], [plan.right, plan.bottom], [plan.left, plan.bottom]].map(project) };
    };
    const union = boxes => ({ left: Math.min(...boxes.map(box => box.left)), right: Math.max(...boxes.map(box => box.right)),
      top: Math.min(...boxes.map(box => box.top)), bottom: Math.max(...boxes.map(box => box.bottom)) });
    const pieces = [...[...discs].map(([id, [cx, cy, r]]) => ({ id, box: labelBox(cx, cy, r + 2, r + 2) })),
      ...shown.map(({ label, box }) => ({ id: label.id, box })), ...leaders];
    const ends = id => {
      const { from, to } = glyphs.get(id).item;
      return (from === undefined ? [id] : [from, to]).map(end => logical.get(end)?.group);
    };
    const framed = [];
    for (const item of surface.loose) {
      const own = union(pieces.filter(({ id }) => logical.has(id) && ends(id)[0] === item.key).map(({ box }) => box));
      // The label of a wire that leaves the group may lie on its frame, as over declared rows.
      const foreign = pieces.filter(({ id }) => !ends(id).includes(item.key)), room = item.fold ? controlSize : 0, half = (measure(surface, item.heading) + room) / 2;
      const middle = (own.left + own.right) / 2, sides = [own.left + half, middle, own.right - half];
      const levels = [own.top + 9, (own.top + own.bottom) / 2, own.bottom - 7];
      let found = null;
      const spot = placer.place({ kind: "heading", id: item.key, required: true, ink: { left: -half, right: half, top: -9, bottom: 7 },
        slots: [...[own.top - 9, own.bottom + 12].flatMap(at => sides.map(side => [side, at])),
          ...[own.left - half - 4, own.right + half + 4].flatMap(side => levels.map(at => [side, at]))],
        accept(box) {
          found = around(union([own, box]));
          const drawn = found.corners.map(([px, py]) => [x + px * scale, y + py * scale]);
          return drawn.every(([px, py]) => px >= 1 && px <= width - 1 && py >= 1 && py <= height - 1) &&
            !framed.some(({ plan }) => overlaps(plan, found.plan)) && !foreign.some(({ box }) => boxMeets(box, drawn));
        } });
      for (const part of [item.path, item.label, item.fold]) part?.toggleAttribute("data-label-hidden", !spot || part === item.fold && composition.locked.has(item.key));
      if (!spot) {
        rows.push(element("li", {}, element("button", { class: "object-link", type: "button", "data-list": `group:${item.key}` }, item.heading),
          ...item.fold && !composition.locked.has(item.key)
            ? [element("button", { class: "action", type: "button", "data-fold": item.key, "aria-label": `Collapse ${item.heading}` }, "Collapse")] : []));
        continue;
      }
      framed.push(found);
      const at = ([px, py]) => [(px - x) / scale, (py - y) / scale];
      item.path.setAttribute("d", `M ${found.corners.map(point => point.join(" ")).join(" L ")} Z`);
      item.label.setAttribute("transform", place(at([spot.x + room / 2, spot.y]), scale));
      item.fold?.setAttribute("transform", place(at([spot.x - half + room / 2, spot.y]), scale));
    }
    // A list painted again keeps the focus on the same control.
    const active = surface.keyList.contains(document.activeElement) ? document.activeElement : null;
    surface.keyList.replaceChildren(...rows);
    surface.keyList.hidden = !rows.length;
    fitList(surface.keyList);
    if (active) (surface.keyList.querySelector(controlSelector(active.dataset)) ?? surface.canvas).focus({ preventScroll: true });
    if (resized) fitLoose(surface, height, rows.length ? surface.keyList.getBoundingClientRect().height : 0);
    return shown;
  }

  // The canvas of a layer without rows and the list of its keys share the visible area (В1). The canvas never gives up
  // its usual height for the list; what does not fit scrolls, each on its own. Required nodes left without a key go
  // first in the next of at most eight attempts. While some still have none, the canvas grows by a quarter of its way
  // to the visible height, with two attempts at each step. So a selection in a drawing takes at most 16 attempts, made
  // once; the first with the fewest such nodes stays. True when the canvas is to be painted again.
  function sizeLoose(surface, height, missed) {
    const { canvas, viewport, id } = surface, state = `${selection.id} ${viewport.clientWidth}`;
    if (surface.sized?.state !== state) surface.sized = { state, tried: [], first: new Set(), done: false };
    const { sized } = surface, { tried, first } = sized;
    if (!sized.done && cameras[id].intent !== "manual") {
      // Another selection starts from the usual height, not from the one the last selection has left.
      if (!tried.length && canvas.style.height) {
        canvas.style.removeProperty("height");
        return true;
      }
      tried.push({ height, first, missed: missed.length });
      const rest = missed.filter(node => !first.has(node)), usual = tried[0].height, limit = visibleHeight(surface);
      const here = tried.filter(item => item.height === height).length;
      let next = null;
      if (rest.length && here < (height === usual ? 8 : 2)) next = { height, first: new Set([...rest, ...first]) };
      else if (missed.length && height < limit - 1) next = { height: Math.min(limit, height + Math.max(1, (limit - usual) / 4)), first };
      else {
        sized.done = true;
        next = tried.reduce((best, item) => item.missed < best.missed ? item : best);
      }
      sized.first = next.first;
      if (Math.abs(next.height - height) >= 1 || next.first !== first) {
        canvas.style.height = `${next.height}px`;
        return true;
      }
    }
    return false;
  }

  // Shares the visible area between the canvas and a list of this height.
  function fitLoose(surface, height, list) {
    const { viewport, keyList } = surface;
    const room = Math.min(visibleHeight(surface), visibleBottom() - viewport.getBoundingClientRect().top);
    let floor = Math.max(listFloor, room - height);
    if (list > floor) {
      // A scrolled list shows its tallest row whole above the line that says more follows.
      const top = keyList.getBoundingClientRect().top - keyList.scrollTop, rows = [...keyList.children].map(row => row.getBoundingClientRect());
      floor = Math.max(floor, Math.ceil(rows[0].top - top + Math.max(...rows.map(row => row.height)) + parseFloat(getComputedStyle(keyList).lineHeight)));
    }
    const shown = Math.min(list, floor);
    fitList(keyList, shown);
    viewport.style.maxHeight = `${Math.max(120, room - shown)}px`;
  }

  // Tab reaches every control on the canvas, also past the visible part of a scrolled one, which then scrolls to it;
  // a control the camera has moved off the canvas or whose text is hidden takes no Tab. Link bands keep their own order.
  function orderControls(surface) {
    const canvas = surface.canvas.getBoundingClientRect();
    const seen = [...surface.scene.querySelectorAll('[role="button"]:not(.topology-band-control)')].map(item => {
      const box = item.getBoundingClientRect();
      return [item, box.width > 0 && overlaps(box, canvas) && !item.closest("[data-label-hidden], [data-band-hidden]")];
    });
    for (const [item, on] of seen) item.setAttribute("tabindex", on ? "0" : "-1");
  }

  // The control with the same purpose after the drawing or a list is made again.
  const controlSelector = dataset => {
    const name = ["fold", "lines", "list"].find(name => dataset[name] !== undefined);
    return `[data-${name}="${CSS.escape(dataset[name])}"]`;
  };
  const shownControls = (holder, selector) => [...holder.querySelectorAll(selector)].filter(item =>
    item.matches('[role="button"], button') && item.getClientRects().length && !item.closest("[data-label-hidden], [data-band-hidden]"));

  // The control focused before the surface was drawn again takes the focus back, on the canvas or in the list under it;
  // a fold control without a place leaves it to the heading of its group, and at last to the canvas.
  function returnFocus(surface) {
    const { focusControl: dataset, figure, canvas } = surface;
    surface.focusControl = null;
    if (!dataset || document.activeElement && document.activeElement !== document.body) return;
    const group = dataset.fold === undefined ? [] : shownControls(figure, controlSelector({ list: `group:${dataset.fold}` }));
    (shownControls(figure, controlSelector(dataset))[0] ?? group[0] ?? canvas).focus({ preventScroll: true });
  }

  // Brings the focused control of a canvas into the window by scrolling inside it, and a canvas the person has moved
  // also by its camera; the scale stays.
  function scrollToFocus(surface) {
    const { canvas, viewport, id } = surface, target = document.activeElement;
    if (target === canvas || !canvas.contains(target)) return;
    const shift = () => {
      const own = target.getBoundingClientRect(), view = viewport.getBoundingClientRect();
      const along = (low, high, from, to) => low < from || high - low > to - from ? low - from : Math.max(0, high - to);
      return [along(own.left - 8, own.right + 8, view.left, view.left + viewport.clientWidth),
        along(own.top - 8, own.bottom + 8, view.top, view.top + viewport.clientHeight)];
    };
    const [dx, dy] = shift();
    viewport.scrollLeft += dx;
    viewport.scrollTop += dy;
    const rest = shift(), camera = cameras[id];
    if (camera?.intent !== "manual" || !rest.some(value => Math.abs(value) > 1)) return;
    cameras[id] = { ...camera, center: camera.center.map((value, axis) => value + rest[axis] / camera.scale) };
    paint(surface);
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

  // The ink rectangle of a text about its anchor in screen px, as the browser lays it out (baseline included).
  function textInk(holder, element, text, variant = false) {
    holder.inks ??= new Map();
    const key = `${variant}\n${text}`;
    if (!holder.inks.has(key)) {
      const drawn = element.firstChild.nodeValue;
      element.firstChild.nodeValue = text;
      const box = element.getBBox(), ax = Number(element.getAttribute("x")), ay = Number(element.getAttribute("y"));
      holder.inks.set(key, { left: box.x - ax, right: box.x + box.width - ax, top: box.y - ay, bottom: box.y + box.height - ay });
      element.firstChild.nodeValue = drawn;
    }
    return holder.inks.get(key);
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
    const own = placements[id];
    const physical = iso ? projectPlane(own.physical, 0) : null;
    const physicalWidth = physical ? physical.box.right - physical.box.left : 0;
    const scale = physicalWidth ? Math.min(1.85, (width - pad) / physicalWidth) : 1;
    const below = physical ? (physical.box.bottom - physical.box.top + 18) * scale + planeGap : 0;
    const visible = visibleHeight(surface);
    const nodes = new Map(graph.nodes.map(node => [node.id, node]));
    const members = new Map();
    for (const node of graph.nodes) if (node.group) members.set(node.group, (members.get(node.group) ?? 0) + 1);
    const captions = wireCaptions(graph.edges);
    const affected = graph.edges.flatMap((edge, index) => edge.affected ? [captions[index]] : []);
    // Beside signs a heading keeps room for the control that folds its group. The detailed layout has none for it: there
    // the control takes what the names leave free (В2).
    const heading = key => measure(surface, graph.groups.get(key).heading) + (composition.folded.size && composition.foldable.has(key) ? controlSize : 0);
    const metrics = {
      axes: rowAxes[iso ? "isometric" : "plan"], heading, selection, lined: lined[id],
      // A node keeps its short caption only inside a drawn frame, a group of two or more (В4).
      measure: text => measure(surface, text),
      caption: node => measure(surface, members.get(nodes.get(node).group) > 1 ? shortCaption(nodes.get(node)) : nodes.get(node).label),
    };
    const folded = composition.folded.size > 0, mapGeometry = folded ? mapOverview : mapRows;
    const layout = folded ? overviewLayout({ ...graph, mode: frame.mode }, composition, foldedPlan, metrics, { width: width - pad }) : rowLayout({ ...graph, mode: frame.mode }, own.logical.parts, metrics,
      // Affected links are required in every state of the frame, so their names are reserved before Fit: a line
      // each, and corridors that hold the longest beside the arrows and marks at both ends.
      { width: width - pad, visible: visible - pad - below, base: base - pad - below, lines: affected.length,
        wire: Math.max(0, ...affected.map(caption => measure(surface, caption, surface.wireRuler))) + 2 * (labelPad + sideGap) });
    let geometry = iso ? mapGeometry(layout, point => isometric(point).map(value => value / scale)) : layout;
    const box = bounds(geometry.extent);
    if (iso) {
      const [dx, dy] = [-(box.left + box.right) / 2, -box.top];
      geometry = mapGeometry(geometry, ([px, py]) => [px + dx, py + dy]);
      geometry.box = { left: box.left + dx, right: box.right + dx, top: 0, bottom: box.bottom - box.top };
      planes = { logical: geometry, physical: physical && projectPlane(own.physical, geometry.box.bottom + 18) };
    }
    const [contentWidth, contentHeight] = [layout.size[0], layout.size[1] + below];
    canvas.style.height = `${Math.max(base, contentHeight + pad)}px`;
    if (contentWidth + pad > width) canvas.style.width = `${contentWidth + pad}px`;
    return { geometry, scale, width, nodes };
  }

  // The heading of a frame opens the list of its group; beside it stands the control that folds the group.
  function frameHeading(key, heading) {
    return { label: svgElement("text", { class: "topology-label topology-heading", x: 0, y: 0, role: "button", tabindex: "0",
      "data-list": `group:${key}`, "aria-haspopup": "true", "aria-label": `Group ${heading}` }, heading),
    fold: composition.foldable.has(key) ? foldControl(key, heading, true) : null };
  }

  function drawSigns(surface, geometry, unit) {
    const roles = new Map();
    for (const { role } of frame.graph.logical.nodes) if (!roles.has(role)) roles.set(role, roles.size);
    surface.signs = { unit, signs: geometry.signs.map(item => drawSign(item, unit, roles)),
      lines: geometry.lines.map(item => drawSummary(item, geometry.curves.get(item.id), composition, unit)),
      bands: geometry.groupBands.map(item => drawGroupBand(item, unit)), geometry, paths: null };
    return surface.signs;
  }

  // The frames of a layer without rows; paintLoose gives them their outline.
  function looseFrames(surface, graph, group) {
    surface.viewport.toggleAttribute("data-loose", true);
    surface.loose = [...composition.members].filter(([, nodes]) => nodes.length > 1).map(([key]) => {
      const { heading } = graph.groups.get(key);
      const path = svgElement("path", { class: "topology-frame", "data-list": `group:${key}` }, svgElement("title", {}, heading));
      group.append(path);
      return { key, heading, path, ...frameHeading(key, heading) };
    });
    return surface.loose.flatMap(item => [item.label, item.fold].filter(Boolean));
  }

  // The canvas height a logical plan starts with, read from a hidden figure so that no plan has to be open.
  function planHeight(dense) {
    const canvas = svgElement("svg", { class: "topology-canvas" });
    const figure = element("figure", { class: "topology", "data-layer": "logical", hidden: "" }, canvas);
    figure.toggleAttribute("data-dense", dense);
    panels.append(figure);
    const height = parseFloat(getComputedStyle(canvas).height);
    figure.remove();
    return height;
  }

  // The layout of a layer on a surface, made once for the proportion it is first asked for.
  function layoutOn(id, layer, proportion) {
    const own = placements[id] ??= {};
    if (own[layer]) return own[layer];
    const graph = frame.graph[layer], start = frame.graph[`${layer}Start`];
    // Declared rows are laid out for the size of the surface, so only their parts are kept here.
    const parts = layer === "logical" && rowParts(graph.nodes, graph.edges, start);
    if (parts) return own[layer] = { parts };
    const aspect = aspects[planeKey(id, layer)] ??= Math.max(.75, Math.round(proportion * 4) / 4);
    return own[layer] = layoutTopology(graph.nodes, graph.edges, start, aspect, frame.mode === "neighborhood");
  }

  // The centre of a plan camera on the isometric plane of its layer. The two surfaces place the nodes apart, so the
  // centre keeps its offset from the node nearest to it on the plan. Null without a plan both share, as with declared
  // rows, or without the proportion of the plan.
  function planCentre(layer, center) {
    if (!planes[layer]?.project || !aspects[planeKey(layer, layer)]) return null;
    const own = placements.isometric[layer].positions;
    let nearest = Infinity, shift;
    for (const [id, point] of layoutOn(layer, layer).positions) {
      const distance = Math.hypot(point[0] - center[0], point[1] - center[1]);
      if (distance < nearest) [nearest, shift] = [distance, own.get(id).map((value, axis) => value - point[axis])];
    }
    return planes[layer].project(center.map((value, axis) => value + shift[axis]));
  }

  function draw(surface) {
    const { id, canvas, scene, connectors } = surface;
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height || surface.groups.length) return;
    const shown = id === "isometric" ? layers : [id];
    const folded = shown.includes("logical") && composition.folded.size > 0;
    if (folded && !foldedPlan) {
      const { logical, logicalStart } = frame.graph;
      const parts = rowParts(logical.nodes, logical.edges, logicalStart);
      foldedPlan = parts ? { parts } : foldedOrder(compose(logical, { overview: true }), logicalStart, orderRanks);
    }
    // The physical plane of an isometric scene keeps the layout of a plan, and so does the logical one of a sparse
    // scene; the tall canvas would pack them anew.
    const plan = id === "isometric" ? planHeight(surface.dense) : height;
    for (const layer of shown) {
      if (layer === "physical" || !folded) layoutOn(id, layer, width / (layer === "physical" || !surface.dense ? plan : height));
    }
    const own = placements[id];
    const rows = folded || shown.includes("logical") && own.logical.parts ? rowGeometry(surface) : null;
    if (id === "isometric" && !planes) {
      const logical = projectPlane(own.logical, 0);
      planes = { logical, physical: projectPlane(own.physical, logical ? logical.box.bottom + 18 : 0) };
    }
    const stacked = id === "isometric" && planes.logical && planes.physical;
    surface.rows = rows && { ...rows.geometry, width: rows.width, frames: [], bands: [] };
    for (const layer of shown) {
      // Nodes and wires inside signs and under summary lines are not drawn one by one.
      const graph = folded && layer === "logical" ? { ...frame.graph.logical, nodes: composition.nodes, edges: composition.edges } : frame.graph[layer];
      const geometry = id === "isometric" ? planes[layer] : layer === "logical" && rows ? rows.geometry : own[layer];
      if (!geometry?.positions.size) continue;
      const offset = stacked && layer === "physical" ? planeGap : 0;
      const group = svgElement("g", { "data-plane": layer });
      const rowGroup = Boolean(geometry.rows);
      if (id === "isometric") {
        const { left, right, top, bottom } = geometry.box;
        group.append(svgElement("rect", { class: "topology-plane", x: left - 12, y: top - 4,
          width: right - left + 24, height: bottom - top + 8, rx: 5 }));
      }
      const texts = [], headings = [];
      if (rowGroup) {
        group.toggleAttribute("data-rows", true);
        const shape = points => `M ${points.map(point => point.join(" ")).join(" L ")} Z`;
        for (const item of geometry.frames) {
          const { heading } = graph.groups.get(item.key);
          group.append(svgElement("path", { class: "topology-frame", "data-list": `group:${item.key}`, d: shape(item.outline) },
            svgElement("title", {}, heading)));
          const { label, fold } = frameHeading(item.key, heading);
          headings.push(label, ...fold ? [fold] : []);
          surface.rows.frames.push({ ...item, label, fold, text: heading, offset });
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
      const signs = geometry.overview ? drawSigns(surface, geometry, rows.scale) : null;
      if (signs) group.append(...signs.bands.map(band => band.fill));
      if (!rowGroup && layer === "logical") headings.push(...looseFrames(surface, graph, group));
      else if (id === "physical") surface.loose = [];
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
      if (signs) group.append(...signs.bands.map(band => band.svg), ...signs.lines.map(line => line.svg), ...signs.signs.map(sign => sign.svg));
      group.append(...texts, ...headings);
      surface.groups.push({ id: layer, graph, geometry, svg: group, offset, rows: rowGroup });
    }
    scene.replaceChildren(connectors, ...surface.groups.map(group => group.svg));
    // A canvas with controls is a group of them; any other stays one image.
    canvas.setAttribute("role", scene.querySelector('[role="button"]') ? "group" : "img");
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
      const center = camera?.intent === "manual" ? planCentre(layer, camera.center) : null;
      if (center) {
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
  function requiredObjects(sole = true) {
    const ids = new Set(frame.causes ?? []);
    if (selection.id) ids.add(selection.id);
    for (const end of selection.endpoints) ids.add(end);
    for (const end of frame.index.objects.get(selection.id)?.value.ends ?? []) ids.add(objectKey("physical", end));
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
    // The only member of a group stands for its heading.
    if (!sole) return ids;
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
  // whole caption of each closed band, then the selected wire, then the other required wires, chosen together: each
  // takes a place of its own or leads through a pass between discs (rowPlacer.joint). Then in each block column the
  // first, last and every k-th node, then the other wires, each optional one on a clean place only. A required label
  // without a place gets a numbered key in the window, the part of the canvas seen above its open list.
  // A node keeps its short caption only while its heading is shown, so placement repeats when a heading is not.
  function paintRows(surface, camera, width, height, obstacles, lines, required, plates) {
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
    const inkWidth = ink => ink.right - ink.left;
    const texts = [...rows.frames.flatMap(item => [item.label, ...item.fold ? [item.fold] : []]), ...rows.bands.flatMap(band => [...band.labels, band.ring, band.pad])];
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
    const routes = new Map(lines.map(line => [line.id, line.points]));
    const glyphLabel = (glyph, text) => {
      const current = glyph.id === selection.id;
      const center = glyph.node ? centers.get(glyph.id) : null;
      return {
        kind: glyph.node ? "node" : "wire", id: glyph.id, owner: glyph.id, element: glyph.label, glyph, text,
        offset: glyph.offset, required: required.has(glyph.id), center,
        ink: textInk(glyph, glyph.label, text, current), inkOf: key => textInk(glyph, glyph.label, key, current),
        // A required wire label and its key are tried along the whole route, a leader also from its bends, so it starts
        // on the drawn axis. An optional name takes a few places by the chords, each checked against the drawn axes.
        route: glyph.node ? null : required.has(glyph.id) ? routes.get(glyph.id) : glyph.chords.map(point => screen(point, glyph.offset)),
        rows: Boolean(glyph.rows),
        // Beside signs a node has its name's own room under its lines.
        slots: glyph.node && rows.names?.has(glyph.id) ? [screen(rows.names.get(glyph.id), glyph.offset)] : undefined,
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
        // Beside signs the control of the group stands before its heading and shares its place.
        const fold = surface.signs && item.fold;
        const inkOf = text => {
          const { left, ...ink } = textInk(item, item.label, text);
          return { ...ink, left: left - (fold ? controlSize : 0) };
        };
        const ink = inkOf(item.text);
        const width = Math.max(inkWidth(ink), ...rows.bands.filter(band => band.block === item.key)
          .flatMap(band => band.labels.map((element, index) => inkWidth(textInk(band, element, band.lines[index])))));
        return { kind: "heading", id: item.key, block: item.key, line: 0, element: item.label, text: item.text,
          offset: item.offset, required: true, ink, inkOf, fold,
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
    // keys, then the selected wire and after it the other required wires chosen together, each on a place of its own or
    // through a pass, else a key, on a place of its own or through a pass. Then optional names on clean places only:
    // neither keys nor required names yield to optional text. Last the first line of each open band, its short form or
    // its key, so it takes no place of any name (В2); a band with no place for any of them has no control until it is
    // painted again with one.
    // Closed bands keep their fill free of text.
    const fills = [...plates, ...rows.bands.filter(band => !band.open).map(band => band.outline.map(point => screen(point, band.offset)))];
    // Beside signs a text keeps off the whole stroke of every line.
    const byAxis = !surface.signs;
    function placeAll(shortened, window) {
      const placer = rowPlacer({ width, height, obstacles, lines, frames, fills, window, byAxis });
      const placed = [], keys = [], chosen = new Map();
      // The greatest key number taken: a key may keep a greater number than the count of rows.
      const lastKey = () => Number(keys.at(-1)?.[0] ?? 0);
      let missed = 0;
      const put = label => {
        const block = label.block === undefined ? null : `${label.block}\n${label.line - 1}`;
        const spot = placer.place(block && chosen.has(block) ? { ...label, after: chosen.get(block) } : label);
        if (spot && label.block !== undefined) chosen.set(`${label.block}\n${label.last ?? label.line}`, spot.slot);
        if (spot) placed.push([label, spot]);
        return spot;
      };
      const putKey = (label, full) => {
        const text = String(lastKey() + 1);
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
      // Beside signs the layout keeps a place for every node name, which the names of wires leave free.
      const reserved = new Set(optional.filter(label => label.slots && put(label)));
      const wires = placeWires(surface, placer, mandatory.filter(label => label.kind === "wire"), lastKey());
      placed.push(...wires.placed);
      for (const [label] of wires.placed) if (label.key) keys.push([label.text, label.full]);
      missed += wires.missed.length;
      for (const label of optional) if (!reserved.has(label)) put(label);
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
      // Last the controls that fold the groups, each beside its heading, else over the edge of its frame, past every
      // text. The list of the group has the same action, also where no place is left.
      const folds = surface.signs ? [] : placed.filter(([label]) => label.kind === "heading" && !label.key).flatMap(([label, spot]) => {
        const { fold } = rows.frames.find(item => item.key === label.id), outline = outlines.get(label.id);
        if (!fold || composition.locked.has(label.id)) return [];
        const ink = { left: -7, right: 7, top: -7, bottom: 7 }, y = (spot.box.top + spot.box.bottom) / 2;
        const edges = outline.flatMap((a, index) => Array.from({ length: 16 }, (_, i) => interpolate(a, outline[(index + 1) % 4], i / 16)));
        const button = { kind: "heading", id: label.id, ink, slots: [[spot.box.left - 9, y], [spot.box.right + 9, y], ...edges], meets: outline, frameKey: label.id };
        const at = placer.place(button) ?? placer.place({ ...button, required: true });
        return at ? [{ fold, at, offset: label.offset }] : [];
      });
      return { placed, keys, missed, folds };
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
    const putFold = (fold, at, offset) => {
      fold.setAttribute("transform", place([(at[0] - x) / scale, (at[1] - y - offset) / scale], scale));
      fold.removeAttribute("data-label-hidden");
    };
    for (const { fold, at, offset } of result.folds) putFold(fold, [at.x, at.y], offset);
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
      if (label.fold && !composition.locked.has(label.id)) {
        putFold(label.fold, [spot.x + label.ink.left + controlSize / 2, (spot.box.top + spot.box.bottom) / 2], offset);
      }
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
      if (spot.leader) drawLeader(label.glyph, spot.leader, { x, y, scale });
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
    const checker = rowPlacer({ width, height, obstacles: drawnObstacles, frames, fills, window, byAxis,
      lines });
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
      key, keyItems, groups: [], glyphs: [], rows: null, signs: null, loose: null, sized: null, expanded: new Set(),
      repeat: { record: null, turn: 0 } };
    let drag;

    function adjust(action, x = 0, y = 0, signalIntent = true) {
      if (!cameras[id]) return;
      if (signalIntent) onCameraIntent?.();
      const { center, scale, minimumScale } = cameras[id];
      if (action === "fit") {
        // The canvas is sized anew too, not left as a revealed object has made it.
        delete cameras[id];
        surface.sized = null;
      } else if (action === "zoom") cameras[id] = { intent: "manual", center, minimumScale,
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
    // The controls of signs, lines, frames and group bands (С3а, С4); true when the target was one.
    function act(target) {
      const item = target.closest("[data-fold], [data-lines], [data-list]");
      if (!item || item.closest("[data-object-id]")) return false;
      const { fold, lines, list: id } = item.dataset;
      if (fold !== undefined) toggleGroup(fold);
      else if (lines !== undefined) {
        toggleLines(surface, lines);
      } else openList(id);
      return true;
    }
    canvas.addEventListener("focusin", ({ target }) => {
      if (target !== canvas && target.matches(":focus-visible")) scrollToFocus(surface);
    }, { signal });
    keyList.addEventListener("click", event => { act(event.target); }, { signal });
    keyList.addEventListener("scroll", () => showMore(keyList), { signal, passive: true });
    canvas.addEventListener("keydown", event => {
      if ((event.key === "Enter" || event.key === " ") && event.target !== canvas && !event.target.closest(".topology-band-control")) {
        event.preventDefault();
        if (!event.repeat) act(event.target);
        return;
      }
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
      if (act(event.target)) return;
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

  // A canvas is often painted again with the same data within one frame, as when its size is first observed. The wire
  // labels chosen last are kept for that, and let go after the first frame without such a paint. A hidden page has no
  // frames, so there they go with the task that chose them.
  function releaseLater(repeat) {
    const turn = ++repeat.turn;
    const release = () => { if (repeat.turn === turn) repeat.record = null; };
    if (document.hidden) setTimeout(release);
    else requestAnimationFrame(() => setTimeout(release));
  }
  function releaseAll() {
    for (const { repeat } of surfaces.values()) repeat.record = null;
  }
  document.addEventListener("visibilitychange", () => { if (document.hidden) releaseAll(); }, { signal });

  function clearSurface(surface, keepScroll = false) {
    surface.repeat.record = null;
    surface.keep = keepScroll && surface.signs ? [surface.viewport.scrollLeft, surface.viewport.scrollTop] : null;
    // A band opened on this frame stays open when the rows are laid out again, and its focused control is focused
    // again once drawn.
    for (const band of surface.rows?.bands ?? []) {
      if (band.svg.getAttribute("data-expanded") === "true") surface.expanded.add(band.key);
      else surface.expanded.delete(band.key);
      if (band.control === document.activeElement) surface.focusBand = band.key;
    }
    const active = document.activeElement;
    if (active !== surface.canvas && (surface.canvas.contains(active) || surface.keyList.contains(active)) && !surface.focusBand) surface.focusControl = active.dataset;
    surface.groups = [];
    surface.glyphs = [];
    surface.rows = surface.signs = surface.loose = surface.sized = null;
    surface.scrolled = false;
    surface.canvas.style.removeProperty("width");
    surface.canvas.style.removeProperty("height");
    surface.viewport.style.removeProperty("max-height");
    for (const name of ["data-rows", "data-loose"]) surface.viewport.toggleAttribute(name, false);
    surface.keyList.replaceChildren();
    fitList(surface.keyList);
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
        returnFocus(surface);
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

  // Whether a box of the drawing lies in the visible part of its scrolled canvas.
  function inWindow({ canvas, viewport }, box, { scale, center: [cx, cy] }) {
    const { width, height } = canvas.getBoundingClientRect();
    const left = width / 2 + (box.left - cx) * scale - viewport.scrollLeft, top = height / 2 + (box.top - cy) * scale - viewport.scrollTop;
    return left >= 0 && top >= 0 && left + (box.right - box.left) * scale <= viewport.clientWidth &&
      top + (box.bottom - box.top) * scale + box.extra <= viewport.clientHeight;
  }

  function revealSelection({ preserveVisible = false } = {}) {
    if (reveal.disabled) return;
    for (const surface of surfaces.values()) {
      if (surface.figure.hidden) continue;
      const box = boxFor(surface, selection);
      const current = cameras[surface.id];
      if (!box || !current) continue;
      if (surface.signs) {
        // The overview keeps its scale and scrolls to the selection.
        if (preserveVisible && inWindow(surface, box, current)) continue;
        if (current.intent !== "manual") delete cameras[surface.id];
        else cameras[surface.id] = { ...current, center: [(box.left + box.right) / 2, (box.top + box.bottom) / 2] };
        surface.scrolled = false;
        paint(surface);
        continue;
      }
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
        surface.groups.every(({ id }) => !placements[surface.id][id]?.crowdedBundles);
      if (overview) delete cameras[surface.id];
      else cameras[surface.id] = { intent: "reveal", target: selection };
      paint(surface);
    }
  }

  // The frame with the layout start it is drawn from. A frame with an overview keeps the start it was entered with, so
  // another demand moves only the marks (С6); a saved view brings its own.
  function settled(next, { reset = false, saved } = {}) {
    const known = [saved, reset ? null : { structure, starts: frame?.graph }].find(item => item?.structure === structureKey(next));
    if (!known || !wide(next)) return next;
    const { logicalStart, physicalStart } = known.starts;
    return { ...next, graph: { ...next.graph, logicalStart, physicalStart } };
  }

  // `saved` holds the cameras of the same layout, `groups` the snapshot they came from, with its group decisions.
  function applyFrame(next, { reset = false, saved, groups, ref = selected, reveal = false } = {}) {
    const nextKey = layoutKey(next), nextStructure = structureKey(next);
    const newCase = frame?.source !== next.source;
    if (groups?.structure === nextStructure) grouping = groups.grouping;
    else if (reset || structure !== nextStructure) grouping = { overview: wide(next), choices: new Map() };
    const sameObjects = structure === nextStructure;
    structure = nextStructure;
    // A frame with the same layout has the same bands, so they keep their state; another layout starts closed.
    const relayout = reset || key !== nextKey;
    if (relayout) {
      placements = {};
      aspects = { ...saved?.aspects };
      planes = foldedPlan = null;
      cameras = { ...saved?.cameras };
      lined = structuredClone(saved?.lined ?? noLines);
    }
    key = nextKey;
    frame = next;
    demandEnds = new Set([...next.sources, ...next.destinations].map(address => objectKey("node", address)));
    setSelection(frame.index.objects.has(ref && refKey(ref)) ? ref : null);
    // Sizes of signs follow the counts of the frame, so the isometric planes are projected again.
    if (recompose() || composition.folded.size) {
      planes = null;
      if (!saved) forgetFit();
    }
    if (saved) {
      for (const [id, camera] of Object.entries(cameras)) {
        if (camera.intent === "reveal") {
          cameras[id] = { ...camera, target: selection, lastTarget: selection };
        }
      }
    }
    for (const surface of surfaces.values()) {
      clearSurface(surface, !relayout);
      if (relayout) surface.expanded.clear();
    }
    const active = document.activeElement;
    const unplacedId = unplaced.contains(active) ? active.dataset.unplaced : null;
    unplaced.replaceChildren(...[...frame.index.objects.values()].filter(item =>
      item.kind === "Node" && item.value.is_leaf && item.value.site === null).map(({ id, label }) =>
      element("button", { class: "action", type: "button", "data-unplaced": id }, `Unplaced node ${label}`)));
    display();
    showSummary();
    list.setEffects(next.effects);
    // A list belongs to its frame: another frame closes it, another case of the same frame is read again.
    if (list.id !== null && (newCase || !sameObjects)) {
      const request = sameObjects && listRequest(list.id);
      if (request) list.refresh(request);
      else list.close();
    }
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
  signal.addEventListener("abort", () => {
    resize.disconnect();
    releaseAll();
  }, { once: true });

  return {
    render(next, { reset = false } = {}) { applyFrame(settled(next, { reset }), { reset }); },
    // The full list of causes, read apart from the frame when its reply was shortened.
    setCauses(causes, causeList) {
      frame = { ...frame, causes, causeList };
      showSummary();
      for (const surface of surfaces.values()) if (!surface.figure.hidden) paint(surface);
    },
    show(next) { return changeView(next); },
    getView: () => ({ ...view }),
    select(ref, { reveal = false } = {}) {
      const status = selectionStatus(frame, ref);
      if (status === "invalid-ref" || status === "missing" || !frame) return status;
      if (!reveal && (ref && refKey(ref)) === selection.id) return status;
      setSelection(ref, status);
      if (recompose()) relayoutLogical();
      else if (linesMoved()) relayoutLogical(true);
      showSummary();
      if (reveal) revealSelection({ preserveVisible: true });
      for (const surface of surfaces.values()) if (!surface.figure.hidden) paint(surface);
      return status;
    },
    getCamera() {
      if (!frame) return null;
      const handle = {};
      snapshotStore.set(handle, { key, aspects: { ...aspects }, cameras: { ...cameras }, lined: structuredClone(lined), structure,
        grouping: { ...grouping, choices: new Map(grouping.choices) }, starts: frame.graph });
      return handle;
    },
    restore({ frame: given = frame, view: nextView, ref, camera }) {
      if (!validFrame(given)) return { status: "invalid-frame" };
      if (!validView(nextView)) return { status: "invalid-view" };
      const saved = snapshotStore.get(camera), next = settled(given, { saved });
      const status = selectionStatus(next, ref);
      if (status === "invalid-ref" || status === "missing") return { status };
      const nextKey = layoutKey(next);
      const same = nextKey === key;
      const compatible = saved?.key === nextKey && (!same || Object.keys(aspects).every(id =>
        saved.aspects[id] === undefined || aspects[id] === saved.aspects[id]));
      view = { projection: nextView.projection, layer: nextView.layer };
      applyFrame(next, { reset: true, saved: compatible ? saved : undefined, groups: saved, ref, reveal: !camera });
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

// What a frame shows, apart from its case, demand and loads: group decisions and an open list last as long as it does.
function structureKey({ graph: { logical }, mode }) {
  return JSON.stringify([mode, logical.nodes.map(({ id, group }) => [id, group]), logical.edges.map(({ id }) => id)]);
}

// A full frame past the limit opens as an overview (Р2).
const wide = ({ graph, mode }) => mode === "full" && graph.logical.edges.length > overviewLimit;

function validFrame(frame) {
  return frame?.index?.objects instanceof Map && Array.isArray(frame.sources) && Array.isArray(frame.destinations) &&
    Number.isSafeInteger(frame.physicalCount) && frame.physicalCount >= 0 &&
    ["full", "neighborhood"].includes(frame.mode) && layers.every(layer =>
      Array.isArray(frame.graph?.[layer]?.nodes) && Array.isArray(frame.graph[layer].edges));
}
